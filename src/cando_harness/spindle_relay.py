"""Local relay between OpenEnv's capture proxy and a Spindle server's OpenAI-compatible API.

Why it exists (checked against Spindle's `control_plane/openai_compat.py`):
* Spindle forwards only whitelisted chat fields; `chat_template_kwargs` is not one of them, so the
  `enable_thinking=False` that OpenEnv adds for Qwen3.5 would be silently dropped. Spindle instead
  maps a *boolean* `reasoning_effort` to `chat_template_kwargs.enable_thinking`. The relay rewrites
  one into the other.
* It attaches `Authorization: Bearer $TINKER_API_KEY` so the key never appears on a command line.

Run it on the machine that runs `openenv harbor rollout`, then point `--llm-url` at it:

    $env:TINKER_BASE_URL = "https://<spindle-server>"; $env:TINKER_API_KEY = "..."
    python -m cando_harness.spindle_relay --port 8901          # upstream: $TINKER_BASE_URL/oai/api/v1
    python infra/harbor_modal_runner.py --llm-url http://127.0.0.1:8901/v1 ...

Requests to `/v1/<route>` are forwarded to `<upstream>/<route>`; responses (including SSE streams)
are relayed unchanged. Nothing else is rewritten.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

HOP_BY_HOP = frozenset(
    {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}
)


def rewrite_chat_body(body: dict[str, Any], default_thinking: bool | None) -> dict[str, Any]:
    """Map `chat_template_kwargs.enable_thinking` (bool) to Spindle's boolean `reasoning_effort`.

    An explicit `reasoning_effort` in the request wins. With no flag at all, `default_thinking`
    (when not None) is applied.
    """
    out = dict(body)
    if "reasoning_effort" in out and out["reasoning_effort"] is not None:
        return out
    kwargs = out.get("chat_template_kwargs")
    flag = kwargs.get("enable_thinking") if isinstance(kwargs, dict) else None
    if isinstance(flag, bool):
        out["reasoning_effort"] = flag
    elif default_thinking is not None:
        out["reasoning_effort"] = default_thinking
    return out


def make_relay(
    upstream_base: str,
    api_key: str | None,
    *,
    host: str = "127.0.0.1",
    port: int = 8901,
    default_thinking: bool | None = False,
    timeout_s: float = 900.0,
) -> ThreadingHTTPServer:
    """Build (not start) the relay server. `upstream_base` is e.g. `https://srv/oai/api/v1`."""
    up = urlsplit(upstream_base.rstrip("/"))
    if up.scheme not in ("http", "https") or not up.netloc:
        raise ValueError(f"upstream must be an http(s) URL, got {upstream_base!r}")
    up_prefix = up.path.rstrip("/")

    class Relay(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # quiet; errors are returned to callers
            del format, args

        def _error(self, code: int, msg: str) -> None:
            data = json.dumps({"error": {"message": msg, "type": "relay_error"}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _forward(self, method: str) -> None:
            path = urlsplit(self.path).path
            query = urlsplit(self.path).query
            route = path[len("/v1"):] if path == "/v1" or path.startswith("/v1/") else path
            target = f"{up_prefix}{route}" + (f"?{query}" if query else "")

            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            if method == "POST" and route.rstrip("/").endswith("/chat/completions") and body:
                try:
                    parsed = json.loads(body)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    body = json.dumps(rewrite_chat_body(parsed, default_thinking)).encode()

            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
            if api_key:
                headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
                headers["Authorization"] = f"Bearer {api_key}"
            if body:
                headers["Content-Length"] = str(len(body))

            conn_cls = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
            try:
                conn = conn_cls(up.netloc, timeout=timeout_s)
                conn.request(method, target or "/", body=body or None, headers=headers)
                resp = conn.getresponse()
            except OSError as exc:
                self._error(502, f"upstream unreachable: {exc}")
                return

            try:
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP_BY_HOP:
                        self.send_header(k, v)
                clen = resp.getheader("Content-Length")
                if clen is not None:
                    self.send_header("Content-Length", clen)
                    self.end_headers()
                    self.wfile.write(resp.read())
                else:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = resp.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
            finally:
                conn.close()

        def do_GET(self) -> None:
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

    return ThreadingHTTPServer((host, port), Relay)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="OpenEnv -> Spindle OpenAI relay (thinking flag + auth)")
    p.add_argument("--upstream", default=None, help="Default: $TINKER_BASE_URL/oai/api/v1")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8901)
    p.add_argument("--default-thinking", choices=["off", "on", "passthrough"], default="off",
                   help="Applied when a request carries no thinking flag (default: off)")
    args = p.parse_args(argv)

    upstream = args.upstream
    if not upstream:
        base = os.environ.get("TINKER_BASE_URL", "").rstrip("/")
        if not base:
            p.error("set --upstream or TINKER_BASE_URL")
        upstream = f"{base}/oai/api/v1"
    api_key = os.environ.get("TINKER_API_KEY") or None
    if api_key is None:
        print("WARNING: TINKER_API_KEY is not set; requests are forwarded without credentials.", file=sys.stderr)
    default = {"off": False, "on": True, "passthrough": None}[args.default_thinking]
    srv = make_relay(upstream, api_key, host=args.host, port=args.port, default_thinking=default)
    print(f"Relaying http://{args.host}:{srv.server_address[1]}/v1 -> {upstream} (default thinking: {args.default_thinking})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
