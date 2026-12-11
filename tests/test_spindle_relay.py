"""Tests for the OpenEnv -> Spindle relay against a fake Spindle OpenAI endpoint."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from cando_harness.spindle_relay import make_relay, rewrite_chat_body

SSE_EVENTS = [b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n', b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n', b"data: [DONE]\n\n"]


class _FakeSpindle(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list[dict[str, Any]] = []

    def log_message(self, *a: Any) -> None:
        pass

    def _send(self, code: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        _FakeSpindle.seen.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
        self._send(404, {"detail": "Not Found"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeSpindle.seen.append({"method": "POST", "path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for ev in SSE_EVENTS:
                self.wfile.write(f"{len(ev):X}\r\n".encode() + ev + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        else:
            self._send(200, {"choices": [{"message": {"content": "ok"}}], "echo_model": body.get("model")})


@pytest.fixture()
def relay_url() -> Any:
    _FakeSpindle.seen = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeSpindle)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    relay = make_relay(f"http://127.0.0.1:{upstream.server_address[1]}/oai/api/v1", "secret-key", port=0)
    threading.Thread(target=relay.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{relay.server_address[1]}/v1"
    for srv in (relay, upstream):
        srv.shutdown()
        srv.server_close()


def _post(url: str, payload: dict) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_rewrite_rules() -> None:
    off = {"messages": [1], "chat_template_kwargs": {"enable_thinking": False}}
    assert rewrite_chat_body(off, None)["reasoning_effort"] is False
    assert rewrite_chat_body({"messages": [1]}, False)["reasoning_effort"] is False
    assert "reasoning_effort" not in rewrite_chat_body({"messages": [1]}, None)
    assert rewrite_chat_body({**off, "reasoning_effort": True}, False)["reasoning_effort"] is True


def test_thinking_flag_and_auth_reach_spindle(relay_url: str) -> None:
    model = "Qwen/Qwen3.5-4B;tinker://run/sampler_weights/step_0001_pi"
    code, body = _post(f"{relay_url}/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": False}, "return_token_ids": True, "logprobs": True})
    assert code == 200 and json.loads(body)["echo_model"] == model
    seen = _FakeSpindle.seen[-1]
    assert seen["path"] == "/oai/api/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-key"
    assert seen["body"]["reasoning_effort"] is False
    assert seen["body"]["return_token_ids"] is True and seen["body"]["logprobs"] is True

    _post(f"{relay_url}/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}]})
    assert _FakeSpindle.seen[-1]["body"]["reasoning_effort"] is False  # default off

    _post(f"{relay_url}/completions", {"model": model, "prompt": [1, 2, 3]})
    assert "reasoning_effort" not in _FakeSpindle.seen[-1]["body"]  # only chat is rewritten


def test_streaming_passes_through_intact(relay_url: str) -> None:
    code, body = _post(f"{relay_url}/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert code == 200
    assert body == b"".join(SSE_EVENTS)


def test_status_passthrough_and_upstream_down(relay_url: str) -> None:
    req = urllib.request.Request(f"{relay_url}/models")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=30)
    assert err.value.code == 404
    assert _FakeSpindle.seen[-1]["path"] == "/oai/api/v1/models"

    dead = make_relay("http://127.0.0.1:9/oai/api/v1", None, port=0)
    threading.Thread(target=dead.serve_forever, daemon=True).start()
    try:
        code, body = _post(f"http://127.0.0.1:{dead.server_address[1]}/v1/chat/completions", {"model": "m", "messages": [1]})
        assert code == 502 and b"upstream unreachable" in body
    finally:
        dead.shutdown()
        dead.server_close()
