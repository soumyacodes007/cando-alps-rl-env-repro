"""OpenEnv SFT warmstart trace collector & Json-typed dataset normalizer.

Implements OpenEnv's documented fix for `openenv harbor export-sft`:
HF `load_dataset("json", ...)` merges keys across tool schemas and injects
`None` into unrelated tool calls, crashing Qwen3.5's XML chat template.
We explicitly type `messages` & `tools` or decode `arguments` cleanly as dicts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cando_harness import REPO_ROOT


def normalize_sft_trace_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Filter to high-reward episodes and ensure every tool_call.arguments is a dict."""
    reward = float(row.get("reward", 0.0))
    if reward < 0.70:
        return None
    raw_msgs = row.get("request_messages") or row.get("messages") or []
    if not raw_msgs:
        return None

    clean_msgs: list[dict[str, Any]] = []
    for msg in raw_msgs:
        msg_copy = dict(msg)
        calls = msg_copy.get("tool_calls")
        if calls:
            fixed_calls = []
            for call in calls:
                c_copy = dict(call)
                fn = c_copy.get("function") or {}
                raw_args = fn.get("arguments", c_copy.get("arguments", "{}"))
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args or "{}")
                    except ValueError:
                        return None
                elif isinstance(raw_args, dict):
                    parsed = {k: v for k, v in raw_args.items() if v is not None}
                else:
                    return None
                if "function" in c_copy:
                    c_copy["function"] = {**fn, "arguments": parsed}
                else:
                    c_copy["arguments"] = parsed
                fixed_calls.append(c_copy)
            msg_copy["tool_calls"] = fixed_calls
        clean_msgs.append(msg_copy)

    return {
        "messages": clean_msgs,
        "tools": row.get("request_tools") or row.get("tools") or [],
        "reward": reward,
        "harness": row.get("harness", "unknown"),
    }


def export_clean_sft_jsonl(rollout_files: list[Path], out_jsonl: Path) -> dict[str, Any]:
    """Read raw OpenEnv rollout JSONs and emit clean SFT JSONL rows."""
    kept = 0
    skipped = 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rf in rollout_files:
            if not rf.exists():
                continue
            rows = json.loads(rf.read_text(encoding="utf-8"))
            for row in rows:
                norm = normalize_sft_trace_row(row)
                if norm is None:
                    skipped += 1
                    continue
                fh.write(json.dumps(norm) + "\n")
                kept += 1
    return {"kept": kept, "skipped": skipped, "out_jsonl": str(out_jsonl)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Clean OpenEnv SFT traces for Qwen3.5 warmstart")
    p.add_argument("--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "sft_warmstart.jsonl")
    args = p.parse_args(argv)
    print(json.dumps(export_clean_sft_jsonl(args.inputs, args.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
