"""Collect OpenEnv Harbor rollouts for hermes, pi and opencode (GRPO-ready: K repeats per task).

Writes `<out-dir>/<harness>/rep<k>.json`; every task in `--task-index .. +n` gets `--k-repeats`
rollouts per harness, which `train/spindle_multilora_grpo.py` groups by task for GRPO.

Thinking: OpenEnv's capture proxy forces `enable_thinking=False` for Qwen3.5 model names
(`qwen3.5` in the model id); there is no CLI flag for it, so pass a model id containing it.

Spindle: its OpenAI API (`$TINKER_BASE_URL/oai/api/v1`) drops `chat_template_kwargs`, so point
`--llm-url` at the local relay (`python -m cando_harness.spindle_relay`, default
`http://127.0.0.1:8901/v1`), which turns the flag into Spindle's `reasoning_effort` and adds auth.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cando_harness.openenv_rollouts import (  # noqa: E402
    HARNESSES,
    build_rollout_plan,
    thinking_off_guaranteed,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run or preview GRPO-ready OpenEnv Harbor rollouts")
    p.add_argument(
        "--llm-url",
        required=True,
        help="OpenAI-compatible endpoint; for Spindle use the local relay, e.g. http://127.0.0.1:8901/v1",
    )
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--dataset", type=Path, default=REPO_ROOT / "harbor_tasks" / "alps_bench" / "train")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts" / "harbor_rollouts")
    p.add_argument("--sandbox", default="modal", help="Harbor environment type passed to OpenEnv, e.g. modal | docker | e2b")
    p.add_argument("--task-index", type=int, default=0)
    p.add_argument("-n", "--n-tasks", type=int, default=10)
    p.add_argument("--k-repeats", type=int, default=4, help="Rollouts per task per harness (GRPO group size, >= 2)")
    p.add_argument("--harness", action="append", choices=list(HARNESSES), help="Repeatable; default: all three")
    p.add_argument("--env-file", default=None, help="dotenv with provider credentials (passed to OpenEnv)")
    p.add_argument("--expose", default=None, help="OpenEnv capture-proxy exposure: gradio | cloudflare | direct")
    p.add_argument("--dry-run", action="store_true", help="Print commands without running anything")
    args = p.parse_args(argv)

    if not thinking_off_guaranteed(args.model):
        print(
            f"WARNING: model {args.model!r} does not contain 'qwen3.5'; OpenEnv will not force thinking off.",
            file=sys.stderr,
        )

    plan = build_rollout_plan(
        llm_url=args.llm_url,
        model=args.model,
        dataset=args.dataset,
        out_dir=args.out_dir,
        harnesses=tuple(args.harness or HARNESSES),
        task_index=args.task_index,
        n_tasks=args.n_tasks,
        k_repeats=args.k_repeats,
        sandbox=args.sandbox,
        env_file=args.env_file,
        expose=args.expose,
    )
    if args.dry_run:
        print(json.dumps([{**s, "shell": shlex.join(s["cmd"])} for s in plan], indent=2))
        return 0

    failures: list[str] = []
    for spec in plan:
        Path(spec["out_file"]).parent.mkdir(parents=True, exist_ok=True)
        print(f"[{spec['harness']} rep {spec['repeat']}] {shlex.join(spec['cmd'])}", flush=True)
        # OpenEnv exits 1 when any rollout in the batch failed, but still writes --out; keep going.
        proc = subprocess.run(spec["cmd"], check=False)
        if proc.returncode != 0:
            failures.append(f"{spec['harness']} rep {spec['repeat']}: exit {proc.returncode}")
        if not Path(spec["out_file"]).exists():
            failures.append(f"{spec['harness']} rep {spec['repeat']}: no output file {spec['out_file']}")

    print(json.dumps({"commands": len(plan), "problems": failures}, indent=2))
    print("Next: python train/spindle_multilora_grpo.py --check-traces --traces-dir", args.out_dir)
    return 0 if not any("no output file" in f for f in failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
