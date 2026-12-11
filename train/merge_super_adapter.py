"""Merge per-harness PEFT LoRA adapters into one Super-Adapter (`combination_type="cat"`).

Input: one PEFT adapter folder per harness (`adapter_config.json` + weights), e.g. the sampler
checkpoints listed in `artifacts/live_spindle_summary.json` after downloading them from your
Spindle/Tinker server. Needs `pip install torch transformers peft` and the base model weights.

    python train/merge_super_adapter.py --base-model Qwen/Qwen3.5-4B \\
        --adapter hermes=ckpt/hermes --adapter pi=ckpt/pi --adapter opencode=ckpt/opencode \\
        --weights 0.3333,0.3333,0.3333 --out artifacts/super_adapter_peft
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cando_harness.super_adapter import merge_peft_directories_if_available  # noqa: E402


def parse_adapters(specs: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--adapter must be NAME=DIR, got {spec!r}")
        name, path = spec.split("=", 1)
        p = Path(path)
        if not (p / "adapter_config.json").is_file():
            raise FileNotFoundError(f"{p} is not a PEFT adapter folder (no adapter_config.json)")
        out[name.strip()] = p
    if len(out) < 2:
        raise ValueError("need at least two adapters to merge")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PEFT cat merge of per-harness LoRA adapters")
    p.add_argument("--base-model", required=True)
    p.add_argument("--adapter", action="append", required=True, help="NAME=DIR, repeat per harness")
    p.add_argument("--weights", default=None, help="Comma-separated, in sorted adapter-name order; default 1/k each")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "super_adapter_peft")
    args = p.parse_args(argv)

    adapters = parse_adapters(args.adapter)
    weights = [float(w) for w in args.weights.split(",")] if args.weights else None
    if weights is not None and len(weights) != len(adapters):
        p.error(f"--weights has {len(weights)} values for {len(adapters)} adapters")
    res = merge_peft_directories_if_available(adapters, args.base_model, args.out, weights=weights)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
