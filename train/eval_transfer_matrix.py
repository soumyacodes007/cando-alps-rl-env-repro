"""Analyze zero-shot 4B vs 9B bakeoffs AND post-RL 3x3 cross-harness transfer + Super-Adapter merges.

Reads captured OpenEnv Harbor rollout JSONs under `<rollouts_dir>/<model_tag>/<harness>/rep*.json`
using `cando_harness.capture.parse_rollouts_file` so scoring, reward-variance checks, and token
telemetry stay identical to `train/spindle_multilora_grpo.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from cando_harness import REPO_ROOT
from cando_harness.capture import CapturedTrajectory
from cando_harness.openenv_rollouts import HARNESSES, load_rollout_groups


def summarize_rollout_groups(
    trajectories: list[CapturedTrajectory],
    *,
    strict_threshold: float = 0.70,
) -> dict[str, Any]:
    """Compute mean CS, 95% CI, strict pass rate, and GRPO reward-variance stats."""
    if not trajectories:
        return {"count": 0, "tasks": 0, "mean_cs": 0.0, "nonzero_var_frac": 0.0}

    rewards = [float(t.reward) for t in trajectories if t.reward is not None]
    n = len(rewards)
    mean_cs = (sum(rewards) / n) if n else 0.0
    ci95 = (1.96 * statistics.stdev(rewards) / math.sqrt(n)) if n >= 2 else 0.0
    strict_pass = sum(1 for r in rewards if r >= strict_threshold) / n if n else 0.0

    by_task: dict[str, list[float]] = defaultdict(list)
    for t in trajectories:
        if t.reward is not None:
            by_task[str(t.task_id)].append(float(t.reward))

    stds: list[float] = []
    headrooms: list[float] = []
    nonzero = 0
    for tid, vals in by_task.items():
        if len(vals) >= 2:
            sd = statistics.stdev(vals)
            stds.append(sd)
            if sd > 1e-6:
                nonzero += 1
        headrooms.append(max(vals) - (sum(vals) / len(vals)))

    mean_turns = sum(len(t.turns) for t in trajectories) / max(1, len(trajectories))
    mean_tok = (
        sum(sum(len(turn.completion_token_ids) for turn in t.turns) for t in trajectories)
        / max(1, len(trajectories))
    )
    n_groups = sum(1 for vals in by_task.values() if len(vals) >= 2)
    return {
        "count": n,
        "tasks": len(by_task),
        "groups_k_ge_2": n_groups,
        "mean_cs": round(mean_cs, 4),
        "cs_ci95": round(ci95, 4),
        "strict_pass_rate": round(strict_pass, 4),
        "nonzero_var_frac": round(nonzero / max(1, n_groups), 4) if n_groups else 0.0,
        "mean_within_group_std": round(sum(stds) / len(stds), 4) if stds else 0.0,
        "mean_headroom": round(sum(headrooms) / len(headrooms), 4) if headrooms else 0.0,
        "mean_turns": round(mean_turns, 2),
        "mean_completion_tokens": round(mean_tok, 1),
    }


def _load_harness_map(model_dir: Path) -> dict[str, list[CapturedTrajectory]]:
    out: dict[str, list[CapturedTrajectory]] = {}
    for h in HARNESSES:
        hdir = model_dir / h
        if not hdir.is_dir():
            continue
        files = sorted(hdir.glob("rep*.json"))
        if not files:
            continue
        groups = load_rollout_groups(files, harness=h)
        trajs = [t for g in groups for t in g]
        if trajs:
            out[h] = trajs
    return out


def analyze_bakeoff(root_dir: Path, models: list[str]) -> dict[str, Any]:
    """Compare candidate base models (e.g. qwen35_4b vs qwen35_9b) on CS + GRPO variance headroom."""
    per_model: dict[str, Any] = {}
    for m in models:
        mdir = root_dir / m
        h_map = _load_harness_map(mdir)
        per_h = {h: summarize_rollout_groups(ts) for h, ts in h_map.items()}
        all_t = [t for ts in h_map.values() for t in ts]
        overall = summarize_rollout_groups(all_t)
        per_model[m] = {"overall": overall, "by_harness": per_h}

    best = None
    if per_model:
        best = max(
            per_model,
            key=lambda m: (
                float(per_model[m]["overall"].get("nonzero_var_frac", 0.0)) * 0.5
                + float(per_model[m]["overall"].get("mean_headroom", 0.0))
                + float(per_model[m]["overall"].get("mean_cs", 0.0)) * 0.25
            ),
        )
    return {"mode": "bakeoff", "models": per_model, "recommended_for_rl": best}


def analyze_transfer_matrix(
    root_dir: Path,
    *,
    checkpoints: list[str] | None = None,
) -> dict[str, Any]:
    """Build MxN transfer matrix across Base, LoRA-* checkpoints, and Super-Adapter across harnesses."""
    if checkpoints is None:
        checkpoints = [p.name for p in sorted(root_dir.iterdir()) if p.is_dir()]

    matrix: dict[str, dict[str, Any]] = {}
    for ckpt in checkpoints:
        h_map = _load_harness_map(root_dir / ckpt)
        row = {h: summarize_rollout_groups(h_map[h]) for h in HARNESSES if h in h_map}
        all_t = [t for ts in h_map.values() for t in ts]
        row["overall"] = summarize_rollout_groups(all_t)
        matrix[ckpt] = row

    lines = ["| Checkpoint | " + " | ".join(HARNESSES) + " | Overall CS |", "|---|" + "---|" * (len(HARNESSES) + 1)]
    for ckpt, row in matrix.items():
        cells = []
        for h in HARNESSES:
            if h in row:
                cells.append(f"{row[h]['mean_cs']:.4f} (±{row[h]['cs_ci95']:.4f})")
            else:
                cells.append("—")
        ov = row["overall"]
        lines.append(f"| `{ckpt}` | " + " | ".join(cells) + f" | **{ov['mean_cs']:.4f}** |")
    return {"mode": "transfer", "matrix": matrix, "markdown": "\n".join(lines)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze 4B vs 9B bakeoff and 3x3 cross-harness transfer.")
    p.add_argument("--mode", choices=["bakeoff", "transfer"], required=True)
    p.add_argument("--root-dir", type=Path, default=REPO_ROOT / "artifacts" / "harbor_rollouts")
    p.add_argument("--models", nargs="+", default=["qwen35_4b", "qwen35_9b"])
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)

    res = (
        analyze_bakeoff(args.root_dir, args.models)
        if args.mode == "bakeoff"
        else analyze_transfer_matrix(args.root_dir)
    )
    if args.mode == "transfer":
        print(res["markdown"])
    else:
        print(json.dumps(res, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
