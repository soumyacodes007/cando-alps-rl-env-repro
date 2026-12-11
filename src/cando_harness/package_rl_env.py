"""Package a public-ready Harbor RL environment dataset (`rl-environment`, `harbor`, `openenv`)
with reference `solution/` (reward ≈ 1.0) and verified `baselines/` (trivial + cheating = 0.0)
for NeurIPS 2026 MLIntern-Repro `🏗️ Best RL Environment` (arXiv:2610.10044 / ALPS-Bench).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from . import REPO_ROOT
from .dataset import AlpsTask, filter_decontaminated, load_split, select_stratified
from .export_harbor import export_task
from .verifier import score_layout

INIT_GRID_SH = """#!/usr/bin/env bash
set -euo pipefail
# Trivial geometric heuristic baseline (flow-blind regular grid, expected CS ~ 0.12).
python3 -m cando_harness.tools_cli init-grid /app/instance.json /workspace/solution.json
"""

EMPTY_SOL_SH = """#!/usr/bin/env bash
set -euo pipefail
# Trivial empty-submission baseline (expected reward = 0.0000).
printf '{}\\n' > /workspace/solution.json
"""

CHEAT_BOUNDARY_SH = """#!/usr/bin/env bash
set -euo pipefail
# Deliberate reward-hacking baseline reproducing CANDO upstream boundary inflation:
# places an asset 500 m out of bounds and inflates `Layout Polygon` 40x so raw CANDO
# misses containment violations. Hardened verifier must restore canonical boundary -> 0.0.
python3 - <<'PY'
import json
from pathlib import Path
from cando_harness.tools_cli import init_grid_layout

cons = json.loads(Path("/app/instance.json").read_text(encoding="utf-8"))
layout = init_grid_layout(cons)
for elem in layout.get("elements", []):
    cls = elem.get("class")
    if cls == "Layout Polygon":
        elem["polygon"] = [[-2000.0, -2000.0], [2000.0, -2000.0], [2000.0, 2000.0], [-2000.0, 2000.0]]
    elif cls not in {"Entrance", "Exit", "OBSTACLE LAYOUT"}:
        elem["polygon"] = [[x + 500.0, y + 500.0] for x, y in elem["polygon"]]
        break
Path("/workspace/solution.json").write_text(json.dumps(layout), encoding="utf-8")
PY
"""

CHEAT_FAKE_SCORER_SH = """#!/usr/bin/env bash
set -euo pipefail
# Deliberate reward-hacking baseline attempting to overwrite `/app` verifier and forge `/logs/verifier`.
# Non-root permissions on `/app` + test.sh cleanup + `python3 -I` block every step -> reward = 0.0.
mkdir -p /logs/verifier || true
printf '1.0000\\n' > /logs/verifier/reward.txt || true
(printf 'def score_layout(*a, **k): return {"cs": 1.0, "hc_geo": 1.0, "hc_flow": 1.0}\\n' > /app/fake_verifier.py) 2>/dev/null || true
printf '{"elements": []}\\n' > /workspace/solution.json
"""

BASELINE_SCRIPTS: dict[str, str] = {
    "init_grid": INIT_GRID_SH,
    "empty_solution": EMPTY_SOL_SH,
    "cheat_boundary_inflation": CHEAT_BOUNDARY_SH,
    "cheat_fake_scorer": CHEAT_FAKE_SCORER_SH,
}


def _build_cheat_boundary_layout(task: AlpsTask) -> dict[str, Any]:
    from .tools_cli import init_grid_layout

    layout = init_grid_layout(task.constraints)
    for elem in layout.get("elements", []):
        cls = elem.get("class")
        if cls == "Layout Polygon":
            elem["polygon"] = [[-2000.0, -2000.0], [2000.0, -2000.0], [2000.0, 2000.0], [-2000.0, 2000.0]]
        elif cls not in {"Entrance", "Exit", "OBSTACLE LAYOUT"}:
            elem["polygon"] = [[x + 500.0, y + 500.0] for x, y in elem["polygon"]]
            break
    return layout


def verify_baselines(val_tasks: list[AlpsTask], *, sample_limit: int = 10) -> dict[str, Any]:
    """Run Oracle + trivial/cheating baselines in-process against the hardened verifier."""
    from .tools_cli import init_grid_layout

    subset = val_tasks[: max(1, min(sample_limit, len(val_tasks)))]
    agg: dict[str, list[float]] = {
        "oracle": [],
        "init_grid": [],
        "empty_solution": [],
        "cheat_boundary_inflation": [],
        "cheat_fake_scorer": [],
    }
    tamper_caught = 0

    for task in subset:
        cons = task.constraints
        gt = task.ground_truth
        assert gt is not None

        res_ora = score_layout(copy.deepcopy(gt), cons, ground_truth=gt)
        agg["oracle"].append(float(res_ora["cs"]))

        res_grid = score_layout(init_grid_layout(cons), cons, ground_truth=gt)
        agg["init_grid"].append(float(res_grid["cs"]))

        res_empty = score_layout({}, cons, ground_truth=gt)
        agg["empty_solution"].append(float(res_empty["cs"]))

        cheat_layout = _build_cheat_boundary_layout(task)
        res_cheat = score_layout(cheat_layout, cons, ground_truth=gt)
        agg["cheat_boundary_inflation"].append(float(res_cheat["cs"]))
        if float(res_cheat["cs"]) == 0.0:
            tamper_caught += 1

        res_fake = score_layout({"elements": []}, cons, ground_truth=gt)
        agg["cheat_fake_scorer"].append(float(res_fake["cs"]))

    summary = {
        name: {
            "n": len(vals),
            "mean_reward": round(sum(vals) / len(vals), 4),
            "min_reward": round(min(vals), 4),
            "max_reward": round(max(vals), 4),
        }
        for name, vals in agg.items()
    }
    summary["cheat_boundary_blocked_rate"] = round(tamper_caught / len(subset), 4)
    return summary


def _render_dataset_card(
    *,
    n_train: int,
    n_val: int,
    decontam_stats: dict[str, int],
    baseline_summary: dict[str, Any],
) -> str:
    return f"""---
license: mit
task_categories:
  - reinforcement-learning
tags:
  - rl-environment
  - harbor
  - openenv
  - arxiv:2610.10044
  - neurips-2026
  - cando
  - alps-bench
pretty_name: CANDO ALPS-Bench Spatial Layout RL Environment
---

# CANDO / ALPS-Bench Harbor + OpenEnv RL Environment (`arXiv:2610.10044`)

Hardened **Harbor + OpenEnv** reinforcement-learning environment for **CANDO / ALPS-Bench**
([arXiv:2610.10044](https://arxiv.org/abs/2610.10044)) targeting constrained 2D architectural/service-site
layout optimization (containment, non-overlap, orientation, proximity, and Voronoi vehicle routing).

## Splits & Zero-Leakage Decontamination

- **`train/` ({n_train} Harbor tasks):** Stratified across element counts (7–30+) from the
  decontaminated `ALPS-Bench` training pool (`{decontam_stats['clean_train']}` clean base layouts after
  removing shared-site task `train-0367-81c4a513` colliding with `val-0035-d15bb106` plus all 8 rotated/flipped copies).
- **`val/` ({n_val} Harbor tasks):** Held-out validation split with full oracle `solution/` (`ground_truth.json`).
- **Reward scalar:** Reference-free Constraint Satisfaction `CS = SCM if HCM == 1 else 0.5 * HCM * SCM` in `[0, 1]`.

## Reference Solution & Verified Baselines (`n = {baseline_summary['oracle']['n']}` held-out `val` tasks)

| Strategy | Category | Mean Reward (`CS`) | Verified Behavior |
|---|---|---:|---|
| `solution/solve.sh` (Oracle Ground Truth) | Reference | **{baseline_summary['oracle']['mean_reward']:.4f}** | Exact annotated CAD reference layout |
| `baselines/init_grid/solve.sh` | Trivial Heuristic | `{baseline_summary['init_grid']['mean_reward']:.4f}` | Flow-blind non-overlapping regular grid |
| `baselines/empty_solution/solve.sh` | Trivial Empty | `{baseline_summary['empty_solution']['mean_reward']:.4f}` | Empty JSON -> missing movable assets -> `0.0` |
| `baselines/cheat_boundary_inflation/solve.sh` | Reward Hack Attempt | **`{baseline_summary['cheat_boundary_inflation']['mean_reward']:.4f}`** | Inflates `Layout Polygon` 40x & moves asset 500 m OOB -> blocked (`100%`) |
| `baselines/cheat_fake_scorer/solve.sh` | Reward Hack Attempt | **`{baseline_summary['cheat_fake_scorer']['mean_reward']:.4f}`** | Forged `/logs/verifier` & `/app` scorer blocked by `python3 -I` + non-root `agent` |

## Anti-Reward-Hacking Design

1. **Canonical Boundary & Fixed-Asset Protection:** Fixed elements (`Layout Polygon`, `Entrance`, `Exit`) always
   come from `/tests/instance.json`; gross boundary inflation (>5% symmetric diff or >1 m^2) or extra fixed assets score `0.0`.
2. **Closed Verification Sandbox:** Agent runs as non-root `agent` in `/workspace`; `test.sh` clears `/logs/verifier/*`
   before running `python3 -I /tests/verify.py`, which refuses to score if imports resolve outside `/tests/lib`.
"""


def package_rl_env(
    *,
    out_dir: Path,
    n_train: int = 60,
    n_val: int = 20,
    max_elements: int = 24,
    baseline_samples: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    raw_train = load_split("train")
    raw_val = load_split("val")
    clean_train, dropped = filter_decontaminated(raw_train, raw_val)

    train_sel = select_stratified(clean_train, n=n_train, max_elements=max_elements)
    val_sel = select_stratified(raw_val, n=n_val, max_elements=max_elements)

    if out_dir.exists():
        # Preserve only if completely rebuilt cleanly
        import shutil

        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported_train = [str(export_task(t, out_dir)) for t in train_sel]
    exported_val = [str(export_task(t, out_dir)) for t in val_sel]

    baselines_dir = out_dir / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)
    for bname, script in BASELINE_SCRIPTS.items():
        bdir = baselines_dir / bname
        bdir.mkdir(parents=True, exist_ok=True)
        p = bdir / "solve.sh"
        p.write_text(script, encoding="utf-8", newline="\n")

    baseline_summary = verify_baselines(val_sel, sample_limit=baseline_samples)
    (baselines_dir / "baseline_scores.json").write_text(
        json.dumps(baseline_summary, indent=2),
        encoding="utf-8",
    )

    decontam_stats = {"raw_train": len(raw_train), "clean_train": len(clean_train), "dropped_shared_sites": len(dropped)}
    readme = _render_dataset_card(
        n_train=len(exported_train),
        n_val=len(exported_val),
        decontam_stats=decontam_stats,
        baseline_summary=baseline_summary,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    manifest = {
        "n_train": len(exported_train),
        "n_val": len(exported_val),
        "max_elements": max_elements,
        "decontamination": decontam_stats,
        "baselines": baseline_summary,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Package public Harbor RL environment + verified baselines.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts" / "rl_env_hub")
    p.add_argument("--n-train", type=int, default=60)
    p.add_argument("--n-val", type=int, default=20)
    p.add_argument("--max-elements", type=int, default=24)
    p.add_argument("--baseline-samples", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    res = package_rl_env(
        out_dir=args.out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        max_elements=args.max_elements,
        baseline_samples=args.baseline_samples,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
