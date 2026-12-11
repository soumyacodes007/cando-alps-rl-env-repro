"""Tests for Modal reproduction paired stats, Harbor RL-env baselines packaging, and transfer matrix."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cando_harness import REPO_ROOT
from cando_harness.package_rl_env import package_rl_env

INFRA_DIR = REPO_ROOT / "infra"
TRAIN_DIR = REPO_ROOT / "train"
for _p in (str(INFRA_DIR), str(TRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_transfer_matrix import analyze_bakeoff, analyze_transfer_matrix  # noqa: E402
from modal_repro_cando import build_repro_plan, compute_paired_stats  # noqa: E402


def test_paired_stats_verified_and_falsified() -> None:
    cando = [0.85, 0.90, 0.80, 0.75, 0.92, 0.88, 0.79, 0.91]
    single = [0.40, 0.45, 0.35, 0.42, 0.50, 0.38, 0.44, 0.41]
    ver = compute_paired_stats(cando, single, seed=7)
    assert ver["n"] == 8
    assert ver["paired_delta_cs"] > 0.35
    assert ver["ci95_low"] > 0.0
    assert ver["wilcoxon_p"] < 0.05
    assert ver["verdict"] == "verified"

    fal = compute_paired_stats(single, single, seed=7)
    assert fal["paired_delta_cs"] == 0.0
    assert fal["verdict"] == "falsified"

    with pytest.raises(ValueError):
        compute_paired_stats([0.5], [0.5, 0.6])


def test_modal_repro_dry_run_plan_and_cli() -> None:
    plan = build_repro_plan(mode="both", split="test", smoke=True)
    assert plan["n_layouts"] == 5
    assert plan["budget_usd"] == 5.0
    assert plan["model"] == "Qwen/Qwen3.6-35B-A3B-FP8"
    assert plan["inference_profile"] == "fast"

    proc = subprocess.run(
        [sys.executable, str(INFRA_DIR / "modal_repro_cando.py"), "--dry-run", "--smoke"],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = json.loads(proc.stdout)
    assert loaded["n_layouts"] == 5
    assert loaded["gpu"] == "H200"

    sharded = build_repro_plan(mode="cando", split="test", indices=[2, 5, 9], budget_usd=20.0)
    assert sharded["indices"] == [2, 5, 9]
    assert sharded["n_layouts"] == 3


def test_package_rl_env_with_verified_baselines(tmp_path: Path) -> None:
    hub_dir = tmp_path / "rl_env_hub"
    manifest = package_rl_env(
        out_dir=hub_dir,
        n_train=3,
        n_val=3,
        max_elements=24,
        baseline_samples=3,
        seed=42,
    )
    assert manifest["n_train"] == 3
    assert manifest["n_val"] == 3
    assert manifest["decontamination"]["clean_train"] == 799

    b = manifest["baselines"]
    assert b["oracle"]["mean_reward"] >= 0.90
    assert b["empty_solution"]["mean_reward"] == 0.0
    assert b["cheat_boundary_inflation"]["mean_reward"] == 0.0
    assert b["cheat_fake_scorer"]["mean_reward"] == 0.0
    assert b["cheat_boundary_blocked_rate"] == 1.0

    readme = (hub_dir / "README.md").read_text(encoding="utf-8")
    for tag in ("rl-environment", "harbor", "openenv", "arxiv:2610.10044", "neurips-2026"):
        assert tag in readme
    for bname in ("init_grid", "empty_solution", "cheat_boundary_inflation", "cheat_fake_scorer"):
        assert (hub_dir / "baselines" / bname / "solve.sh").is_file()


def _write_fake_rep(path: Path, rewards_by_task: dict[str, list[float]]) -> None:
    rows = []
    # rep files store one list per repeat index; encode repeat r across tasks
    n_reps = len(next(iter(rewards_by_task.values())))
    path.parent.mkdir(parents=True, exist_ok=True)
    for rep_idx in range(n_reps):
        rep_rows = []
        for tid, rs in rewards_by_task.items():
            rep_rows.append(
                {
                    "task_id": tid,
                    "ok": True,
                    "reward": rs[rep_idx],
                    "turns": [
                        {
                            "role": "agent",
                            "prompt_token_ids": [1, 2, 3],
                            "completion_token_ids": [4, 5, 6, 7],
                            "per_token_logps": [-0.2, -0.2, -0.2, -0.2],
                        }
                    ],
                }
            )
        (path.parent / f"rep{rep_idx}.json").write_text(json.dumps(rep_rows), encoding="utf-8")


def test_bakeoff_and_transfer_matrix(tmp_path: Path) -> None:
    # 4B has rich GRPO variance (0.1 vs 0.6 vs 0.8), 9B is uniform on task A
    _write_fake_rep(
        tmp_path / "qwen35_4b" / "hermes" / "rep0.json",
        {"t1": [0.15, 0.55], "t2": [0.20, 0.80]},
    )
    _write_fake_rep(
        tmp_path / "qwen35_4b" / "pi" / "rep0.json",
        {"t1": [0.25, 0.65], "t2": [0.30, 0.70]},
    )
    _write_fake_rep(
        tmp_path / "qwen35_9b" / "hermes" / "rep0.json",
        {"t1": [0.35, 0.35], "t2": [0.40, 0.40]},
    )
    bake = analyze_bakeoff(tmp_path, ["qwen35_4b", "qwen35_9b"])
    assert bake["recommended_for_rl"] == "qwen35_4b"
    assert bake["models"]["qwen35_4b"]["overall"]["nonzero_var_frac"] == 1.0
    assert bake["models"]["qwen35_9b"]["overall"]["nonzero_var_frac"] == 0.0

    # Transfer matrix across two checkpoints
    _write_fake_rep(
        tmp_path / "lora_hermes" / "hermes" / "rep0.json",
        {"t1": [0.75, 0.85], "t2": [0.72, 0.88]},
    )
    _write_fake_rep(
        tmp_path / "super_cat" / "hermes" / "rep0.json",
        {"t1": [0.78, 0.86], "t2": [0.76, 0.84]},
    )
    _write_fake_rep(
        tmp_path / "super_cat" / "pi" / "rep0.json",
        {"t1": [0.74, 0.82], "t2": [0.71, 0.79]},
    )
    tr = analyze_transfer_matrix(tmp_path, checkpoints=["qwen35_4b", "lora_hermes", "super_cat"])
    assert "super_cat" in tr["markdown"]
    assert tr["matrix"]["super_cat"]["pi"]["mean_cs"] == 0.765
