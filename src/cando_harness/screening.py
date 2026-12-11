"""HF Harness-Adapters K=4 difficulty screening and reward shaping."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ScreenedTask:
    """Result of K=4 difficulty screening on one training task."""

    task_id: str
    split: str
    trials: int
    rewards: list[float]
    cs_scores: list[float]
    strict_pass_rate: float
    mean_cs: float
    mean_reward: float
    reward_std: float
    status: str  # "qualified" | "too_hard" | "too_easy"


def screen_task_rollouts(
    task_id: str,
    split: str,
    rollouts: list[dict[str, Any]],
    cs_low: float = 0.05,
    cs_high: float = 0.85,
) -> ScreenedTask:
    """Classify a task using K=4 baseline rollouts into qualified / too_hard / too_easy.

    GRPO has zero gradient when every sample in a group fails or passes identically.
    HF's Harness Adapters at Scale filters out trivial (all pass) and impossible
    (zero signal) tasks to maximize gradient efficiency per GPU-hour.
    """
    if not rollouts:
        return ScreenedTask(
            task_id=task_id,
            split=split,
            trials=0,
            rewards=[],
            cs_scores=[],
            strict_pass_rate=0.0,
            mean_cs=0.0,
            mean_reward=0.0,
            reward_std=0.0,
            status="too_hard",
        )

    rewards = [float(r.get("reward", 0.0)) for r in rollouts]
    cs_scores = [float(r.get("cs", r.get("reward", 0.0))) for r in rollouts]
    passes = [1.0 if r.get("strict_pass", False) else 0.0 for r in rollouts]

    n = len(rollouts)
    mean_r = sum(rewards) / n
    mean_cs = sum(cs_scores) / n
    pass_rate = sum(passes) / n
    var = sum((x - mean_r) ** 2 for x in rewards) / max(1, n)
    std = var ** 0.5

    if 0.0 < pass_rate < 1.0 or (cs_low < mean_cs < cs_high and std > 1e-4):
        status = "qualified"
    elif mean_cs <= cs_low and pass_rate == 0.0:
        status = "too_hard"
    else:
        status = "too_easy"

    return ScreenedTask(
        task_id=task_id,
        split=split,
        trials=n,
        rewards=[round(x, 4) for x in rewards],
        cs_scores=[round(x, 4) for x in cs_scores],
        strict_pass_rate=round(pass_rate, 4),
        mean_cs=round(mean_cs, 4),
        mean_reward=round(mean_r, 4),
        reward_std=round(std, 4),
        status=status,
    )


def build_qualified_manifest(
    screened: list[ScreenedTask],
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Filter to qualified GRPO tasks and optionally save manifest JSON."""
    qualified = [s for s in screened if s.status == "qualified"]
    too_hard = [s for s in screened if s.status == "too_hard"]
    too_easy = [s for s in screened if s.status == "too_easy"]
    payload = {
        "total_screened": len(screened),
        "qualified_count": len(qualified),
        "too_hard_count": len(too_hard),
        "too_easy_count": len(too_easy),
        "qualification_rate": round(len(qualified) / max(1, len(screened)), 4),
        "qualified_task_ids": [s.task_id for s in qualified],
        "items": [
            {
                "task_id": s.task_id,
                "split": s.split,
                "status": s.status,
                "strict_pass_rate": s.strict_pass_rate,
                "mean_cs": s.mean_cs,
                "mean_reward": s.mean_reward,
                "reward_std": s.reward_std,
            }
            for s in screened
        ],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
