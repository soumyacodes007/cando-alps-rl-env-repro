"""Capture bridge: OpenEnv TrainingTrace -> GRPO advantages & Tinker Datums."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CapturedTurn:
    """Single model turn captured by OpenEnv Harbor proxy or local loop."""

    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    per_token_logps: list[float]
    discarded: bool = False
    thinking_enabled: bool = False
    # OpenEnv may mask part of a completion (loss_mask over prompt + completion); this holds the
    # completion slice. None means every completion token is trainable.
    completion_loss_mask: list[int] | None = None


# Keys Tinker's `importance_sampling` loss consumes. `weights` is kept in our datum dicts for
# inspection only; masking is carried by zero advantages, as in the Tinker cookbook.
TINKER_IS_LOSS_KEYS = ("target_tokens", "logprobs", "advantages")


@dataclass(frozen=True)
class CapturedTrajectory:
    """One full multi-turn harness rollout with final scalar reward."""

    task_id: str
    harness: str
    turns: list[CapturedTurn]
    reward: float
    cs: float
    agg: float
    strict_pass: bool
    tool_calls: int
    thinking_enabled: bool = False
    truncated: bool = False


def compute_grpo_advantages(rewards: list[float], eps: float = 1e-6) -> tuple[list[float], bool]:
    """Compute group-relative advantages A_i = (r_i - mean) / (std + eps).

    Returns `(advantages, is_degenerate)` where `is_degenerate` is True if all
    rewards in the group are identical (zero learning signal).
    """
    if not rewards:
        return [], True
    mean_r = sum(rewards) / len(rewards)
    var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std = var ** 0.5
    if std < 1e-8:
        return [0.0 for _ in rewards], True
    adv = [round((r - mean_r) / (std + eps), 6) for r in rewards]
    return adv, False


def trajectory_to_tinker_datums(
    traj: CapturedTrajectory,
    advantage: float,
) -> list[dict[str, Any]]:
    """Convert each non-discarded turn into a Tinker `importance_sampling` datum dict.

    Tinker `importance_sampling` contract (target_tokens, logprobs, advantages):
    - prompt positions get advantage `0.0` (weight `0.0`), so they contribute no loss
    - completion positions carry the behaviour `logprobs` and the group `advantage`, except
      positions masked out by OpenEnv's `loss_mask`, which get advantage `0.0`
    - the thinking-mode flag is preserved for HF-style thinking-OFF rollout tracking
    """
    datums: list[dict[str, Any]] = []
    if abs(advantage) < 1e-9:
        return datums

    for t_idx, turn in enumerate(traj.turns):
        if turn.discarded or not turn.completion_token_ids:
            continue
        p_ids = list(turn.prompt_token_ids)
        c_ids = list(turn.completion_token_ids)
        c_lps = list(turn.per_token_logps) if turn.per_token_logps else [0.0] * len(c_ids)
        if len(c_lps) != len(c_ids):
            c_lps = (c_lps + [0.0] * len(c_ids))[: len(c_ids)]
        c_mask = list(turn.completion_loss_mask) if turn.completion_loss_mask is not None else [1] * len(c_ids)
        if len(c_mask) != len(c_ids):
            raise ValueError("completion_loss_mask length must equal the number of completion tokens")

        full_seq = p_ids + c_ids
        model_input = full_seq[:-1]
        target_tokens = full_seq[1:]
        n_prompt_targets = max(0, len(p_ids) - 1)
        n_comp = len(target_tokens) - n_prompt_targets
        # With an empty prompt the first completion token has no target position.
        comp_mask = c_mask[len(c_ids) - n_comp :]
        comp_lps = c_lps[len(c_ids) - n_comp :]
        if not any(comp_mask):
            continue

        weights = [0.0] * n_prompt_targets + [float(m) for m in comp_mask]
        advantages = [0.0] * n_prompt_targets + [float(advantage) * m for m in comp_mask]
        ref_logprobs = [0.0] * n_prompt_targets + comp_lps

        datums.append(
            {
                "task_id": traj.task_id,
                "harness": traj.harness,
                "turn_index": t_idx,
                "thinking_enabled": turn.thinking_enabled,
                "model_input_ids": model_input,
                "loss_fn_inputs": {
                    "target_tokens": target_tokens,
                    "logprobs": ref_logprobs,
                    "advantages": advantages,
                    "weights": weights,
                },
                "trainable_tokens": int(sum(1 for m in comp_mask if m)),
            }
        )
    return datums


def tinker_loss_inputs(datum: dict[str, Any]) -> dict[str, list[float] | list[int]]:
    """The exact `loss_fn_inputs` sent to Tinker/Spindle for `importance_sampling`."""
    return {k: datum["loss_fn_inputs"][k] for k in TINKER_IS_LOSS_KEYS}


def group_to_tinker_batch(
    group: list[CapturedTrajectory],
    *,
    flatten_all_pass: bool = True,
) -> dict[str, Any]:
    """Convert one prompt's K rollouts into a Tinker GRPO datum batch.

    When `flatten_all_pass` is True and every trajectory in the group has `strict_pass=True`,
    treats the group as zero-variance (all-pass skipped) so efficiency bonuses alone never
    drive spurious GRPO updates on already-solved easy tasks.
    """
    rewards = [g.reward for g in group]
    truncated_count = sum(1 for g in group if g.truncated)
    all_pass_skipped = bool(flatten_all_pass and group and all(g.strict_pass for g in group))

    if all_pass_skipped:
        advantages = [0.0 for _ in rewards]
        is_degenerate = True
    else:
        advantages, is_degenerate = compute_grpo_advantages(rewards)

    datums: list[dict[str, Any]] = []
    if not is_degenerate:
        for traj, adv in zip(group, advantages):
            datums.extend(trajectory_to_tinker_datums(traj, adv))
    return {
        "is_degenerate": is_degenerate,
        "all_pass_skipped": all_pass_skipped,
        "truncated_count": truncated_count,
        "mean_reward": round(sum(rewards) / max(1, len(rewards)), 4),
        "advantages": advantages,
        "datums": datums,
        "trainable_tokens": sum(d["trainable_tokens"] for d in datums),
    }
