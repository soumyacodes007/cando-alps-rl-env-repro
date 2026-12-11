"""Simultaneous 3-Harness Multi-LoRA GRPO trainer on Modal Spindle (with local smoke-test mode).

Trains `hermes`, `pi`, and `opencode` LoRA adapters concurrently on ONE shared
Spindle GPU node (`create_lora_training_client`), converts captured task groups
to prompt-masked GRPO Datums via `cando_harness.capture.group_to_tinker_batch`,
saves checkpoints per harness, and merges trained LoRAs via `combination_type='cat'`.

Note: `--dry-run` is strictly a pipeline smoke test + real deterministic baseline
benchmark (init-grid & scripted-repair); it makes NO GPU training claims.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cando_harness import REPO_ROOT
from cando_harness.capture import (
    CapturedTrajectory,
    CapturedTurn,
    group_to_tinker_batch,
    tinker_loss_inputs,
)
from cando_harness.dataset import filter_decontaminated, load_split
from cando_harness.openenv_rollouts import (
    HARNESSES,
    load_rollout_groups,
    make_openenv_rollout_fn,
    sampler_model_name,
)
from cando_harness.eval_suite import (
    render_before_after_panel,
    summarize_harness_runs,
)
from cando_harness.openenv_server import compute_episode_reward
from cando_harness.screening import ScreenedTask, build_qualified_manifest, screen_task_rollouts
from cando_harness.super_adapter import merge_lora_cat, save_super_adapter_artifact
from cando_harness.tools_cli import init_grid_layout, mutate_move, mutate_rotate, run_scripted_repair
from cando_harness.verifier import compute_fast_cs, score_layout

B200_DOLLARS_PER_SEC = 7.49 / 3600.0  # Modal B200 rate ~$7.49/hr


@dataclass
class CostAttributionTracker:
    """Measure real wall-clock GPU seconds, tokens trained, and packed run spend."""

    num_adapters: int = 3
    gpu_rate_per_sec: float = B200_DOLLARS_PER_SEC
    packed_gpu_seconds: float = 0.0
    steps_logged: int = 0
    tokens_trained: int = 0

    def record_step(self, step_wall_s: float, tokens: int) -> None:
        self.steps_logged += 1
        self.tokens_trained += int(tokens)
        self.packed_gpu_seconds += float(step_wall_s)

    def summary(self) -> dict[str, Any]:
        packed_usd = self.packed_gpu_seconds * self.gpu_rate_per_sec
        return {
            "num_adapters": self.num_adapters,
            "steps": self.steps_logged,
            "tokens_trained": self.tokens_trained,
            "packed_wall_seconds": round(self.packed_gpu_seconds, 2),
            "estimated_packed_cost_usd": round(packed_usd, 4),
            "cost_comparison_note": (
                "Measured packed wall time only. Separate-node comparison must be measured on live GPUs."
            ),
        }


class MockMultiLoRAClient:
    """Local Tinker-API test double for verifying GRPO datum packing and cat merge algebra only."""

    def __init__(self, harness: str, rank: int = 16, d_in: int = 64, d_out: int = 64, seed: int = 42) -> None:
        self.harness = harness
        self.rank = rank
        self.d_in = d_in
        self.d_out = d_out
        rng = np.random.default_rng(seed + sum(ord(c) for c in harness))
        self.weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mod in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            a_mat = rng.normal(0.0, 0.02, size=(rank, d_in)).astype(np.float32)
            b_mat = np.zeros((d_out, rank), dtype=np.float32)
            self.weights[mod] = (a_mat, b_mat)
        self._proj = rng.normal(0.0, 1.0, size=(d_out, rank)).astype(np.float32)
        self._proj /= np.linalg.norm(self._proj) + 1e-8

    def forward_backward(self, datums: list[dict[str, Any]], loss_fn: str = "importance_sampling") -> dict[str, Any]:
        del loss_fn
        mean_adv = 0.0
        n_tok = 0
        for d in datums:
            advs = [float(a) for a, w in zip(d["loss_fn_inputs"]["advantages"], d["loss_fn_inputs"]["weights"]) if w > 0]
            if advs:
                mean_adv += sum(advs) / len(advs)
                n_tok += len(advs)
        return {"datums": len(datums), "tokens": n_tok, "mean_adv": mean_adv / max(1, len(datums))}

    def optim_step(self, lr: float = 2e-5, reward_signal: float = 0.5) -> None:
        step_scale = float(lr) * 1e3 * (0.2 + abs(float(reward_signal)))
        for mod, (a_mat, b_mat) in list(self.weights.items()):
            self.weights[mod] = (a_mat, b_mat + step_scale * self._proj)


def _deterministic_rollout_smoke(
    task,
    harness: str,
    rollout_idx: int,
    seed: int = 42,
) -> tuple[CapturedTrajectory, dict[str, Any], dict[str, Any]]:
    """Run a non-oracle deterministic spatial rollout using real `compute_fast_cs` and `score_layout`."""
    rng = np.random.default_rng(seed + rollout_idx * 13 + sum(ord(c) for c in harness))
    cons = task.constraints
    sol = init_grid_layout(cons)
    tool_calls = 1
    fast = compute_fast_cs(sol, cons)
    tool_calls += 1

    n_repairs = 1 + (rollout_idx % 3)
    turns: list[CapturedTurn] = []
    fixed_classes = ("Layout Polygon", "Entrance", "Exit", "OBSTACLE LAYOUT")
    for r_i in range(n_repairs):
        moved = False
        for b in fast["diagnostics"]["out_of_boundaries_top"]:
            eid = int(b["element_id"])
            if cons["elements"][eid]["class"] not in fixed_classes:
                sol = mutate_move(sol, cons, eid, float(b["x_correction"]), float(b["y_correction"]))
                tool_calls += 1
                moved = True
                break
        if not moved:
            for ov in fast["diagnostics"]["overlaps_top"]:
                a_id, b_id = int(ov["element_a_id"]), int(ov["element_b_id"])
                if cons["elements"][a_id]["class"] not in fixed_classes:
                    sol = mutate_move(sol, cons, a_id, float(ov["x_correction"]), float(ov["y_correction"]))
                    tool_calls += 1
                    moved = True
                    break
                if cons["elements"][b_id]["class"] not in fixed_classes:
                    sol = mutate_move(sol, cons, b_id, -float(ov["x_correction"]), -float(ov["y_correction"]))
                    tool_calls += 1
                    moved = True
                    break
        if not moved:
            movable = [e for e in sol["elements"] if e["class"] not in fixed_classes]
            if movable:
                chosen = movable[int(rng.integers(0, len(movable)))]
                if rollout_idx % 2 == 0:
                    sol = mutate_rotate(sol, cons, int(chosen["id"]), 90)
                else:
                    dx, dy = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0))
                    sol = mutate_move(sol, cons, int(chosen["id"]), dx, dy)
                tool_calls += 1

        fast = compute_fast_cs(sol, cons)
        tool_calls += 1
        turns.append(
            CapturedTurn(
                prompt_token_ids=[100 + r_i, 101, 102, 103],
                completion_token_ids=[200 + int(x) for x in rng.integers(1, 50, size=10)],
                per_token_logps=[-0.25 - 0.05 * float(x) for x in rng.random(10)],
                thinking_enabled=False,
            )
        )

    # Always score reference-free (ground_truth=None) for uniform RL training/eval contract.
    full = score_layout(sol, cons, ground_truth=None)
    reward = compute_episode_reward(full, turns_used=tool_calls, max_turns=20)
    traj = CapturedTrajectory(
        task_id=task.task_id,
        harness=harness,
        turns=turns,
        reward=reward,
        cs=float(full["cs"]),
        agg=float(full["agg"]),
        strict_pass=bool(full["strict_pass"]),
        tool_calls=tool_calls,
        thinking_enabled=False,
    )
    return traj, full, sol


def run_dry_run(
    out_dir: Path,
    steps: int = 2,
    k_group: int = 2,
    max_elements: int = 18,
    seed: int = 42,
) -> dict[str, Any]:
    """Run honest local pipeline smoke test + real deterministic baselines (zero oracle substitution)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)

    train_pool = [t for t in clean_train if t.num_elements <= max_elements][:4]
    val_pool = [t for t in val_all if t.num_elements <= max_elements][:4]

    # 1. Non-oracle screening check
    screened: list[ScreenedTask] = []
    for task in train_pool:
        k_rolls = []
        for idx in range(k_group):
            tr, _, _ = _deterministic_rollout_smoke(task, "hermes", idx, seed=seed)
            k_rolls.append({"reward": tr.reward, "cs": tr.cs, "strict_pass": tr.strict_pass})
        screened.append(screen_task_rollouts(task.task_id, task.split, k_rolls))
    screen_manifest = build_qualified_manifest(screened, out_path=out_dir / "qualified_manifest.json")
    qualified_tasks = [t for t in train_pool if t.task_id in set(screen_manifest["qualified_task_ids"])] or train_pool[:2]

    # 2. GRPO datum-packing + MockMultiLoRA smoke test (NO GPU RL learning claimed)
    clients = {h: MockMultiLoRAClient(h, rank=16, seed=seed) for h in HARNESSES}
    cost = CostAttributionTracker(num_adapters=len(HARNESSES))
    step_logs: list[dict[str, Any]] = []

    for step in range(1, steps + 1):
        t_step0 = time.perf_counter()
        task = qualified_tasks[(step - 1) % len(qualified_tasks)]
        per_h_stats: dict[str, Any] = {}
        step_tokens = 0
        for h in HARNESSES:
            group = [_deterministic_rollout_smoke(task, h, k, seed=seed + step)[0] for k in range(k_group)]
            batch = group_to_tinker_batch(group)
            if not batch["is_degenerate"] and batch["datums"]:
                clients[h].forward_backward(batch["datums"], loss_fn="importance_sampling")
                clients[h].optim_step(lr=2e-5, reward_signal=batch["mean_reward"])
                step_tokens += int(batch["trainable_tokens"])
            per_h_stats[h] = {
                "mean_reward": batch["mean_reward"],
                "degenerate": batch["is_degenerate"],
                "datums": len(batch["datums"]),
                "trainable_tokens": batch["trainable_tokens"],
            }
        step_wall = time.perf_counter() - t_step0
        cost.record_step(step_wall, step_tokens)
        step_logs.append({"step": step, "task_id": task.task_id, "step_wall_s": round(step_wall, 3), "harnesses": per_h_stats})

    # 3. Algebraic Super-Adapter merge check (1/k uniform scaling)
    merge_res = merge_lora_cat({h: clients[h].weights for h in HARNESSES}, weight=1.0 / len(HARNESSES))
    sa_dir = save_super_adapter_artifact(merge_res, out_dir / "super_adapter")

    # 4. Real deterministic baselines on val_pool (init-grid vs scripted-repair vs oracle reference)
    init_records: list[dict[str, Any]] = []
    repair_records: list[dict[str, Any]] = []
    oracle_records: list[dict[str, Any]] = []
    panel_pair: tuple[dict, dict, dict, dict] | None = None

    for vt in val_pool:
        cons = vt.constraints
        t0 = time.perf_counter()
        init_sol = init_grid_layout(cons)
        init_score = score_layout(init_sol, cons, ground_truth=None)
        init_dt = time.perf_counter() - t0
        init_records.append(
            {
                "task_id": vt.task_id,
                "cs": init_score["cs"],
                "hc_geo": init_score["hcm"]["hc_geo"],
                "hc_flow": init_score["hcm"]["hc_flow"],
                "hcm_score": init_score["hcm"]["score"],
                "strict_pass": init_score["strict_pass"],
                "tool_calls": 1,
                "elapsed_s": round(init_dt, 3),
            }
        )

        t1 = time.perf_counter()
        rep_sol, rep_calls = run_scripted_repair(cons, max_steps=10)
        rep_score = score_layout(rep_sol, cons, ground_truth=None)
        rep_dt = time.perf_counter() - t1
        repair_records.append(
            {
                "task_id": vt.task_id,
                "cs": rep_score["cs"],
                "hc_geo": rep_score["hcm"]["hc_geo"],
                "hc_flow": rep_score["hcm"]["hc_flow"],
                "hcm_score": rep_score["hcm"]["score"],
                "strict_pass": rep_score["strict_pass"],
                "tool_calls": rep_calls,
                "elapsed_s": round(rep_dt, 3),
            }
        )

        if vt.ground_truth is not None:
            t2 = time.perf_counter()
            gt_score = score_layout(vt.ground_truth, cons, ground_truth=None)
            gt_dt = time.perf_counter() - t2
            oracle_records.append(
                {
                    "task_id": vt.task_id,
                    "cs": gt_score["cs"],
                    "hc_geo": gt_score["hcm"]["hc_geo"],
                    "hc_flow": gt_score["hcm"]["hc_flow"],
                    "hcm_score": gt_score["hcm"]["score"],
                    "strict_pass": gt_score["strict_pass"],
                    "tool_calls": 0,
                    "elapsed_s": round(gt_dt, 3),
                }
            )

        if panel_pair is None:
            panel_pair = (init_sol, rep_sol, init_score, rep_score)

    panel_path = None
    if panel_pair is not None:
        panel_path = render_before_after_panel(
            *panel_pair,
            out_dir / "before_after_panel.png",
            left_label="Before (init-grid baseline)",
            right_label="After (Deterministic Scripted Repair)",
            suptitle="ALPS-Bench Baseline vs Scripted Repair (Zero Oracle / Pre-RL)",
        )

    report = {
        "mode": "smoke_check_only_no_gpu_learning",
        "dropped_contamination_ids": dropped,
        "screening": {
            "total": screen_manifest["total_screened"],
            "qualified": screen_manifest["qualified_count"],
            "rate": screen_manifest["qualification_rate"],
        },
        "step_logs": step_logs,
        "cost_attribution": cost.summary(),
        "super_adapter_algebra_check": {
            "dir": str(sa_dir),
            "merged_rank": merge_res["merged_rank"],
            "weights": merge_res["weights"],
            "max_reconstruction_error": round(float(merge_res["max_reconstruction_error"]), 8),
        },
        "measured_baselines_val": {
            "init_grid": summarize_harness_runs(init_records),
            "scripted_repair": summarize_harness_runs(repair_records),
            "oracle_reference": summarize_harness_runs(oracle_records),
        },
        "artifacts": {
            "before_after_panel": str(panel_path) if panel_path else None,
        },
    }
    (out_dir / "dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_and_group_rollouts(
    trace_path: Path | list[Path],
    harness: str,
    stats: dict[str, int] | None = None,
) -> list[list[CapturedTrajectory]]:
    """Parse captured OpenEnv rollouts (file(s) or directory) into per-task GRPO groups.

    Follows OpenEnv's training contract (see `cando_harness.openenv_rollouts`) and refuses turns
    missing `prompt_token_ids`, `completion_token_ids` or `per_token_logps`, so silent all-ones
    fine-tuning cannot happen.
    """
    return load_rollout_groups(trace_path, harness, stats=stats)


def _resolve(value: Any) -> Any:
    return value.result() if hasattr(value, "result") and callable(value.result) else value


def preflight_offline_groups(
    grouped_by_harness: dict[str, list[list[CapturedTrajectory]]],
) -> dict[str, Any]:
    """Fail fast (before any GPU is allocated) when the traces cannot produce a GRPO update."""
    report: dict[str, Any] = {}
    problems: list[str] = []
    for h, groups in grouped_by_harness.items():
        sizes = [len(g) for g in groups]
        useful = sum(1 for g in groups if not group_to_tinker_batch(g)["is_degenerate"])
        report[h] = {
            "groups": len(groups),
            "rollouts": sum(sizes),
            "min_group_size": min(sizes) if sizes else 0,
            "groups_with_signal": useful,
        }
        if not groups:
            problems.append(f"{h}: no usable rollouts")
        elif useful == 0:
            problems.append(
                f"{h}: all {len(groups)} task groups are degenerate (sizes {sorted(set(sizes))}); "
                "collect k>=2 rollouts per task (infra/harbor_modal_runner.py --k-repeats) with differing rewards"
            )
    if problems:
        raise ValueError("Rollout traces cannot produce any GRPO update:\n  " + "\n  ".join(problems))
    return report


def run_live_spindle(
    base_model: str,
    rank: int,
    steps: int,
    trace_files: dict[str, Path] | None,
    out_dir: Path,
    *,
    lr: float = 2e-5,
    groups_per_step: int = 1,
    rollout_fn: Callable[..., list[CapturedTrajectory]] | None = None,
    service_client: Any = None,
) -> dict[str, Any]:
    """Run GRPO on a deployed Modal Spindle / Tinker server (`TINKER_BASE_URL`, `TINKER_API_KEY`).

    Offline mode (`rollout_fn=None`): replays captured OpenEnv traces (`trace_files[h]` is a file or
    a directory of `rep*.json`), cycling disjoint task groups across steps. The behaviour policy is
    the one that produced the traces, so updates are off-policy after the first step;
    `importance_sampling` corrects the ratio but traces should be re-collected every few steps.

    Online mode (`rollout_fn` given): before each step, sampler weights are saved once per harness
    and `rollout_fn(step, harness, sampler, group_offset)` collects fresh K-rollout groups.

    Both modes use `group_to_tinker_batch` (group-relative advantages, prompt/loss-mask masking,
    degenerate and all-pass group skipping), send only the importance-sampling loss keys, and save
    a training checkpoint plus final sampler weights per harness.
    """
    grouped_by_harness: dict[str, list[list[CapturedTrajectory]]] = {}
    loader_stats: dict[str, dict[str, int]] = {}
    preflight: dict[str, Any] | None = None
    if rollout_fn is None:
        if not trace_files:
            raise ValueError("offline mode needs trace_files (or pass rollout_fn for online mode)")
        for h in HARNESSES:
            loader_stats[h] = {}
            grouped_by_harness[h] = load_and_group_rollouts(trace_files[h], harness=h, stats=loader_stats[h])
        preflight = preflight_offline_groups(grouped_by_harness)

    if service_client is None:
        import tinker

        base_url = os.environ["TINKER_BASE_URL"]
        api_key = os.environ["TINKER_API_KEY"]
        service = tinker.ServiceClient(base_url=base_url, api_key=api_key)
    else:
        service = service_client

    from tinker import types

    # tinker >= 0.42 returns a future of the client (using it directly is deprecated): resolve it.
    clients = {
        h: _resolve(service.create_lora_training_client(base_model=base_model, rank=rank, seed=42))
        for h in HARNESSES
    }

    cost = CostAttributionTracker(num_adapters=len(HARNESSES))
    step_history: list[dict[str, Any]] = []
    tot_groups = 0
    zero_adv_groups = 0
    all_pass_groups = 0
    tot_rollouts = 0
    trunc_rollouts = 0
    total_datums = 0
    gps = max(1, int(groups_per_step))

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        futs = []
        tok_total = 0
        per_h_step: dict[str, Any] = {}

        for h in HARNESSES:
            tinker_datums: list[Any] = []
            h_groups = h_degen = h_all_pass = h_trunc = h_rollouts = 0
            h_rewards: list[float] = []

            sampler = None
            if rollout_fn is not None:
                sampler = _resolve(clients[h].save_weights_for_sampler(f"step_{step:04d}_{h}"))

            for g_offset in range(gps):
                if rollout_fn is not None:
                    group = rollout_fn(step, h, sampler, g_offset)
                else:
                    groups = grouped_by_harness[h]
                    group = groups[((step - 1) * gps + g_offset) % len(groups)]

                batch = group_to_tinker_batch(group)
                h_groups += 1
                h_rollouts += len(group)
                h_trunc += int(batch["truncated_count"])
                h_degen += int(batch["is_degenerate"])
                h_all_pass += int(batch["all_pass_skipped"])
                h_rewards.append(float(batch["mean_reward"]))
                if not batch["is_degenerate"] and batch["datums"]:
                    tinker_datums.extend(
                        types.Datum(
                            model_input=types.ModelInput.from_ints(d["model_input_ids"]),
                            loss_fn_inputs=tinker_loss_inputs(d),
                        )
                        for d in batch["datums"]
                    )
                    tok_total += int(batch["trainable_tokens"])

            tot_groups += h_groups
            zero_adv_groups += h_degen
            all_pass_groups += h_all_pass
            tot_rollouts += h_rollouts
            trunc_rollouts += h_trunc
            total_datums += len(tinker_datums)

            per_h_step[h] = {
                "mean_reward": round(sum(h_rewards) / max(1, len(h_rewards)), 4),
                "groups": h_groups,
                "degenerate_groups": h_degen,
                "all_pass_skipped": h_all_pass,
                "truncated_rollouts": h_trunc,
                "datums": len(tinker_datums),
                "updated": bool(tinker_datums),
            }
            if tinker_datums:
                futs.append((h, clients[h].forward_backward(tinker_datums, "importance_sampling")))

        for h, fut in futs:
            _resolve(fut)
            _resolve(clients[h].optim_step(types.AdamParams(learning_rate=lr)))

        cost.record_step(time.perf_counter() - t0, tok_total)
        step_history.append({"step": step, "harnesses": per_h_step})

    checkpoints: dict[str, str] = {}
    sampler_checkpoints: dict[str, str] = {}
    for h, cli in clients.items():
        # SaveWeightsResponse / SaveWeightsForSamplerResponse carry `.path` (tinker://...).
        checkpoints[h] = sampler_model_name(cli.save_state(f"step_{steps:04d}_{h}"))
        if hasattr(cli, "save_weights_for_sampler"):
            sampler_checkpoints[h] = sampler_model_name(cli.save_weights_for_sampler(f"final_{steps:04d}_{h}"))

    health = {
        "total_groups": tot_groups,
        "mean_groups_per_step_per_harness": round(tot_groups / max(1, steps * len(HARNESSES)), 2),
        "zero_advantage_group_frac": round(zero_adv_groups / max(1, tot_groups), 4),
        "all_pass_skipped_frac": round(all_pass_groups / max(1, tot_groups), 4),
        "truncated_rollout_frac": round(trunc_rollouts / max(1, tot_rollouts), 4),
        "total_datums_sent": total_datums,
        "no_learning_signal": total_datums == 0,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "live_spindle_grpo_online" if rollout_fn is not None else "live_spindle_grpo_offline_replay",
        "base_model": base_model,
        "rank": rank,
        "steps": steps,
        "learning_rate": lr,
        "groups_per_step": gps,
        "checkpoints": checkpoints,
        "sampler_checkpoints": sampler_checkpoints,
        "preflight": preflight,
        "trace_loader_stats": loader_stats,
        "grpo_health_summary": health,
        "step_history": step_history,
        "cost_attribution": cost.summary(),
        "next_step": (
            "Download each sampler checkpoint as a PEFT adapter folder from your Spindle/Tinker server, "
            "then merge with train/merge_super_adapter.py."
        ),
    }
    (out_dir / "live_spindle_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Simultaneous 3-Harness Multi-LoRA GRPO on Modal Spindle")
    p.add_argument("--dry-run", action="store_true", help="Run local smoke test + deterministic baselines (no GPU)")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--k-group", type=int, default=2, help="Dry run only: rollouts per synthetic group")
    p.add_argument("--max-elements", type=int, default=18)
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--groups-per-step", type=int, default=1)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts")
    p.add_argument(
        "--traces-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "harbor_rollouts",
        help="Offline mode: <dir>/<harness>/*.json as written by infra/harbor_modal_runner.py",
    )
    p.add_argument("--check-traces", action="store_true", help="Offline mode: validate traces and exit (no GPU)")
    p.add_argument("--online", action="store_true", help="Collect fresh rollouts with the current adapter every step")
    p.add_argument(
        "--llm-url",
        default=os.environ.get("SPINDLE_LLM_URL", ""),
        help="Online: the local relay in front of Spindle (python -m cando_harness.spindle_relay), e.g. http://127.0.0.1:8901/v1",
    )
    p.add_argument("--dataset", type=Path, default=REPO_ROOT / "harbor_tasks" / "alps_bench" / "train")
    p.add_argument("--task-indices", default="0-9", help="Online: task indices, e.g. 0-9 or 0,3,5")
    p.add_argument("--k-repeats", type=int, default=4, help="Online: rollouts per task per step (GRPO group size)")
    p.add_argument("--sandbox", default="modal")
    p.add_argument("--env-file", default=None)
    args = p.parse_args(argv)

    if args.dry_run:
        res = run_dry_run(args.out_dir, steps=args.steps, k_group=args.k_group, max_elements=args.max_elements)
        print(
            json.dumps(
                {
                    "mode": res["mode"],
                    "cost": res["cost_attribution"],
                    "measured_baselines_val": res["measured_baselines_val"],
                },
                indent=2,
            )
        )
        return 0

    rollout_fn = None
    trace_files: dict[str, Path] | None = None
    if args.online:
        if not args.llm_url:
            p.error("--online needs --llm-url (or SPINDLE_LLM_URL)")
        rollout_fn = make_openenv_rollout_fn(
            llm_url=args.llm_url,
            dataset=args.dataset,
            out_dir=args.out_dir / "online_rollouts",
            task_indices=parse_task_indices(args.task_indices),
            k_repeats=args.k_repeats,
            groups_per_step=args.groups_per_step,
            sandbox=args.sandbox,
            env_file=args.env_file,
            base_model=args.base_model,  # model id "<base>;<tinker:// sampler path>" (Spindle OpenAI API)
        )
    else:
        trace_files = {}
        for h in HARNESSES:
            legacy = args.traces_dir / f"rollouts_{h}.json"
            trace_files[h] = args.traces_dir / h if (args.traces_dir / h).is_dir() else legacy
        if args.check_traces:
            grouped: dict[str, list[list[CapturedTrajectory]]] = {}
            stats: dict[str, dict[str, int]] = {}
            for h in HARNESSES:
                stats[h] = {}
                grouped[h] = load_and_group_rollouts(trace_files[h], h, stats=stats[h])
            print(json.dumps({"loader_stats": stats, "preflight": preflight_offline_groups(grouped)}, indent=2))
            return 0

    res = run_live_spindle(
        args.base_model,
        args.rank,
        args.steps,
        trace_files,
        args.out_dir,
        lr=args.lr,
        groups_per_step=args.groups_per_step,
        rollout_fn=rollout_fn,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "step_history"}, indent=2))
    return 0 if not res["grpo_health_summary"]["no_learning_signal"] else 2


def parse_task_indices(spec: str) -> list[int]:
    """Parse `0-9`, `0,3,5` or `0-4,8` into a list of task indices."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"no task indices in {spec!r}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
