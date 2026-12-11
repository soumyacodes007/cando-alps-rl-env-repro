"""Tests for Spindle Multi-LoRA GRPO trainer, live Tinker GRPO contract, and Super-Adapter merge."""

from __future__ import annotations

import json
import sys
import types as py_types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cando_harness import REPO_ROOT
from cando_harness.eval_suite import compare_paired_runs
from cando_harness.super_adapter import merge_lora_cat, merge_lora_linear, save_super_adapter_artifact

TRAIN_DIR = REPO_ROOT / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from spindle_multilora_grpo import MockMultiLoRAClient, load_and_group_rollouts, run_dry_run, run_live_spindle  # noqa: E402
from teacher_sft_warmstart import normalize_sft_trace_row  # noqa: E402


def test_super_adapter_alpha_scaling_and_weights(tmp_path: Path) -> None:
    clients = {h: MockMultiLoRAClient(h, rank=8, d_in=32, d_out=32, seed=7) for h in ("hermes", "pi", "opencode")}
    for c in clients.values():
        c.optim_step(lr=1e-4, reward_signal=0.8)

    adapters = {h: c.weights for h, c in clients.items()}
    alphas = {"hermes": 16.0, "pi": 8.0, "opencode": 24.0}

    # Test uniform 1/k scaling with non-trivial alpha/r ratios
    merged_k = merge_lora_cat(adapters, weight=1.0 / 3.0, alphas=alphas)
    assert merged_k["merged_rank"] == 24
    assert merged_k["merged_alpha"] == 24
    assert merged_k["combination_type"] == "cat"
    assert merged_k["scalings_per_adapter"] == {"hermes": 2.0, "pi": 1.0, "opencode": 3.0}
    assert merged_k["max_reconstruction_error"] < 1e-5

    # Compare 1/k against 0.5 scaling directly against analytical weighted sum
    merged_half = merge_lora_cat(adapters, weight=0.5, alphas=alphas)
    a_cat, b_cat = merged_half["merged_weights"]["q_proj"]
    expected_q = sum(
        (0.5 * (alphas[h] / 8.0)) * (adapters[h]["q_proj"][1] @ adapters[h]["q_proj"][0])
        for h in adapters
    )
    assert np.allclose(b_cat @ a_cat, expected_q, atol=1e-5)

    out_dir = save_super_adapter_artifact(merged_k, tmp_path / "sa")
    assert (out_dir / "super_adapter_weights.npz").exists()
    meta = json.loads((out_dir / "super_adapter_report.json").read_text(encoding="utf-8"))
    assert meta["merged_rank"] == 24
    assert "expected_random_cosine" in meta["orthogonality"]


def test_sft_trace_normalizer_decodes_json_args() -> None:
    row = {
        "reward": 0.9,
        "harness": "hermes",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "place", "arguments": '{"id": 4, "x": 10.0, "y": 20.0}'}}
                ],
            }
        ],
    }
    clean = normalize_sft_trace_row(row)
    assert clean is not None
    args = clean["messages"][0]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, dict) and args["id"] == 4


def test_run_live_spindle_uses_capture_grpo_and_saves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_live_spindle validates traces, uses group-relative GRPO + prompt masking, rotates tasks, and saves."""
    # Install lightweight stub `tinker` module
    fake_tinker = py_types.ModuleType("tinker")
    fake_types = py_types.ModuleType("tinker.types")

    class _Datum:
        def __init__(self, model_input: Any, loss_fn_inputs: dict[str, Any]) -> None:
            self.model_input = model_input
            self.loss_fn_inputs = loss_fn_inputs

    class _ModelInput:
        @staticmethod
        def from_ints(ids: list[int]) -> list[int]:
            return list(ids)

    class _AdamParams:
        def __init__(self, learning_rate: float) -> None:
            self.learning_rate = learning_rate

    fake_types.Datum = _Datum  # type: ignore[attr-defined]
    fake_types.ModelInput = _ModelInput  # type: ignore[attr-defined]
    fake_types.AdamParams = _AdamParams  # type: ignore[attr-defined]
    fake_tinker.types = fake_types  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tinker", fake_tinker)
    monkeypatch.setitem(sys.modules, "tinker.types", fake_types)

    class _DoneFuture:
        def __init__(self, val: Any) -> None:
            self._val = val

        def result(self) -> Any:
            return self._val

    class _FakeTrainClient:
        def __init__(self, name: str) -> None:
            self.name = name
            self.fb_calls: list[list[Any]] = []
            self.optim_calls: int = 0
            self.saved: list[str] = []

        def forward_backward(self, datums: list[Any], loss_fn: str) -> _DoneFuture:
            assert loss_fn == "importance_sampling"
            self.fb_calls.append(datums)
            return _DoneFuture({"ok": True})

        def optim_step(self, _params: Any) -> _DoneFuture:
            self.optim_calls += 1
            return _DoneFuture({"ok": True})

        def save_state(self, name: str) -> _DoneFuture:
            self.saved.append(name)
            return _DoneFuture(f"ckpt://{name}")

    class _FakeService:
        def __init__(self) -> None:
            self.clients: dict[str, _FakeTrainClient] = {}

        def create_lora_training_client(self, base_model: str, rank: int, seed: int) -> _FakeTrainClient:
            del base_model, rank, seed
            cli = _FakeTrainClient(f"cli_{len(self.clients)}")
            self.clients[cli.name] = cli
            return cli

    # Create valid trace files with 2 distinct tasks so step 1 & step 2 consume disjoint groups
    trace_files: dict[str, Path] = {}
    for h in ("hermes", "pi", "opencode"):
        p = tmp_path / f"rollouts_{h}.json"
        rows = [
            {
                "task_id": "t_1",
                "reward": 0.2,
                "turns": [{"prompt_token_ids": [1, 2, 3], "completion_token_ids": [10, 11], "per_token_logps": [-0.3, -0.4]}],
            },
            {
                "task_id": "t_1",
                "reward": 0.8,
                "turns": [{"prompt_token_ids": [1, 2, 3], "completion_token_ids": [12, 13], "per_token_logps": [-0.1, -0.2]}],
            },
            {
                "task_id": "t_2",
                "reward": 0.1,
                "turns": [{"prompt_token_ids": [4, 5], "completion_token_ids": [20], "per_token_logps": [-0.5]}],
            },
            {
                "task_id": "t_2",
                "reward": 0.9,
                "turns": [{"prompt_token_ids": [4, 5], "completion_token_ids": [21], "per_token_logps": [-0.2]}],
            },
        ]
        p.write_text(json.dumps(rows), encoding="utf-8")
        trace_files[h] = p

    svc = _FakeService()
    summary = run_live_spindle("Qwen/Qwen3.5-4B", 16, 2, trace_files, tmp_path / "live_out", service_client=svc)
    assert summary["mode"] == "live_spindle_grpo_offline_replay"
    assert len(summary["checkpoints"]) == 3
    assert summary["grpo_health_summary"]["mean_groups_per_step_per_harness"] == 1.0
    assert summary["grpo_health_summary"]["truncated_rollout_frac"] == 0.0
    assert summary["grpo_health_summary"]["no_learning_signal"] is False
    for cli in svc.clients.values():
        assert cli.optim_calls == 2
        assert len(cli.saved) == 1
        # Only the importance-sampling keys are sent; masking is carried by zero advantages.
        d_step1 = cli.fb_calls[0][0].loss_fn_inputs
        assert set(d_step1) == {"target_tokens", "logprobs", "advantages"}
        # Step 1 uses t_1 (prompt len 3 -> 2 prompt positions with advantage 0.0)
        assert d_step1["advantages"][:2] == [0.0, 0.0] and d_step1["advantages"][2] < 0.0
        # Step 2 rotates to t_2 (prompt len 2 -> 1 prompt position with advantage 0.0)
        d_step2 = cli.fb_calls[1][0].loss_fn_inputs
        assert len(d_step2["advantages"]) == 2 and d_step2["advantages"][0] == 0.0

    # Refuses incomplete trace rows instead of inventing all-1.0 weights
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"task_id": "x", "reward": 0.5, "turns": [{"completion_token_ids": [1, 2]}]}]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required"):
        load_and_group_rollouts(bad, "hermes")


def test_spindle_dry_run_end_to_end(tmp_path: Path) -> None:
    res = run_dry_run(tmp_path, steps=1, k_group=2, max_elements=15, seed=123)
    assert res["mode"] == "smoke_check_only_no_gpu_learning"
    assert res["cost_attribution"]["num_adapters"] == 3
    assert "separate_cost_usd" not in res["cost_attribution"]
    assert "init_grid" in res["measured_baselines_val"]
    assert "scripted_repair" in res["measured_baselines_val"]
    assert (tmp_path / "dry_run_report.json").exists()
    assert (tmp_path / "before_after_panel.png").exists()
    assert (tmp_path / "super_adapter" / "super_adapter_weights.npz").exists()


def test_lora_linear_soup_and_paired_bootstrap_eval() -> None:
    s100 = {"q_proj": (np.full((4, 8), 1.0, dtype=np.float32), np.full((8, 4), 2.0, dtype=np.float32))}
    s200 = {"q_proj": (np.full((4, 8), 3.0, dtype=np.float32), np.full((8, 4), 4.0, dtype=np.float32))}
    s300 = {"q_proj": (np.full((4, 8), 5.0, dtype=np.float32), np.full((8, 4), 6.0, dtype=np.float32))}

    souped = merge_lora_linear(
        {"S300": s300, "S200": s200, "S100": s100},
        weights={"S300": 0.50, "S200": 0.35, "S100": 0.15},
    )
    a_avg, b_avg = souped["merged_weights"]["q_proj"]
    assert souped["combination_type"] == "linear"
    assert np.allclose(a_avg, 0.50 * 5.0 + 0.35 * 3.0 + 0.15 * 1.0)
    assert np.allclose(b_avg, 0.50 * 6.0 + 0.35 * 4.0 + 0.15 * 2.0)

    base_recs = [
        {"task_id": "t1", "cs": 0.80, "strict_pass": True, "tool_calls": 10, "output_tokens": 1000},
        {"task_id": "t2", "cs": 0.20, "strict_pass": False, "tool_calls": 12, "output_tokens": 1200},
    ]
    adp_recs = [
        {"task_id": "t1", "cs": 0.90, "strict_pass": True, "tool_calls": 6, "output_tokens": 600},
        {"task_id": "t2", "cs": 0.85, "strict_pass": True, "tool_calls": 8, "output_tokens": 800},
    ]
    paired = compare_paired_runs(base_recs, adp_recs, n_bootstrap=200, seed=7)
    assert paired["paired_tasks"] == 2
    assert paired["both_solved_count"] == 1
    assert paired["both_solved_tool_calls_pct_change"] == -40.0
    assert paired["both_solved_output_tokens_pct_change"] == -40.0
    assert paired["cs_lift"] > 0.30
