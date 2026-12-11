"""Optional: the trainer's calls and payloads against the real `tinker` client library (`pip install tinker`).

Only the network server is faked; `tinker.types` (Datum, ModelInput, AdamParams, TensorData) is real,
and every call's arguments are bound to the real `ServiceClient` / `TrainingClient` signatures.
"""

from __future__ import annotations

import inspect
import json
import sys
import typing
from pathlib import Path
from typing import Any

import pytest

tinker = pytest.importorskip("tinker")
from tinker import types  # noqa: E402

from cando_harness import REPO_ROOT  # noqa: E402

TRAIN_DIR = REPO_ROOT / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from spindle_multilora_grpo import run_live_spindle  # noqa: E402


def test_loss_fn_and_optimizer_types() -> None:
    assert "importance_sampling" in typing.get_args(types.LossFnType)
    assert types.AdamParams in typing.get_args(types.OptimParams)


class _Fut:
    def __init__(self, v: Any) -> None:
        self.v = v

    def result(self) -> Any:
        return self.v


class _CheckedClient:
    """Binds every call to the real TrainingClient signature and type-checks the payload."""

    def __init__(self) -> None:
        self.datums: list[Any] = []

    def _bind(self, name: str, *a: Any, **kw: Any) -> None:
        inspect.signature(getattr(tinker.TrainingClient, name)).bind(None, *a, **kw)

    def forward_backward(self, data: list[Any], loss_fn: str) -> _Fut:
        self._bind("forward_backward", data, loss_fn)
        assert loss_fn in typing.get_args(types.LossFnType)
        assert all(isinstance(d, types.Datum) for d in data)
        self.datums.extend(data)
        return _Fut(None)

    def optim_step(self, params: Any) -> _Fut:
        self._bind("optim_step", params)
        assert isinstance(params, types.AdamParams)
        return _Fut(None)

    def save_state(self, name: str) -> _Fut:
        self._bind("save_state", name)
        return _Fut(types.SaveWeightsResponse(path=f"tinker://run/weights/{name}"))

    def save_weights_for_sampler(self, name: str) -> _Fut:
        self._bind("save_weights_for_sampler", name)
        return _Fut(types.SaveWeightsForSamplerResponse(path=f"tinker://run/sampler_weights/{name}"))


class _CheckedService:
    def __init__(self) -> None:
        self.clients: list[_CheckedClient] = []

    def create_lora_training_client(self, **kw: Any) -> _Fut:
        inspect.signature(tinker.ServiceClient.create_lora_training_client).bind(None, **kw)
        self.clients.append(_CheckedClient())
        return _Fut(self.clients[-1])  # tinker >= 0.42 returns a future of the client


def test_offline_run_against_real_tinker_types(tmp_path: Path) -> None:
    traces: dict[str, Path] = {}
    for h in ("hermes", "pi", "opencode"):
        rows = [
            {"task_id": "t1", "reward": r, "ok": True, "turns": [{"prompt_token_ids": [1, 2, 3], "completion_token_ids": [4, 5], "per_token_logps": [-0.2, -0.3]}]}
            for r in (0.1, 0.6, 0.9)
        ]
        traces[h] = tmp_path / f"{h}.json"
        traces[h].write_text(json.dumps(rows), encoding="utf-8")

    svc = _CheckedService()
    summary = run_live_spindle("Qwen/Qwen3.5-4B", 16, 1, traces, tmp_path / "out", service_client=svc)
    assert summary["grpo_health_summary"]["total_datums_sent"] == 9
    assert summary["checkpoints"]["pi"] == "tinker://run/weights/step_0001_pi"
    assert summary["sampler_checkpoints"]["pi"] == "tinker://run/sampler_weights/final_0001_pi"
    d = svc.clients[0].datums[0]
    assert set(d.loss_fn_inputs) == {"target_tokens", "logprobs", "advantages"}
    assert all(isinstance(v, types.TensorData) for v in d.loss_fn_inputs.values())
    assert d.model_input.length == 4  # full sequence minus the last token
