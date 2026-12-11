"""Tests for the OpenEnv rollout integration, GRPO grouping, preflight, and online training mode.

Source-level contract checks run when the upstream checkouts are available:
  OPENENV_SRC_DIR=<OpenEnv repo>   -> our CLI flags must exist on `openenv harbor rollout`
  HARBOR_SRC_DIR=<harbor>/src      -> exported task.toml must validate with Harbor's TaskConfig
"""

from __future__ import annotations

import ast
import json
import os
import sys
import types as py_types
from pathlib import Path
from typing import Any

import pytest

from cando_harness import REPO_ROOT
from cando_harness.openenv_rollouts import (
    ROLLOUT_FLAGS_USED,
    build_rollout_plan,
    load_rollout_groups,
    make_openenv_rollout_fn,
    thinking_off_guaranteed,
)

TRAIN_DIR = REPO_ROOT / "train"
INFRA_DIR = REPO_ROOT / "infra"
for _d in (TRAIN_DIR, INFRA_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from spindle_multilora_grpo import preflight_offline_groups, run_live_spindle  # noqa: E402


def _turn(p: list[int], c: list[int], **kw: Any) -> dict[str, Any]:
    return {"prompt_token_ids": p, "completion_token_ids": c, "per_token_logps": [-0.1] * len(c), **kw}


def _result(task_id: str, reward: float | None, turns: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    return {"task_id": task_id, "reward": reward, "ok": True, "rollout_type": "train", "findings": [], "turns": turns, **kw}


def test_openenv_result_contract(tmp_path: Path) -> None:
    rows = [
        _result("t1", 0.2, [_turn([1, 2], [3, 4])]),
        _result("t1", 0.8, [_turn([1, 2], [5, 6], loss_mask=[0, 0, 1, 0])]),
        _result("t1", None, [_turn([1], [2])]),                                  # verifier never ran
        _result("t1", 0.5, [_turn([1], [2])], ok=False, error="sandbox died"),     # failed rollout
        _result("t1", 0.5, [_turn([1], [2])], rollout_type="eval"),               # no token ids
        _result("t1", 0.5, [_turn([1], [2])], findings=["[FATAL] token mismatch"]),
        _result("t1", 0.5, [_turn([1], [2], role="auxiliary"), _turn([1], [2], discarded=True), _turn([1], [2], trainable=False)]),
        {"summary": "not a rollout"},
    ]
    f = tmp_path / "rep0.json"
    f.write_text(json.dumps(rows), encoding="utf-8")
    stats: dict[str, int] = {}
    groups = load_rollout_groups(f, "pi", stats=stats)
    assert len(groups) == 1 and len(groups[0]) == 2
    assert stats["kept"] == 2
    assert stats["skipped_failed_or_unverified"] == 2
    assert stats["skipped_eval_only"] == 1
    assert stats["skipped_fatal_findings"] == 1
    assert stats["skipped_no_trainable_turns"] == 1
    assert groups[0][1].turns[0].completion_loss_mask == [1, 0]

    for bad_turn, msg in (
        (_turn([1, 2], [3], loss_mask=[1, 0, 1]), "prompt tokens"),
        (_turn([1, 2], [3], loss_mask=[0, 1]), "cover prompt plus completion"),
        ({"prompt_token_ids": [1], "completion_token_ids": [2, 3], "per_token_logps": [-0.1]}, "per_token_logps"),
        ({"completion_token_ids": [2]}, "missing required"),
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps([_result("t", 0.5, [bad_turn])]), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            load_rollout_groups(bad, "pi")


def test_k_repeat_files_form_grpo_groups(tmp_path: Path) -> None:
    for k, rewards in enumerate(((0.1, 0.4), (0.9, 0.4), (0.3, 0.4))):
        rows = [_result(f"task_{i}", r, [_turn([1, 2], [3 + k])]) for i, r in enumerate(rewards)]
        out = tmp_path / "hermes" / f"rep{k}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows), encoding="utf-8")
    groups = load_rollout_groups(tmp_path / "hermes", "hermes")
    assert sorted(len(g) for g in groups) == [3, 3]
    report = preflight_offline_groups({"hermes": groups})
    assert report["hermes"]["groups_with_signal"] == 1  # task_1 has identical rewards -> degenerate


def test_preflight_fails_before_any_gpu_client(tmp_path: Path) -> None:
    """One rollout per task (the old runner's output) must be rejected before clients are created."""
    traces: dict[str, Path] = {}
    for h in ("hermes", "pi", "opencode"):
        p = tmp_path / f"{h}.json"
        p.write_text(json.dumps([_result(f"t{i}", 0.1 * i, [_turn([1], [2])]) for i in range(5)]), encoding="utf-8")
        traces[h] = p

    class _NoClients:
        def create_lora_training_client(self, **_: Any) -> None:
            raise AssertionError("a GPU client was created despite unusable traces")

    with pytest.raises(ValueError, match="k-repeats"):
        run_live_spindle("Qwen/Qwen3.5-4B", 16, 1, traces, tmp_path / "out", service_client=_NoClients())


def test_rollout_plan_uses_only_real_openenv_flags(tmp_path: Path) -> None:
    plan = build_rollout_plan(llm_url="http://x/v1", model="Qwen/Qwen3.5-4B", dataset=tmp_path, out_dir=tmp_path, n_tasks=10, k_repeats=4)
    assert len(plan) == 12
    assert {s["out_file"] for s in plan} == {str(tmp_path / h / f"rep{k}.json") for h in ("hermes", "pi", "opencode") for k in range(4)}
    for spec in plan:
        flags = {a for a in spec["cmd"] if a.startswith("-")}
        assert flags <= ROLLOUT_FLAGS_USED
        assert "--extra-body" not in spec["cmd"]
    with pytest.raises(ValueError, match="k_repeats"):
        build_rollout_plan(llm_url="u", model="m", dataset=tmp_path, out_dir=tmp_path, k_repeats=1)
    assert thinking_off_guaranteed("Qwen/Qwen3.5-4B") and not thinking_off_guaranteed("tinker://abc/sampler")


def _openenv_rollout_options(src_dir: Path) -> set[str]:
    tree = ast.parse((src_dir / "src" / "openenv" / "cli" / "commands" / "harbor.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "rollout")
    opts: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "Option":
            opts |= {a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("-")}
    return opts


@pytest.mark.skipif(not os.environ.get("OPENENV_SRC_DIR"), reason="set OPENENV_SRC_DIR to an OpenEnv checkout")
def test_flags_exist_in_openenv_source() -> None:
    opts = _openenv_rollout_options(Path(os.environ["OPENENV_SRC_DIR"]))
    assert ROLLOUT_FLAGS_USED <= opts, sorted(ROLLOUT_FLAGS_USED - opts)
    assert "--extra-body" not in opts


@pytest.mark.skipif(not os.environ.get("HARBOR_SRC_DIR"), reason="set HARBOR_SRC_DIR to <harbor>/src")
def test_exported_task_validates_with_harbor_taskconfig(tmp_path: Path) -> None:
    from cando_harness.dataset import load_split
    from cando_harness.export_harbor import export_task, validate_exported_tasks

    export_task(load_split("val")[11], tmp_path)
    res = validate_exported_tasks(tmp_path)
    assert res["harbor_task_config_validated"] is True
    assert res["valid"] is True, res["errors"]


def _install_fake_tinker(monkeypatch: pytest.MonkeyPatch) -> None:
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


class _Fut:
    def __init__(self, v: Any) -> None:
        self.v = v

    def result(self) -> Any:
        return self.v


class _Sampler:
    def __init__(self, path: str) -> None:
        self.path = path


class _Client:
    def __init__(self) -> None:
        self.fb: list[list[Any]] = []
        self.samplers: list[str] = []

    def forward_backward(self, datums: list[Any], loss_fn: str) -> _Fut:
        assert loss_fn == "importance_sampling"
        self.fb.append(datums)
        return _Fut({})

    def optim_step(self, _p: Any) -> _Fut:
        return _Fut({})

    def save_state(self, name: str) -> _Fut:
        return _Fut(f"tinker://state/{name}")

    def save_weights_for_sampler(self, name: str) -> _Fut:
        self.samplers.append(name)
        return _Fut(_Sampler(f"tinker://sampler/{name}"))


class _Service:
    def __init__(self) -> None:
        self.clients: list[_Client] = []

    def create_lora_training_client(self, **_: Any) -> _Client:
        self.clients.append(_Client())
        return self.clients[-1]


def test_online_mode_collects_k_rollouts_with_current_sampler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_tinker(monkeypatch)
    calls: list[list[str]] = []

    def fake_openenv(cmd: list[str], check: bool = False) -> None:
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        idx = int(cmd[cmd.index("--task-index") + 1])
        rep = int(out.stem.split("rep")[-1])
        out.write_text(json.dumps([_result(f"/tasks/{idx}", 0.2 * rep, [_turn([1, 2], [3, 4])])]), encoding="utf-8")

    fn = make_openenv_rollout_fn(
        llm_url="http://spindle/v1",
        dataset=tmp_path / "tasks",
        out_dir=tmp_path / "online",
        task_indices=[3, 7],
        k_repeats=4,
        runner=fake_openenv,
    )
    svc = _Service()
    summary = run_live_spindle("Qwen/Qwen3.5-4B", 16, 2, None, tmp_path / "out", rollout_fn=fn, service_client=svc)

    assert summary["mode"] == "live_spindle_grpo_online"
    assert summary["grpo_health_summary"]["no_learning_signal"] is False
    assert len(calls) == 2 * 3 * 4  # steps x harnesses x k
    models = {c[c.index("--model") + 1] for c in calls}
    assert models == {f"tinker://sampler/step_{s:04d}_{h}" for s in (1, 2) for h in ("hermes", "pi", "opencode")}
    assert {c[c.index("--task-index") + 1] for c in calls} == {"3", "7"}
    for cli in svc.clients:
        assert len(cli.fb) == 2 and len(cli.fb[0]) == 4  # one datum per rollout in a group of 4
    assert set(summary["sampler_checkpoints"]) == {"hermes", "pi", "opencode"}


def test_runner_dry_run_prints_grpo_ready_plan(capsys: pytest.CaptureFixture[str]) -> None:
    import harbor_modal_runner

    rc = harbor_modal_runner.main(["--llm-url", "http://x/v1", "--dry-run", "-n", "2", "--k-repeats", "3"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan) == 9 and all("--extra-body" not in s["cmd"] for s in plan)


def test_online_model_id_uses_spindle_base_and_sampler_path(tmp_path: Path) -> None:
    seen: list[str] = []

    def fake_openenv(cmd: list[str], check: bool = False) -> None:
        seen.append(cmd[cmd.index("--model") + 1])
        Path(cmd[cmd.index("--out") + 1]).write_text("[]", encoding="utf-8")

    fn = make_openenv_rollout_fn(
        llm_url="http://127.0.0.1:8901/v1", dataset=tmp_path, out_dir=tmp_path / "o",
        task_indices=[0], k_repeats=2, base_model="Qwen/Qwen3.5-4B", runner=fake_openenv,
    )
    assert fn(1, "pi", _Fut(_Sampler("tinker://run/sampler_weights/step_0001_pi")), 0) == []
    assert set(seen) == {"Qwen/Qwen3.5-4B;tinker://run/sampler_weights/step_0001_pi"}
    assert thinking_off_guaranteed(seen[0])
