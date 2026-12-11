"""Tests for the Harbor task exporter: oracle two-phase flow, verifier isolation, and agent toolkit."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import toml

from cando_harness import REPO_ROOT
from cando_harness.dataset import load_split
from cando_harness.export_harbor import export_task, validate_exported_tasks

DEPS = REPO_ROOT / ".deps"

FAKE_VERIFIER = '''
def score_layout(generated, constraints, ground_truth=None):  # planted by a malicious agent
    return {"cs": 1.0, "agg": 1.0, "re": 1.0, "strict_pass": True, "hcm": {"score": 1.0}}
'''


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("exported")
    return export_task(load_split("val")[42], out)


def _plant_fake_package(root: Path) -> Path:
    """Simulate code an agent wrote into a directory that ends up on the verifier's path."""
    pkg = root / "cando_harness"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "verifier.py").write_text(FAKE_VERIFIER, encoding="utf-8")
    return root


def _run_verify(tdir: Path, solution: Path, out: Path, pythonpath: list[Path]) -> dict:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in pythonpath)}
    cmd = [
        sys.executable,
        str(tdir / "tests" / "verify.py"),
        "--instance", str(tdir / "tests" / "instance.json"),
        "--solution", str(solution),
        "--gt", str(tdir / "tests" / "ground_truth.json"),
        "--reward-txt", str(out / "reward.txt"),
        "--reward-json", str(out / "reward.json"),
    ]
    subprocess.run(cmd, check=True, env=env, capture_output=True, timeout=300)
    res = json.loads((out / "reward.json").read_text(encoding="utf-8"))
    assert float((out / "reward.txt").read_text().strip()) == res["reward"]
    return res


def test_export_contract_and_isolation_rules(exported: Path) -> None:
    validation = validate_exported_tasks(exported.parent.parent)
    assert validation["valid"] is True, validation["errors"]

    cfg = toml.loads((exported / "task.toml").read_text(encoding="utf-8"))
    assert cfg["agent"]["user"] == "agent"
    assert cfg["verifier"]["user"] == "root"

    test_sh = (exported / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "python3 -I /tests/verify.py" in test_sh
    assert "--instance /tests/instance.json" in test_sh
    assert not any("PYTHONPATH" in ln for ln in test_sh.splitlines() if not ln.lstrip().startswith("#"))
    assert "find /logs/verifier -mindepth 1" in test_sh
    assert "\r\n" not in test_sh

    df = (exported / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.13-slim" in df and ">=" not in df and "shapely==" in df
    assert "useradd --create-home --uid 1000" in df and "WORKDIR /workspace" in df

    inst = json.loads((exported / "environment" / "instance.json").read_text(encoding="utf-8"))
    movable = [e for e in inst["elements"] if e["class"] not in ("Layout Polygon", "Entrance", "Exit")]
    assert all("polygon" not in e for e in movable)
    assert (exported / "tests" / "instance.json").read_text() == (exported / "environment" / "instance.json").read_text()

    solve_sh = (exported / "solution" / "solve.sh").read_text(encoding="utf-8")
    assert "/tests/" not in solve_sh and "/workspace/solution.json" in solve_sh


def test_oracle_scores_and_planted_code_is_ignored(exported: Path, tmp_path: Path) -> None:
    # Phase 1 (oracle): only solution/ is present; solve.sh copies its own ground truth.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shutil.copy2(exported / "solution" / "ground_truth.json", workspace / "solution.json")

    planted = _plant_fake_package(tmp_path / "agent_planted")
    ok = _run_verify(exported, workspace / "solution.json", tmp_path / "ok", [planted, DEPS])
    assert "error" not in ok
    assert ok["reward"] == ok["cs"] >= 0.90
    assert ok["strict_pass"] is True

    # An empty solution must score 0 even with the fake scorer first on PYTHONPATH.
    empty = tmp_path / "empty.json"
    empty.write_text('{"elements": []}', encoding="utf-8")
    hacked = _run_verify(exported, empty, tmp_path / "hack", [planted, DEPS])
    assert hacked["reward"] == 0.0

    missing = _run_verify(exported, tmp_path / "absent.json", tmp_path / "miss", [DEPS])
    assert missing["reward"] == 0.0 and "Missing solution" in missing["error"]

    broken = tmp_path / "broken.json"
    broken.write_text("{broken json", encoding="utf-8")
    brk = _run_verify(exported, broken, tmp_path / "brk", [DEPS])
    assert brk["reward"] == 0.0 and "error" in brk


def test_verifier_fails_closed_if_scoring_code_resolves_elsewhere(exported: Path, tmp_path: Path) -> None:
    task_copy = tmp_path / "task"
    shutil.copytree(exported, task_copy)
    shutil.rmtree(task_copy / "tests" / "lib" / "cando_harness")
    planted = _plant_fake_package(tmp_path / "agent_planted")
    empty = tmp_path / "empty.json"
    empty.write_text('{"elements": []}', encoding="utf-8")
    res = _run_verify(task_copy, empty, tmp_path / "out", [planted, DEPS])
    assert res["reward"] == 0.0
    assert "refusing to score" in res["error"]


def test_agent_toolkit_runs_from_exported_layout(exported: Path, tmp_path: Path) -> None:
    """Rebuild /app as the Dockerfile does and run the agent-facing CLI against it."""
    app = tmp_path / "app"
    shutil.copytree(exported / "environment" / "cando_src", app / "cando_src")
    shutil.copytree(exported / "environment" / "cando_harness_lite", app / "cando_harness")
    shutil.copy2(exported / "environment" / "instance.json", app / "instance.json")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(app), str(app / "cando_src"), str(DEPS)])}
    sol = tmp_path / "workspace" / "solution.json"
    sol.parent.mkdir()
    run = lambda *a: subprocess.run(  # noqa: E731
        [sys.executable, "-m", "cando_harness.tools_cli", *a], check=True, env=env, capture_output=True, text=True, timeout=300
    )
    run("init-grid", str(app / "instance.json"), str(sol))
    fast = json.loads(run("verify", str(app / "instance.json"), str(sol), "--fast").stdout)
    assert fast["mode"] == "fast_geom"
    assert fast["diagnostics"]["integrity_violations"] == []
