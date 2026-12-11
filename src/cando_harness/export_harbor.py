"""Harbor task exporter and validator for ALPS-Bench (CANDO) spatial layouts.

Isolation model (each point closes a concrete reward hack):

* The agent runs as the non-root user `agent` (`[agent] user = "agent"`) inside `/workspace`.
  `/app` (agent tools + instance) and the Python site-packages are root-owned and read-only
  to it, so it cannot patch the toolkit, CANDO, shapely or numpy.
* The scoring code and a canonical copy of the instance ship in `tests/`, which Harbor uploads
  only at verification time, and `test.sh` runs `python3 -I` so `PYTHONPATH`, the current
  directory and user site-packages are ignored. Nothing under `/app` or `/workspace` is
  importable by the verifier, and `/app/instance.json` is never trusted.
* `verify.py` refuses to score (reward 0) if `cando_harness`/`cando` resolve anywhere other
  than `tests/lib`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from . import REPO_ROOT, VENDOR_CANDO_SRC
from .dataset import (
    AlpsTask,
    filter_decontaminated,
    load_split,
    select_stratified,
)

AGENT_USER = "agent"
WORKSPACE = "/workspace"
SOLUTION_PATH = f"{WORKSPACE}/solution.json"

# Pins match the versions the local test-suite runs against; CANDO requires Python >=3.13.6,<3.14.
DOCKERFILE_TEMPLATE = """\
FROM python:3.13-slim

RUN pip install --no-cache-dir \\
    "shapely==2.2.0" \\
    "networkx==3.7" \\
    "numpy==2.5.5" \\
    "scipy==1.18.1" \\
    "matplotlib==3.11.2" \\
    "pydantic==2.14.4" \\
    "tqdm==4.70.1"

# Non-root agent (task.toml: [agent] user = "agent"). /app and site-packages stay root-owned.
RUN useradd --create-home --uid 1000 --shell /bin/bash agent \\
 && mkdir -p /workspace \\
 && chown agent:agent /workspace

ENV PYTHONPATH="/app:/app/cando_src"
WORKDIR /workspace

COPY cando_src /app/cando_src
COPY cando_harness_lite /app/cando_harness
COPY instance.json /app/instance.json
RUN chmod -R a+rX,go-w /app
"""

TASK_TOML_TEMPLATE = """\
version = "1.0"

[metadata]
benchmark = "ALPS-Bench"
paper = "arXiv:2610.10044"
split = "{split}"
task_id = "{task_id}"
layout_id = "{layout_id}"
complexity = "{complexity}"
num_elements = {num_elements}
num_movable = {num_movable}
site_area_m2 = {site_area_m2}

[verifier]
timeout_sec = {verifier_timeout}
user = "root"

[agent]
timeout_sec = {agent_timeout}
user = "agent"

[environment]
build_timeout_sec = 900.0
"""

INSTRUCTION_TEMPLATE = """\
# Spatial Layout Design Task — ALPS-Bench ({task_id})

Design a valid operational facility layout for site `{layout_id}` described in `/app/instance.json`
(read-only) and write your final placed layout JSON to `/workspace/solution.json`.

## Site & Asset Summary
- **Site area:** `{site_area_m2}` m^2 (`{num_elements}` total elements, `{num_movable}` movable assets to place)
- **Complexity tier:** `{complexity}`
- **Fixed elements:** `Layout Polygon`, `Entrance`, `Exit` are always taken from the instance; you may omit
  them from your solution. Submitting a materially different or extra fixed element scores `0.0`.
- **Solution format:** `{{"elements": [{{"id": <int>, "class": <str>, "polygon": [[x, y], ...]}}, ...]}}`.
  Only `id`, `class` and `polygon` are read for movable elements.
- **Hard constraints (`HCM == 1.0` required):**
  1. Every movable element class in `/app/instance.json` must appear exactly as many times as listed,
     with the listed `width`/`height` (any rotation; the toolkit below uses 0/90/180/270).
  2. Every movable polygon must stay completely inside `Layout Polygon`.
  3. No illegal element overlaps.
  4. Valid Voronoi vehicle routing (`hc_flow == 1.0`) between `Entrance`, service/parking assets, and `Exit`.

## Recommended Multi-Turn Workflow (Two-Tier Verifier)
Use the pre-installed spatial toolkit (on `PYTHONPATH`):
1. Inspect site bounds, portals, and required elements:
   `python3 -m cando_harness.tools_cli inspect /app/instance.json`
2. Initialize a non-overlapping baseline grid:
   `python3 -m cando_harness.tools_cli init-grid /app/instance.json /workspace/solution.json`
3. Iteratively inspect & repair violations using the **partial geometric check (~10–900 ms, skips Voronoi flow)**:
   `python3 -m cando_harness.tools_cli verify /app/instance.json /workspace/solution.json --fast`
   Adjust elements using:
   - `python3 -m cando_harness.tools_cli place /app/instance.json /workspace/solution.json --id <ID> --x <X> --y <Y> --angle <0|90|180|270>`
   - `python3 -m cando_harness.tools_cli move /app/instance.json /workspace/solution.json --id <ID> --dx <DX> --dy <DY>`
   - `python3 -m cando_harness.tools_cli rotate /app/instance.json /workspace/solution.json --id <ID> --angle <90|180|270>`
4. Once `hc_geo == 1.0`, run full **Voronoi vehicle routing verification** (~2–18 s):
   `python3 -m cando_harness.tools_cli verify /app/instance.json /workspace/solution.json`
5. Ensure `/workspace/solution.json` exists and passes all hard + soft constraints before finishing.
"""

TEST_SH = """\
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
# Drop anything pre-placed in the verifier log dir (e.g. a forged reward.json, or a directory named
# reward.txt meant to crash the write) before scoring; symlinks are removed, not followed.
find /logs/verifier -mindepth 1 -maxdepth 1 -exec rm -rf {} +
cd /tests
# -I ignores PYTHONPATH, the current directory and user site-packages, so nothing the agent
# wrote under /app or /workspace can be imported. The instance comes from /tests, not /app.
python3 -I /tests/verify.py \\
  --instance /tests/instance.json \\
  --solution /workspace/solution.json \\
  --gt /tests/ground_truth.json \\
  --reward-txt /logs/verifier/reward.txt \\
  --reward-json /logs/verifier/reward.json
"""

VERIFY_PY = """\
\"\"\"Harbor verifier entrypoint for ALPS-Bench (CANDO LayoutScorer).

Imports the scoring code only from `tests/lib` (uploaded at verification time) and fails
closed with reward 0 if it would resolve from anywhere else.
\"\"\"

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_LIB = Path(__file__).resolve().parent / "lib"
for _p in (str(_LIB / "cando_src"), str(_LIB)):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)


def _zero(error: str) -> dict:
    return {"reward": 0.0, "cs": 0.0, "re": 0.0, "agg": 0.0, "strict_pass": False, "error": error}


def _load_scorer():
    import cando
    import cando_harness
    from cando_harness.verifier import score_layout

    for mod in (cando_harness, cando, sys.modules["cando_harness.verifier"]):
        origin = Path(mod.__file__).resolve()
        if _LIB not in origin.parents:
            raise ImportError(f"refusing to score: {mod.__name__} resolved outside tests/lib ({origin})")
    return score_layout


def verify_paths(
    instance_path: Path,
    solution_path: Path,
    gt_path: Path,
    reward_txt: Path,
    reward_json: Path,
) -> dict:
    reward_txt.parent.mkdir(parents=True, exist_ok=True)
    reward_json.parent.mkdir(parents=True, exist_ok=True)

    if not solution_path.exists():
        result = _zero(f"Missing solution file: {solution_path}")
    else:
        try:
            score_layout = _load_scorer()
            cons = json.loads(instance_path.read_text(encoding="utf-8"))
            sol = json.loads(solution_path.read_text(encoding="utf-8"))
            gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else None
            result = score_layout(sol, cons, ground_truth=gt)
            # Reward = reference-free Constraint Satisfaction, identical to the RL reward scale.
            result["reward"] = round(float(result["cs"]), 4)
        except Exception as exc:
            result = _zero(f"Verifier failure: {type(exc).__name__}: {exc}")

    reward_txt.write_text(f"{float(result['reward']):.4f}\\n", encoding="utf-8")
    reward_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--instance", type=Path, default=Path("/tests/instance.json"))
    p.add_argument("--solution", type=Path, default=Path("/workspace/solution.json"))
    p.add_argument("--gt", type=Path, default=Path("/tests/ground_truth.json"))
    p.add_argument("--reward-txt", type=Path, default=Path("/logs/verifier/reward.txt"))
    p.add_argument("--reward-json", type=Path, default=Path("/logs/verifier/reward.json"))
    args = p.parse_args()
    res = verify_paths(args.instance, args.solution, args.gt, args.reward_txt, args.reward_json)
    print(json.dumps({"reward": res["reward"], "cs": res["cs"], "agg": res["agg"], "strict_pass": res["strict_pass"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""

SOLVE_SH = """\
#!/usr/bin/env bash
set -euo pipefail
# Harbor uploads only the solution directory during the oracle step (tests/ arrives at verify time).
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cp "${SCRIPT_DIR}/ground_truth.json" /workspace/solution.json
"""

# Container copy of the package __init__: never touches sys.path (the original adds repo-relative
# `.deps`/`vendor` dirs, which inside a container would resolve to agent-reachable locations).
CONTAINER_INIT_PY = '''\
"""Minimal cando_harness package for Harbor containers. Never modifies sys.path."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
VENDOR_CANDO_SRC = REPO_ROOT / "cando_src"


def ensure_cando_on_path() -> None:
    """No-op inside containers: the entrypoint (PYTHONPATH or verify.py) sets the import path."""


__all__ = ["PACKAGE_ROOT", "REPO_ROOT", "VENDOR_CANDO_SRC", "ensure_cando_on_path"]
'''


def _copy_minimal_cando_verifier(dst_cando_src: Path) -> None:
    """Copy strictly the deterministic CANDO verifier subset (no LLM deps)."""
    src_pkg = VENDOR_CANDO_SRC / "cando"
    dst_pkg = dst_cando_src / "cando"
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    dst_pkg.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for fname in ("__init__.py", "errors.py"):
        shutil.copy2(src_pkg / fname, dst_pkg / fname)
    for subdir in ("constants", "evaluation", "agents/verifiers"):
        shutil.copytree(src_pkg / subdir, dst_pkg / subdir, dirs_exist_ok=True, ignore=ignore)
    mv = dst_pkg / "agents" / "verifiers" / "model_verifier.py"
    if mv.exists():
        mv.unlink()
    utils_dst = dst_pkg / "utils"
    utils_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_pkg / "utils" / "__init__.py", utils_dst / "__init__.py")
    shutil.copy2(src_pkg / "utils" / "geometry.py", utils_dst / "geometry.py")
    shutil.copytree(src_pkg / "utils" / "path_finders", utils_dst / "path_finders", dirs_exist_ok=True, ignore=ignore)


def _copy_minimal_harness_pkg(dst_pkg: Path, *, with_tools: bool) -> None:
    src_pkg = REPO_ROOT / "src" / "cando_harness"
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    dst_pkg.mkdir(parents=True, exist_ok=True)
    files = ["dataset.py", "verifier.py"] + (["tools_cli.py"] if with_tools else [])
    for fname in files:
        shutil.copy2(src_pkg / fname, dst_pkg / fname)
    (dst_pkg / "__init__.py").write_text(CONTAINER_INIT_PY, encoding="utf-8")


def export_task(task: AlpsTask, out_dir: Path, agent_timeout: float = 300.0, verifier_timeout: float = 180.0) -> Path:
    """Export one ALPS-Bench task into Harbor task directory format."""
    if task.ground_truth is None:
        raise ValueError(f"Task {task.task_id} has no ground_truth (cannot export verifiable Harbor task)")

    task_dir = out_dir / task.split / task.task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    env_dir = task_dir / "environment"
    tests_dir = task_dir / "tests"
    sol_dir = task_dir / "solution"
    for d in (env_dir, tests_dir, sol_dir):
        d.mkdir(parents=True, exist_ok=True)

    (task_dir / "task.toml").write_text(
        TASK_TOML_TEMPLATE.format(
            split=task.split,
            task_id=task.task_id,
            layout_id=task.layout_id,
            complexity=task.complexity,
            num_elements=task.num_elements,
            num_movable=task.num_movable,
            site_area_m2=task.site_area_m2,
            verifier_timeout=verifier_timeout,
            agent_timeout=agent_timeout,
        ),
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        INSTRUCTION_TEMPLATE.format(
            task_id=task.task_id,
            layout_id=task.layout_id,
            site_area_m2=task.site_area_m2,
            num_elements=task.num_elements,
            num_movable=task.num_movable,
            complexity=task.complexity,
        ),
        encoding="utf-8",
    )

    instance_json = json.dumps(task.constraints)
    gt_json = json.dumps(task.ground_truth)

    # Agent-visible environment: instance (no GT placements) + toolkit, root-owned in the image.
    (env_dir / "instance.json").write_text(instance_json, encoding="utf-8")
    (env_dir / "Dockerfile").write_text(DOCKERFILE_TEMPLATE, encoding="utf-8")
    _copy_minimal_cando_verifier(env_dir / "cando_src")
    _copy_minimal_harness_pkg(env_dir / "cando_harness_lite", with_tools=True)

    # Verifier-only: canonical instance, GT, and its own copy of the scoring code.
    (tests_dir / "instance.json").write_text(instance_json, encoding="utf-8")
    (tests_dir / "ground_truth.json").write_text(gt_json, encoding="utf-8")
    (tests_dir / "verify.py").write_text(VERIFY_PY, encoding="utf-8")
    (tests_dir / "test.sh").write_text(TEST_SH, encoding="utf-8", newline="\n")
    _copy_minimal_cando_verifier(tests_dir / "lib" / "cando_src")
    _copy_minimal_harness_pkg(tests_dir / "lib" / "cando_harness", with_tools=False)

    # Oracle: Harbor uploads only solution/ during the oracle step.
    (sol_dir / "ground_truth.json").write_text(gt_json, encoding="utf-8")
    (sol_dir / "solve.sh").write_text(SOLVE_SH, encoding="utf-8", newline="\n")
    return task_dir


def export_harbor_suite(
    out_dir: Path | None = None,
    n_train: int = 10,
    n_val: int = 10,
    max_elements: int = 24,
) -> dict[str, Any]:
    """Export strictly decontaminated train + held-out val Harbor task suites."""
    target = Path(out_dir) if out_dir else REPO_ROOT / "harbor_tasks" / "alps_bench"
    target.mkdir(parents=True, exist_ok=True)
    # Remove only stale task folders this exporter created (a task.toml inside a split folder).
    for split_dir in ("train", "val"):
        base = target / split_dir
        if base.is_dir():
            for child in base.iterdir():
                if child.is_dir() and (child / "task.toml").is_file() and child.name.startswith(f"{split_dir}-"):
                    shutil.rmtree(child)

    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped_ids = filter_decontaminated(raw_train, val_all + test_all)

    train_sel = select_stratified(clean_train, n_train, max_elements=max_elements)
    val_sel = select_stratified(val_all, n_val, max_elements=max_elements)

    exported: list[dict[str, Any]] = []
    for task in train_sel + val_sel:
        tdir = export_task(task, target)
        exported.append(
            {
                "task_id": task.task_id,
                "split": task.split,
                "layout_id": task.layout_id,
                "complexity": task.complexity,
                "num_elements": task.num_elements,
                "num_movable": task.num_movable,
                "site_area_m2": task.site_area_m2,
                "path": str(tdir.relative_to(REPO_ROOT)).replace("\\", "/"),
            }
        )

    manifest = {
        "benchmark": "ALPS-Bench",
        "task_format": "harbor task.toml (version 1.0)",
        "max_elements_filter": max_elements,
        "dropped_train_contamination_ids": dropped_ids,
        "counts": {"train": len(train_sel), "val": len(val_sel), "total": len(exported)},
        "tasks": exported,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_harbor_task_config() -> Any:
    """Return Harbor's TaskConfig if the `harbor` package (or HARBOR_SRC_DIR checkout) is importable."""
    try:
        from harbor.models.task.config import TaskConfig  # type: ignore

        return TaskConfig
    except Exception:
        pass
    harbor_env = os.environ.get("HARBOR_SRC_DIR", "").strip()
    if not harbor_env or not (Path(harbor_env) / "harbor").is_dir():
        return None
    # A source checkout (not pip-installed) fails in harbor/__init__.py, which reads the installed
    # package version; register `harbor` as a namespace package so only the model modules load.
    import types

    for name in [m for m in sys.modules if m == "harbor" or m.startswith("harbor.")]:
        del sys.modules[name]
    pkg = types.ModuleType("harbor")
    pkg.__path__ = [str(Path(harbor_env) / "harbor")]  # type: ignore[attr-defined]
    sys.modules["harbor"] = pkg
    try:
        from harbor.models.task.config import TaskConfig  # type: ignore

        return TaskConfig
    except Exception:
        return None


def validate_exported_tasks(task_root: Path) -> dict[str, Any]:
    """Validate exported tasks: Harbor schema (when available), file contract, and isolation rules."""
    import toml

    task_tomls = sorted(task_root.rglob("task.toml"))
    checked = 0
    errors: list[str] = []
    warnings: list[str] = []

    TaskConfig = _load_harbor_task_config()
    if TaskConfig is None:
        warnings.append("harbor package not importable; TaskConfig schema validation skipped (set HARBOR_SRC_DIR).")

    def _read(p: Path) -> str:
        return p.read_text(encoding="utf-8") if p.exists() else ""

    for tpath in task_tomls:
        tdir = tpath.parent
        raw = toml.loads(tpath.read_text(encoding="utf-8"))
        if raw.get("version") != "1.0":
            errors.append(f"{tpath}: invalid version {raw.get('version')!r}")
        if TaskConfig is not None:
            try:
                cfg = TaskConfig.model_validate(raw)
                if str(cfg.agent.user) != AGENT_USER:
                    errors.append(f"{tpath}: Harbor parsed agent.user={cfg.agent.user!r}, expected {AGENT_USER!r}")
            except Exception as exc:
                errors.append(f"{tpath}: Harbor TaskConfig rejected it: {exc}")
        if raw.get("agent", {}).get("user") != AGENT_USER:
            errors.append(f"{tpath}: [agent] user must be {AGENT_USER!r} so the agent cannot modify site-packages")

        for req in (
            tdir / "instruction.md",
            tdir / "environment" / "Dockerfile",
            tdir / "environment" / "instance.json",
            tdir / "tests" / "test.sh",
            tdir / "tests" / "verify.py",
            tdir / "tests" / "instance.json",
            tdir / "tests" / "ground_truth.json",
            tdir / "tests" / "lib" / "cando_harness" / "verifier.py",
            tdir / "tests" / "lib" / "cando_src" / "cando" / "evaluation" / "scorer.py",
            tdir / "solution" / "solve.sh",
            tdir / "solution" / "ground_truth.json",
        ):
            if not req.exists():
                errors.append(f"Missing required Harbor artifact: {req}")

        solve_txt = _read(tdir / "solution" / "solve.sh")
        if "/tests/" in solve_txt:
            errors.append(f"{tdir / 'solution' / 'solve.sh'} references /tests/, which is absent during the oracle step")

        test_sh = _read(tdir / "tests" / "test.sh")
        code_lines = [ln for ln in test_sh.splitlines() if not ln.lstrip().startswith("#")]
        if (
            "python3 -I " not in test_sh
            or "--instance /tests/instance.json" not in test_sh
            or any("PYTHONPATH" in ln for ln in code_lines)
        ):
            errors.append(f"{tdir / 'tests' / 'test.sh'} must run `python3 -I` on /tests/instance.json without PYTHONPATH")

        df_txt = _read(tdir / "environment" / "Dockerfile")
        if ">=" in df_txt:
            errors.append(f"{tdir / 'environment' / 'Dockerfile'} contains unpinned '>=' dependency ranges")
        if f"useradd --create-home --uid 1000 --shell /bin/bash {AGENT_USER}" not in df_txt or f"WORKDIR {WORKSPACE}" not in df_txt:
            errors.append(f"{tdir / 'environment' / 'Dockerfile'} must create the non-root agent user and /workspace")

        if _read(tdir / "tests" / "instance.json") != _read(tdir / "environment" / "instance.json"):
            errors.append(f"{tdir}: tests/instance.json differs from environment/instance.json")
        checked += 1

    return {
        "tasks_checked": checked,
        "harbor_task_config_validated": TaskConfig is not None,
        "warnings": warnings,
        "errors": errors,
        "valid": checked > 0 and not errors,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export ALPS-Bench tasks into Harbor task format")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "harbor_tasks" / "alps_bench")
    p.add_argument("--n-train", type=int, default=10)
    p.add_argument("--n-val", type=int, default=10)
    p.add_argument("--max-elements", type=int, default=24)
    args = p.parse_args(argv)

    manifest = export_harbor_suite(
        out_dir=args.out,
        n_train=args.n_train,
        n_val=args.n_val,
        max_elements=args.max_elements,
    )
    validation = validate_exported_tasks(args.out)
    print(
        json.dumps(
            {
                "manifest_counts": manifest["counts"],
                "dropped": manifest["dropped_train_contamination_ids"],
                "validation": validation,
            },
            indent=2,
        )
    )
    return 0 if validation["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
