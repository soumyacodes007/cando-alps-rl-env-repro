"""Harbor verifier entrypoint for ALPS-Bench (CANDO LayoutScorer).

Imports the scoring code only from `tests/lib` (uploaded at verification time) and fails
closed with reward 0 if it would resolve from anywhere else.
"""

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

    reward_txt.write_text(f"{float(result['reward']):.4f}\n", encoding="utf-8")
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
