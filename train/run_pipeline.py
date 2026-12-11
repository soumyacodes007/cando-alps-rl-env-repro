"""Unified CLI orchestrating ALPS-Bench hygiene, benchmarks, Harbor export, and smoke checks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from cando_harness import REPO_ROOT
from cando_harness.dataset import filter_decontaminated, load_split, select_stratified, verify_zero_overlap
from cando_harness.eval_suite import render_before_after_panel, summarize_harness_runs
from cando_harness.export_harbor import export_harbor_suite, validate_exported_tasks
from cando_harness.tools_cli import init_grid_layout, run_scripted_repair
from cando_harness.verifier import compute_fast_cs, render_layout_png, score_layout

TRAIN_DIR = REPO_ROOT / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from spindle_multilora_grpo import run_dry_run  # noqa: E402


def run_verifier_benchmark(out_dir: Path, n_val: int = 15, max_elements: int = 23) -> dict[str, object]:
    """Benchmark partial geometric check, reference-free full CS, and deterministic baselines on `val`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    val_all = load_split("val")
    sample = select_stratified(val_all, n_val, max_elements=max_elements)

    rows = []
    init_records = []
    repair_records = []
    oracle_records = []
    first_pair = None

    for task in sample:
        gt = task.ground_truth
        assert gt is not None
        cons = task.constraints

        fast_gt = compute_fast_cs(gt, cons)
        full_cs_only = score_layout(gt, cons, ground_truth=None)
        full_gt = score_layout(gt, cons, ground_truth=gt)

        t0 = time.perf_counter()
        init_sol = init_grid_layout(cons)
        init_res = score_layout(init_sol, cons, ground_truth=None)
        init_dt = time.perf_counter() - t0

        t1 = time.perf_counter()
        rep_sol, rep_calls = run_scripted_repair(cons, max_steps=10)
        rep_res = score_layout(rep_sol, cons, ground_truth=None)
        rep_dt = time.perf_counter() - t1

        rows.append(
            {
                "task_id": task.task_id,
                "complexity": task.complexity,
                "num_elements": task.num_elements,
                "site_area_m2": task.site_area_m2,
                "fast_geom_ms": fast_gt["elapsed_ms"],
                "full_cs_only_ms": full_cs_only["elapsed_ms"],
                "full_with_re_ms": full_gt["elapsed_ms"],
                "init_cs": init_res["cs"],
                "init_hc_geo": init_res["hcm"]["hc_geo"],
                "scripted_repair_cs": rep_res["cs"],
                "scripted_repair_hc_geo": rep_res["hcm"]["hc_geo"],
                "oracle_cs": full_gt["cs"],
                "oracle_agg": full_gt["agg"],
            }
        )
        init_records.append(
            {
                "task_id": task.task_id,
                "cs": init_res["cs"],
                "hc_geo": init_res["hcm"]["hc_geo"],
                "hc_flow": init_res["hcm"]["hc_flow"],
                "hcm_score": init_res["hcm"]["score"],
                "strict_pass": init_res["strict_pass"],
                "tool_calls": 1,
                "elapsed_s": round(init_dt, 3),
            }
        )
        repair_records.append(
            {
                "task_id": task.task_id,
                "cs": rep_res["cs"],
                "hc_geo": rep_res["hcm"]["hc_geo"],
                "hc_flow": rep_res["hcm"]["hc_flow"],
                "hcm_score": rep_res["hcm"]["score"],
                "strict_pass": rep_res["strict_pass"],
                "tool_calls": rep_calls,
                "elapsed_s": round(rep_dt, 3),
            }
        )
        oracle_records.append(
            {
                "task_id": task.task_id,
                "cs": full_gt["cs"],
                "hc_geo": full_gt["hcm"]["hc_geo"],
                "hc_flow": full_gt["hcm"]["hc_flow"],
                "hcm_score": full_gt["hcm"]["score"],
                "strict_pass": full_gt["strict_pass"],
                "tool_calls": 0,
                "elapsed_s": round(float(full_gt["elapsed_ms"]) / 1000.0, 3),
            }
        )
        print(
            f"[bench {len(rows)}/{len(sample)}] {task.task_id} elems={task.num_elements} "
            f"fast={fast_gt['elapsed_ms']}ms full_cs={full_cs_only['elapsed_ms']}ms "
            f"init={init_res['cs']:.3f} rep={rep_res['cs']:.3f} oracle={full_gt['cs']:.3f}",
            flush=True,
        )
        if first_pair is None:
            first_pair = (task.task_id, gt, full_gt, init_sol, init_res, rep_sol, rep_res)

    hyg = verify_zero_overlap()
    clean_train, dropped = filter_decontaminated(load_split("train"), val_all + load_split("test"))

    mean = lambda k: round(sum(float(r[k]) for r in rows) / max(1, len(rows)), 2)
    summary = {
        "hygiene_raw": hyg,
        "decontaminated_train_count": len(clean_train),
        "dropped_train_ids": dropped,
        "benchmarked_count": len(rows),
        "mean_fast_geom_ms": mean("fast_geom_ms"),
        "mean_full_cs_only_ms": mean("full_cs_only_ms"),
        "mean_full_with_re_ms": mean("full_with_re_ms"),
        "baselines_val": {
            "init_grid": summarize_harness_runs(init_records),
            "scripted_repair": summarize_harness_runs(repair_records),
            "oracle_reference": summarize_harness_runs(oracle_records),
        },
        "rows": rows,
    }
    (out_dir / "verifier_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if first_pair is not None:
        tid, gt, full_gt, init_sol, init_res, rep_sol, rep_res = first_pair
        render_layout_png(gt, out_dir / "sample_layout_oracle.png", title=f"Oracle Reference Ground Truth ({tid}): CS={full_gt['cs']}")
        render_before_after_panel(
            init_sol,
            rep_sol,
            init_res,
            rep_res,
            out_dir / "before_after_panel.png",
            left_label=f"Before (init-grid, {tid})",
            right_label=f"After (scripted-repair, {tid})",
            suptitle="ALPS-Bench Baseline Init-Grid vs Deterministic Scripted Repair (No Oracle)",
        )

    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="OpenEnv + Harbor + CANDO pipeline CLI")
    p.add_argument("stage", choices=["benchmark", "export-harbor", "dry-run", "all"])
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts")
    args = p.parse_args(argv)

    results: dict[str, object] = {}
    if args.stage in ("benchmark", "all"):
        results["benchmark"] = run_verifier_benchmark(args.out_dir)
    if args.stage in ("export-harbor", "all"):
        manifest = export_harbor_suite(n_train=10, n_val=10, max_elements=24)
        val = validate_exported_tasks(REPO_ROOT / "harbor_tasks" / "alps_bench")
        results["harbor_export"] = {"counts": manifest["counts"], "validation": val}
    if args.stage in ("dry-run", "all"):
        results["dry_run"] = run_dry_run(args.out_dir, steps=2, k_group=2, max_elements=18)

    print(
        json.dumps(
            {k: v for k, v in results.items() if k != "benchmark"}
            | (
                {"benchmark_summary": {k: v for k, v in results["benchmark"].items() if k != "rows"}}
                if "benchmark" in results
                else {}
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
