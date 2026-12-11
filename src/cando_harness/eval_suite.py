"""Evaluation suite: aggregate metrics with 95% CIs, CDF plots, and side-by-side CAD panels."""

from __future__ import annotations

import math
import random
import statistics
from pathlib import Path
from typing import Any


def summarize_harness_runs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-harness mean, stdev, and 95% CI across CS, HCM, strict pass@1, calls, and time."""
    if not records:
        return {"count": 0}
    n = len(records)

    def _mean(k: str) -> float:
        return round(sum(float(r.get(k, 0.0)) for r in records) / n, 4)

    def _ci95(k: str) -> float:
        if n < 2:
            return 0.0
        vals = [float(r.get(k, 0.0)) for r in records]
        return round(1.96 * statistics.stdev(vals) / math.sqrt(n), 4)

    passes = sum(1 for r in records if r.get("strict_pass"))
    hcm1 = sum(1 for r in records if float(r.get("hcm_score", 0.0)) >= 0.999)
    return {
        "count": n,
        "mean_cs": _mean("cs"),
        "cs_ci95": _ci95("cs"),
        "mean_hc_geo": _mean("hc_geo"),
        "mean_hc_flow": _mean("hc_flow"),
        "hcm_compliant_rate": round(hcm1 / n, 4),
        "strict_pass_rate": round(passes / n, 4),
        "mean_tool_calls": _mean("tool_calls"),
        "mean_time_s": _mean("elapsed_s"),
    }


def plot_time_to_solve_cdf(
    series: dict[str, list[dict[str, Any]]],
    out_path: str | Path,
    title: str = "ALPS-Bench Time-to-Solve CDF (Strict Pass: HCM=1.0, CS>=0.70)",
) -> Path:
    """Plot cumulative strict-pass fraction vs elapsed seconds across measured evaluation series."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    max_t = 1.0
    for runs in series.values():
        for r in runs:
            max_t = max(max_t, float(r.get("elapsed_s", 1.0)))

    for label, runs in series.items():
        if not runs:
            continue
        n = len(runs)
        solved_times = sorted(float(r["elapsed_s"]) for r in runs if r.get("strict_pass"))
        xs = [0.0]
        ys = [0.0]
        for idx, t in enumerate(solved_times, start=1):
            xs.extend([t, t])
            ys.extend([(idx - 1) / n, idx / n])
        xs.append(max_t * 1.05)
        ys.append(len(solved_times) / n)
        ax.plot(xs, ys, linewidth=2.2, label=f"{label} ({len(solved_times)}/{n} solved)")

    ax.set_xlabel("Measured Wall-Clock Time (seconds)")
    ax.set_ylabel("Cumulative Strict-Pass Fraction (HCM=1.0, CS>=0.70)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    ax.set_title(title)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def render_before_after_panel(
    broken_layout: dict[str, Any],
    repaired_layout: dict[str, Any],
    broken_metrics: dict[str, Any],
    repaired_metrics: dict[str, Any],
    out_path: str | Path,
    *,
    left_label: str = "Before (Init Grid)",
    right_label: str = "After (Deterministic Repair)",
    suptitle: str = "ALPS-Bench Geometry Inspection & Repair Comparison",
) -> Path:
    """Render side-by-side CAD layout comparison PNG with honest explicit titles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon
    from shapely.geometry import Polygon as ShapelyPolygon

    from . import ensure_cando_on_path

    ensure_cando_on_path()
    from cando.constants.colors import CLASS_COLOR_MAP  # noqa: E402

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    def _bad_ids_from(metrics: dict[str, Any]) -> set[int]:
        ids: set[int] = set()
        d = metrics.get("diagnostics", {})
        for o in d.get("overlaps_top", []):
            ids.add(int(o["element_a_id"]))
            ids.add(int(o["element_b_id"]))
        for b in d.get("out_of_boundaries_top", []):
            ids.add(int(b["element_id"]))
        return ids

    panels = [
        (
            axes[0],
            broken_layout,
            f"{left_label}: CS={broken_metrics.get('cs', 0.0):.3f}, "
            f"hc_geo={broken_metrics.get('hcm', {}).get('hc_geo', broken_metrics.get('hc_geo', 0.0)):.3f}",
            _bad_ids_from(broken_metrics),
        ),
        (
            axes[1],
            repaired_layout,
            f"{right_label}: CS={repaired_metrics.get('cs', 0.0):.3f}, "
            f"hc_geo={repaired_metrics.get('hcm', {}).get('hc_geo', repaired_metrics.get('hc_geo', 0.0)):.3f}",
            _bad_ids_from(repaired_metrics),
        ),
    ]

    for ax, layout, title, hl in panels:
        xs_all: list[float] = []
        ys_all: list[float] = []
        for idx, elem in enumerate(layout.get("elements", [])):
            pts = elem.get("polygon") or []
            if len(pts) < 3:
                continue
            eid = int(elem.get("id", idx))
            cls = elem.get("class", "")
            for x, y in pts:
                xs_all.append(float(x))
                ys_all.append(float(y))
            if cls in ("Layout Polygon", "OBSTACLE LAYOUT"):
                ax.add_patch(MplPolygon(pts, closed=True, fill=False, edgecolor="#111827", linewidth=2.2))
            else:
                color = CLASS_COLOR_MAP.get(cls, "#64748b")
                is_bad = eid in hl
                ax.add_patch(
                    MplPolygon(
                        pts,
                        closed=True,
                        facecolor=color,
                        edgecolor="#dc2626" if is_bad else "#1f2937",
                        linewidth=2.2 if is_bad else 0.9,
                        alpha=0.72 if is_bad else 0.55,
                    )
                )
                try:
                    c = ShapelyPolygon(pts).centroid
                    short = "".join(w[0] for w in cls.split())[:4] or cls[:4]
                    ax.text(c.x, c.y, f"{eid}:{short}", fontsize=6.5, ha="center", va="center")
                except Exception:
                    pass
        if xs_all and ys_all:
            px = max(2.0, (max(xs_all) - min(xs_all)) * 0.06)
            py = max(2.0, (max(ys_all) - min(ys_all)) * 0.06)
            ax.set_xlim(min(xs_all) - px, max(xs_all) + px)
            ax.set_ylim(min(ys_all) - py, max(ys_all) + py)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.set_title(title, fontsize=10.5)

    fig.suptitle(suptitle, fontsize=12.5, y=0.99)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def compare_paired_runs(
    base_records: list[dict[str, Any]],
    adapted_records: list[dict[str, Any]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Task-paired evaluation with bootstrap 95% CIs and solved-intersection efficiency.

    Matches HF Harness Adapters eval practice:
    - Aggregates repeated `k` attempts per `task_id` before pairing
    - Computes task-paired bootstrap 95% CIs on `cs` and `strict_pass` lift
    - Compares `tool_calls` and `output_tokens` strictly on the shared solved
      intersection where BOTH models succeeded on all evaluated attempts.
    """
    def _by_task(recs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            tid = str(r["task_id"])
            grouped.setdefault(tid, []).append(r)
        return grouped

    base_map = _by_task(base_records)
    adp_map = _by_task(adapted_records)
    shared_ids = sorted(set(base_map.keys()) & set(adp_map.keys()))
    if not shared_ids:
        return {"paired_tasks": 0, "error": "No shared task_ids to compare"}

    cs_diffs: list[float] = []
    pass_diffs: list[float] = []
    both_solved_ids: list[str] = []
    base_solved_calls: list[float] = []
    adp_solved_calls: list[float] = []
    base_solved_tokens: list[float] = []
    adp_solved_tokens: list[float] = []

    for tid in shared_ids:
        b_list = base_map[tid]
        a_list = adp_map[tid]
        b_cs = sum(float(r.get("cs", 0.0)) for r in b_list) / len(b_list)
        a_cs = sum(float(r.get("cs", 0.0)) for r in a_list) / len(a_list)
        b_pass = sum(1.0 if r.get("strict_pass") else 0.0 for r in b_list) / len(b_list)
        a_pass = sum(1.0 if r.get("strict_pass") else 0.0 for r in a_list) / len(a_list)
        cs_diffs.append(a_cs - b_cs)
        pass_diffs.append(a_pass - b_pass)

        if b_pass >= 1.0 - 1e-9 and a_pass >= 1.0 - 1e-9:
            both_solved_ids.append(tid)
            base_solved_calls.append(sum(float(r.get("tool_calls", 0.0)) for r in b_list) / len(b_list))
            adp_solved_calls.append(sum(float(r.get("tool_calls", 0.0)) for r in a_list) / len(a_list))
            base_solved_tokens.append(sum(float(r.get("output_tokens", 0.0)) for r in b_list) / len(b_list))
            adp_solved_tokens.append(sum(float(r.get("output_tokens", 0.0)) for r in a_list) / len(a_list))

    rng = random.Random(seed)
    n = len(shared_ids)

    def _boot_ci(vals: list[float]) -> tuple[float, float, float]:
        mean_val = sum(vals) / len(vals)
        if len(vals) == 1:
            return round(mean_val, 4), round(mean_val, 4), round(mean_val, 4)
        means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(max(50, n_bootstrap)))
        lo = means[int(0.025 * len(means))]
        hi = means[min(len(means) - 1, int(0.975 * len(means)))]
        return round(mean_val, 4), round(lo, 4), round(hi, 4)

    cs_lift, cs_lo, cs_hi = _boot_ci(cs_diffs)
    pass_lift, pass_lo, pass_hi = _boot_ci(pass_diffs)

    calls_pct_change = None
    tokens_pct_change = None
    if both_solved_ids:
        b_c = sum(base_solved_calls) / len(both_solved_ids)
        a_c = sum(adp_solved_calls) / len(both_solved_ids)
        if b_c > 0:
            calls_pct_change = round(100.0 * (a_c - b_c) / b_c, 2)
        b_t = sum(base_solved_tokens) / len(both_solved_ids)
        a_t = sum(adp_solved_tokens) / len(both_solved_ids)
        if b_t > 0:
            tokens_pct_change = round(100.0 * (a_t - b_t) / b_t, 2)

    return {
        "paired_tasks": n,
        "cs_lift": cs_lift,
        "cs_lift_ci95": [cs_lo, cs_hi],
        "strict_pass_lift": pass_lift,
        "strict_pass_lift_ci95": [pass_lo, pass_hi],
        "both_solved_count": len(both_solved_ids),
        "both_solved_tool_calls_pct_change": calls_pct_change,
        "both_solved_output_tokens_pct_change": tokens_pct_change,
    }
