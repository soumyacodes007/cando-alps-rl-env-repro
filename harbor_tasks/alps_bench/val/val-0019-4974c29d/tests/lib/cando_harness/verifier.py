"""Deterministic CANDO/ALPS-Bench verifier, fast-mode check, diagnostics, and CAD renderer.

Every scoring entry point (`compute_fast_cs`, `score_layout`) first runs `check_submission`,
which never trusts the submitted layout for anything but movable-element polygons:

* fixed elements (`Layout Polygon`, `Entrance`, `Exit`) are always replaced by the
  canonical ones from the instance, so editing them can never help; a gross edit or an
  extra fixed element is reported as tampering and scored 0;
* movable elements keep only `id`, `class` and `polygon` (CANDO reads an element's own
  `rotation_deg`/`bbox` when present, which a submission could forge);
* per-class movable counts must match the instance exactly;
* malformed JSON shapes, non-numeric or non-finite coordinates and invalid polygons are
  violations, never exceptions, and any exception inside CANDO scores 0 instead of crashing.
"""

from __future__ import annotations

import copy
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon as ShapelyPolygon

from . import ensure_cando_on_path

ensure_cando_on_path()

from cando.agents.verifiers.assembly.agent import AssemblyEvaluator  # noqa: E402
from cando.agents.verifiers.hard_constraints.agent import HardConstraintsEvaluator  # noqa: E402
from cando.agents.verifiers.orientation.agent import OrientationEvaluator  # noqa: E402
from cando.agents.verifiers.proximity.agent import ProximityEvaluator  # noqa: E402
from cando.constants.colors import CLASS_COLOR_MAP  # noqa: E402
from cando.evaluation.scorer import LayoutScorer, ScoringWeights  # noqa: E402

FIXED_ELEMENT_CLASSES = frozenset({"Layout Polygon", "Entrance", "Exit", "OBSTACLE LAYOUT"})

# A submitted fixed element differing from the canonical one by more than
# max(FIXED_TAMPER_ABS_M2, FIXED_TAMPER_REL * area) of symmetric-difference area is tampering.
# Smaller differences (e.g. an agent re-writing coordinates at 1 dp) are silently restored.
FIXED_TAMPER_ABS_M2 = 1.0
FIXED_TAMPER_REL = 0.05

_WEIGHTS = ScoringWeights()
_SCORER: LayoutScorer | None = None
_FAST_HC = HardConstraintsEvaluator()
_FAST_ASM = AssemblyEvaluator()
_FAST_OR = OrientationEvaluator()
_FAST_PR = ProximityEvaluator()


def _get_scorer() -> LayoutScorer:
    global _SCORER
    if _SCORER is None:
        _SCORER = LayoutScorer(_WEIGHTS)
    return _SCORER


def normalize_generated_layout(
    generated: dict[str, Any],
    constraints: dict[str, Any],
) -> dict[str, Any]:
    """Ensure every element has a sequential integer `id` and valid structure (rendering helper)."""
    out = copy.deepcopy(generated)
    if "id" not in out and "id" in constraints:
        out["id"] = constraints["id"]
    elems = out.get("elements", [])
    for idx, elem in enumerate(elems):
        if "id" not in elem or elem["id"] is None:
            elem["id"] = idx
    out["elements"] = elems
    return out


@dataclass
class SubmissionCheck:
    """Result of validating and canonicalising a submitted layout against its instance."""

    layout: dict[str, Any]
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _coerce_polygon(raw: Any) -> tuple[list[list[float]] | None, str | None]:
    """Return `(points, None)` for a list of >= 3 finite `[x, y]` pairs, else `(None, reason)`."""
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return None, "polygon must be a list of at least 3 [x, y] points"
    pts: list[list[float]] = []
    for p in raw:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            return None, "every polygon point must be an [x, y] pair"
        if any(isinstance(v, bool) for v in p):
            return None, "polygon coordinates must be numbers"
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError):
            return None, "polygon coordinates must be numbers"
        if not (math.isfinite(x) and math.isfinite(y)):
            return None, "polygon coordinates must be finite"
        pts.append([x, y])
    try:
        poly = ShapelyPolygon(pts)
    except Exception:
        return None, "polygon could not be constructed"
    if not poly.is_valid or poly.area <= 0.0:
        return None, "polygon must be a valid, non-self-intersecting shape with positive area"
    return pts, None


def _coerce_id(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    if isinstance(raw, str) and raw.strip().lstrip("-").isdigit():
        return int(raw.strip())
    return None


def _sym_diff_area(pts_a: list[list[float]], pts_b: Any) -> float:
    try:
        pa = ShapelyPolygon(pts_a)
        pb = ShapelyPolygon(pts_b)
        if not pa.is_valid:
            pa = pa.buffer(0)
        if not pb.is_valid:
            pb = pb.buffer(0)
        return float(pa.symmetric_difference(pb).area)
    except Exception:
        return float("inf")


def check_submission(generated: Any, constraints: dict[str, Any]) -> SubmissionCheck:
    """Validate a submitted layout and rebuild it from trusted parts (see module docstring)."""
    violations: list[str] = []
    warnings: list[str] = []

    # Canonical fixed elements, always taken from the instance.
    canon_fixed: list[dict[str, Any]] = []
    canon_by_cls: dict[str, list[dict[str, Any]]] = {}
    required_movable: Counter[str] = Counter()
    for idx, elem in enumerate(constraints.get("elements", [])):
        cls = str(elem.get("class", ""))
        if cls in FIXED_ELEMENT_CLASSES:
            raw_id = _coerce_id(elem.get("id"))
            fixed = {
                "id": raw_id if raw_id is not None else idx,
                "class": cls,
                "polygon": copy.deepcopy(elem.get("polygon", [])),
            }
            canon_fixed.append(fixed)
            canon_by_cls.setdefault(cls, []).append(fixed)
        else:
            required_movable[cls] += 1

    def _result(movable: list[dict[str, Any]]) -> SubmissionCheck:
        layout = {"id": constraints.get("id"), "elements": copy.deepcopy(canon_fixed) + movable}
        return SubmissionCheck(layout=layout, violations=violations, warnings=warnings)

    if not isinstance(generated, dict):
        violations.append("malformed_submission:layout must be a JSON object")
        return _result([])
    sub_elems = generated.get("elements")
    if not isinstance(sub_elems, list):
        violations.append("malformed_submission:'elements' must be a list")
        return _result([])

    sub_fixed_by_cls: dict[str, list[list[list[float]]]] = {}
    movable: list[dict[str, Any]] = []
    movable_counts: Counter[str] = Counter()
    raw_ids: list[int | None] = []

    for i, elem in enumerate(sub_elems):
        if not isinstance(elem, dict):
            violations.append(f"malformed_element:{i}:element must be a JSON object")
            continue
        cls = elem.get("class")
        if not isinstance(cls, str) or not cls:
            violations.append(f"malformed_element:{i}:'class' must be a non-empty string")
            continue
        if cls in FIXED_ELEMENT_CLASSES:
            pts, why = _coerce_polygon(elem.get("polygon"))
            if pts is None:
                # Unusable fixed geometry is ignored: the canonical element is restored anyway.
                warnings.append(f"fixed_element_ignored:{cls}:{why}")
                continue
            sub_fixed_by_cls.setdefault(cls, []).append(pts)
            continue
        pts, why = _coerce_polygon(elem.get("polygon"))
        if pts is None:
            violations.append(f"malformed_element:{i}:{why}")
            continue
        # Keep only trusted keys: CANDO reads `rotation_deg`/`bbox` from an element when present.
        movable.append({"class": cls, "polygon": pts})
        raw_ids.append(_coerce_id(elem.get("id")))
        movable_counts[cls] += 1

    for cls in sorted(set(canon_by_cls) | set(sub_fixed_by_cls)):
        canon_list = canon_by_cls.get(cls, [])
        sub_list = sub_fixed_by_cls.get(cls, [])
        if len(sub_list) > len(canon_list):
            violations.append(f"fixed_element_tampered:{cls}:extra (submitted {len(sub_list)}, instance has {len(canon_list)})")
            continue
        if len(sub_list) < len(canon_list):
            warnings.append(f"fixed_element_restored:{cls}:missing from submission")
        unused = list(range(len(canon_list)))
        for pts in sub_list:
            best_j, best_d = None, float("inf")
            for j in unused:
                d = _sym_diff_area(pts, canon_list[j]["polygon"])
                if d < best_d:
                    best_j, best_d = j, d
            if best_j is None:
                break
            unused.remove(best_j)
            canon_area = ShapelyPolygon(canon_list[best_j]["polygon"]).area
            limit = max(FIXED_TAMPER_ABS_M2, FIXED_TAMPER_REL * canon_area)
            if best_d > limit:
                violations.append(f"fixed_element_tampered:{cls}:differs from instance by {best_d:.2f} m^2")
            elif best_d > 1e-6:
                warnings.append(f"fixed_element_restored:{cls}:small difference {best_d:.4f} m^2 ignored")

    if movable_counts != required_movable:
        violations.append(
            "class_count_mismatch:expected="
            f"{dict(sorted(required_movable.items()))},got={dict(sorted(movable_counts.items()))}"
        )

    # Ids: keep the agent's id when it is a free integer, otherwise assign a fresh one.
    used_ids = {int(e["id"]) for e in canon_fixed}
    next_id = (max(used_ids) + 1) if used_ids else 0
    for elem, rid in zip(movable, raw_ids):
        if rid is not None and rid not in used_ids:
            elem["id"] = rid
        else:
            while next_id in used_ids:
                next_id += 1
            elem["id"] = next_id
        used_ids.add(int(elem["id"]))
    movable = [{"id": e["id"], "class": e["class"], "polygon": e["polygon"]} for e in movable]
    return _result(movable)


def sanitize_and_validate_submission(
    generated: Any,
    constraints: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Backward-compatible wrapper around `check_submission` returning `(layout, violations)`."""
    chk = check_submission(generated, constraints)
    return chk.layout, chk.violations


def _empty_diagnostics(integrity_violations: list[str], warnings: list[str]) -> dict[str, Any]:
    return {
        "integrity_violations": integrity_violations,
        "integrity_warnings": warnings,
        "missing_count": 0,
        "missing_classes": [],
        "overlap_count": 0,
        "overlaps_top": [],
        "out_of_boundary_count": 0,
        "out_of_boundaries_top": [],
        "dimension_violation_count": 0,
        "dimension_violations_top": [],
    }


def _zero_fast(t0: float, violations: list[str], warnings: list[str], feedback: str) -> dict[str, Any]:
    return {
        "mode": "fast_geom",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "hc_geo": 0.0,
        "hard_zero": True,
        "co": 0.0,
        "pr": 0.0,
        "or": 0.0,
        "scm": 0.0,
        "cs_geom_upper_bound": 0.0,
        "compliant_geom": False,
        "feedback": feedback,
        "diagnostics": _empty_diagnostics(violations, warnings),
    }


def _zero_full(
    t0: float,
    with_gt: bool,
    violations: list[str],
    warnings: list[str],
    feedback: str,
) -> dict[str, Any]:
    return {
        "mode": "full",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "cs": 0.0,
        "re": 0.0 if with_gt else None,
        "agg": 0.0,
        "hcm": {"score": 0.0, "hc_geo": 0.0, "hc_flow": 0.0},
        "co": 0.0,
        "pr": 0.0,
        "or": 0.0,
        "re_detail": {"pl": 0.0, "mn": 0.0, "pc": 0.0} if with_gt else None,
        "strict_pass": False,
        "diagnostics": _empty_diagnostics(violations, warnings),
        "feedback": feedback,
    }


def _hc_diagnostics(hc_raw: dict[str, Any], violations: list[str], warnings: list[str]) -> dict[str, Any]:
    count_val = hc_raw.get("count_validation", {})
    overlaps = hc_raw.get("overlaps", [])
    oob = hc_raw.get("out_of_boundaries", [])
    dims = hc_raw.get("dimension_violations", [])
    return {
        "integrity_violations": violations,
        "integrity_warnings": warnings,
        "missing_count": int(count_val.get("missing_count", 0)),
        "missing_classes": [e.get("class") for e in count_val.get("missing_elements", [])[:12]],
        "overlap_count": len(overlaps),
        "overlaps_top": overlaps[:8],
        "out_of_boundary_count": len(oob),
        "out_of_boundaries_top": oob[:8],
        "dimension_violation_count": len(dims),
        "dimension_violations_top": dims[:8],
    }


def compute_fast_cs(
    generated: Any,
    constraints: dict[str, Any],
) -> dict[str, Any]:
    """Run partial geometric + soft-constraint checks (~10-900 ms, skipping Voronoi flow).

    `cs_geom_upper_bound` uses the exact CANDO formula with `hc_flow = 1.0`, which is an
    upper bound on the full `score_layout` `cs` value. Never raises.
    """
    t0 = time.perf_counter()
    chk = check_submission(generated, constraints)
    if chk.violations:
        return _zero_fast(t0, chk.violations, chk.warnings, "Submission failed integrity checks; see diagnostics.integrity_violations.")
    layout = chk.layout
    try:
        hc_res = _FAST_HC.evaluate(layout, constraints)
        asm_res = _FAST_ASM.evaluate(layout)
        groups = asm_res.raw_data.get("groups", {})
        or_res = _FAST_OR.evaluate(layout, groups)
        pr_res = _FAST_PR.evaluate(layout, groups)
    except Exception as exc:  # CANDO must never crash a rollout
        return _zero_fast(t0, [f"scoring_error:{type(exc).__name__}: {exc}"], chk.warnings, "Scoring failed; layout scored 0.")

    hc_raw = hc_res.raw_data or {}
    count_val = hc_raw.get("count_validation", {})
    dims = hc_raw.get("dimension_violations", [])

    hard_zero = not count_val.get("matches_constraints", True) or bool(dims)
    hc_geo = 0.0 if hard_zero else float(hc_res.score)
    co = float(asm_res.score)
    pr = float(pr_res.score)
    or_s = float(or_res.score)
    scm = round(_WEIGHTS.alpha_p * pr + _WEIGHTS.alpha_c * co + _WEIGHTS.alpha_o * or_s, 3)

    if hard_zero:
        cs_upper = 0.0
    elif math.isclose(hc_geo, 1.0):
        cs_upper = scm
    else:
        hcm_max = round(_WEIGHTS.alpha_g * hc_geo + _WEIGHTS.alpha_f * 1.0, 3)
        cs_upper = round(_WEIGHTS.alpha * hcm_max * scm, 3)

    return {
        "mode": "fast_geom",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "hc_geo": round(hc_geo, 4),
        "hard_zero": hard_zero,
        "co": round(co, 4),
        "pr": round(pr, 4),
        "or": round(or_s, 4),
        "scm": round(scm, 4),
        "cs_geom_upper_bound": round(cs_upper, 4),
        "compliant_geom": bool(hc_geo == 1.0 and not hard_zero),
        "feedback": hc_res.feedback,
        "diagnostics": _hc_diagnostics(hc_raw, [], chk.warnings),
    }


def score_layout(
    generated: Any,
    constraints: dict[str, Any],
    ground_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the official CANDO LayoutScorer (full Voronoi flow + CS + optional RE). Never raises.

    The submission is canonicalised by `check_submission` first. When `ground_truth` is None,
    computes the full reference-free `cs` (including Voronoi `hc_flow`).
    """
    t0 = time.perf_counter()
    with_gt = ground_truth is not None
    chk = check_submission(generated, constraints)
    if chk.violations:
        return _zero_full(t0, with_gt, chk.violations, chk.warnings, "Submission failed integrity checks; see diagnostics.integrity_violations.")
    layout = chk.layout

    try:
        scorer = _get_scorer()
        if with_gt:
            gt_chk = check_submission(ground_truth, constraints)
            res = scorer.score(layout, gt_chk.layout, constraints)
            cs, re, agg = res.cs, res.re, res.score
        else:
            cs = scorer._compute_cs(layout, constraints)
            re = None
            agg = cs.score
        # Actionable overlap/OOB diagnostics without re-running Assembly/Orientation/Proximity.
        hc_res = _FAST_HC.evaluate(layout, constraints)
    except Exception as exc:  # CANDO must never crash a rollout
        return _zero_full(t0, with_gt, [f"scoring_error:{type(exc).__name__}: {exc}"], chk.warnings, "Scoring failed; layout scored 0.")

    hc_raw = hc_res.raw_data or {}
    hcm = cs.hcm
    return {
        "mode": "full",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "cs": round(float(cs.score), 4),
        "re": round(float(re.score), 4) if re is not None else None,
        "agg": round(float(agg), 4),
        "hcm": {
            "score": round(float(hcm.score), 4),
            "hc_geo": round(float(hcm.hc_geo), 4),
            "hc_flow": round(float(hcm.hc_flow), 4),
        },
        "co": round(float(cs.co), 4),
        "pr": round(float(cs.pr), 4),
        "or": round(float(cs.or_), 4),
        "re_detail": (
            {
                "pl": round(float(re.pl), 4),
                "mn": round(float(re.mn), 4),
                "pc": round(float(re.pc), 4),
            }
            if re is not None
            else None
        ),
        "strict_pass": bool(hcm.score == 1.0 and cs.score >= 0.70),
        "diagnostics": _hc_diagnostics(hc_raw, [], chk.warnings),
        "feedback": hc_res.feedback,
    }


def render_layout_png(
    layout: dict[str, Any],
    out_path: str | Path,
    title: str | None = None,
    highlight_ids: set[int] | None = None,
) -> Path:
    """Render a layout dictionary to a crisp 2D CAD PNG preview (headless Agg)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    norm = normalize_generated_layout(layout, layout)
    bad_ids = highlight_ids or set()

    fig, ax = plt.subplots(figsize=(10, 7))
    xs_all: list[float] = []
    ys_all: list[float] = []

    for elem in norm.get("elements", []):
        pts = elem.get("polygon") or []
        if len(pts) < 3:
            continue
        cls = elem.get("class", "")
        eid = int(elem.get("id", -1))
        for x, y in pts:
            xs_all.append(float(x))
            ys_all.append(float(y))

        color = CLASS_COLOR_MAP.get(cls, "#64748b")
        if cls in ("Layout Polygon", "OBSTACLE LAYOUT"):
            patch = MplPolygon(pts, closed=True, fill=False, edgecolor="#111827", linewidth=2.2, zorder=2)
            ax.add_patch(patch)
        else:
            is_bad = eid in bad_ids
            edge = "#dc2626" if is_bad else "#1f2937"
            lw = 2.0 if is_bad else 0.9
            alpha = 0.72 if is_bad else 0.55
            patch = MplPolygon(pts, closed=True, facecolor=color, edgecolor=edge, linewidth=lw, alpha=alpha, zorder=3)
            ax.add_patch(patch)
            try:
                c = ShapelyPolygon(pts).centroid
                short = "".join(w[0] for w in cls.split())[:4] or cls[:4]
                ax.text(c.x, c.y, f"{eid}:{short}", fontsize=6.5, ha="center", va="center", color="#111827", zorder=4)
            except Exception:
                pass

    if xs_all and ys_all:
        pad_x = max(2.0, (max(xs_all) - min(xs_all)) * 0.06)
        pad_y = max(2.0, (max(ys_all) - min(ys_all)) * 0.06)
        ax.set_xlim(min(xs_all) - pad_x, max(xs_all) + pad_x)
        ax.set_ylim(min(ys_all) - pad_y, max(ys_all) + pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    if title:
        ax.set_title(title, fontsize=11, pad=10)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target
