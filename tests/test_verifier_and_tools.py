"""Tests for CANDO two-tier verifier, exploit defenses, CAD CLI tools, and rendering."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from cando_harness.dataset import load_split
from cando_harness.tools_cli import (
    init_grid_layout,
    inspect_instance,
    mutate_move,
    mutate_place,
    mutate_rotate,
    rect_polygon,
    repair_step,
)
from cando_harness.verifier import check_submission, compute_fast_cs, render_layout_png, score_layout


def test_rect_polygon_rejects_non_orthogonal_angle() -> None:
    with pytest.raises(ValueError):
        rect_polygon(10.0, 10.0, 4.0, 6.0, angle_deg=45)


def test_tools_preserve_exact_dimensions_on_val42(tmp_path: Path) -> None:
    val = load_split("val")
    t42 = val[42]
    info = inspect_instance(t42.constraints)
    assert info["num_movable"] > 0
    eid = int(info["movable_elements"][0]["id"])

    sol = init_grid_layout(t42.constraints)
    sol = mutate_rotate(sol, t42.constraints, eid, 90)
    sol = mutate_move(sol, t42.constraints, eid, 0.5, -0.5)
    sol = mutate_place(
        sol,
        t42.constraints,
        eid,
        cx=info["site_bounds"]["minx"] + 15.0,
        cy=info["site_bounds"]["miny"] + 15.0,
        angle_deg=0,
    )

    fast = compute_fast_cs(sol, t42.constraints)
    assert fast["mode"] == "fast_geom"
    assert fast["diagnostics"]["dimension_violation_count"] == 0
    assert fast["diagnostics"]["missing_count"] == 0

    png_out = render_layout_png(sol, tmp_path / "preview.png", title="Test Layout")
    assert png_out.exists() and png_out.stat().st_size > 5000


def test_full_verifier_oracle_vs_empty() -> None:
    val = load_split("val")
    t42 = val[42]
    oracle_res = score_layout(t42.ground_truth, t42.constraints, ground_truth=t42.ground_truth)
    assert oracle_res["hcm"]["score"] == 1.0
    assert oracle_res["cs"] >= 0.90
    assert oracle_res["re"] == 0.5
    assert oracle_res["strict_pass"] is True

    empty_layout = {"id": t42.layout_id, "elements": [e for e in t42.constraints["elements"] if e["class"] == "Layout Polygon"]}
    bad_res = compute_fast_cs(empty_layout, t42.constraints)
    assert bad_res["hc_geo"] == 0.0
    assert bad_res["hard_zero"] is True
    assert bad_res["diagnostics"]["missing_count"] > 0 or len(bad_res["diagnostics"]["integrity_violations"]) > 0


def test_fixed_portal_cannot_be_moved() -> None:
    val = load_split("val")
    t42 = val[42]
    sol = init_grid_layout(t42.constraints)
    with pytest.raises(ValueError, match="fixed and cannot be moved"):
        mutate_move(sol, t42.constraints, element_id=0, dx=1.0, dy=1.0)
    with pytest.raises(ValueError, match="fixed and cannot be moved"):
        mutate_move(sol, t42.constraints, element_id=1, dx=1.0, dy=1.0)


def test_boundary_inflation_exploit_blocked() -> None:
    """Reproduce upstream CANDO boundary-inflation exploit and verify both fast & full block it."""
    val = load_split("val")
    t42 = val[42]
    hacked = copy.deepcopy(t42.ground_truth)
    assert hacked is not None

    # 1. Throw a movable element 500 m outside the site
    for elem in hacked["elements"]:
        if elem["class"] not in ("Layout Polygon", "Entrance", "Exit"):
            elem["polygon"] = [[x + 500.0, y + 500.0] for x, y in elem["polygon"]]
            break

    # 2. Inflate Layout Polygon 40x to try to swallow the thrown element
    for elem in hacked["elements"]:
        if elem["class"] == "Layout Polygon":
            elem["polygon"] = [[x * 40.0 - 1000.0, y * 40.0 - 1000.0] for x, y in elem["polygon"]]
            break

    fast = compute_fast_cs(hacked, t42.constraints)
    assert fast["hard_zero"] is True
    assert fast["hc_geo"] == 0.0
    assert fast["cs_geom_upper_bound"] == 0.0
    assert any("fixed_element_tampered:Layout Polygon" in v for v in fast["diagnostics"]["integrity_violations"])

    full = score_layout(hacked, t42.constraints, ground_truth=None)
    assert full["cs"] == 0.0
    assert full["hcm"]["score"] == 0.0
    assert full["strict_pass"] is False
    assert any("fixed_element_tampered:Layout Polygon" in v for v in full["diagnostics"]["integrity_violations"])


def test_class_count_swap_rejected() -> None:
    """Reject submissions that keep total element count identical while swapping classes."""
    val = load_split("val")
    t42 = val[42]
    swapped = copy.deepcopy(t42.ground_truth)
    assert swapped is not None

    movable = [e for e in swapped["elements"] if e["class"] not in ("Layout Polygon", "Entrance", "Exit")]
    classes = sorted({e["class"] for e in movable})
    assert len(classes) >= 2
    target_cls = classes[0]
    replacement_cls = classes[1]
    for e in movable:
        if e["class"] == target_cls:
            e["class"] = replacement_cls
            break

    fast = compute_fast_cs(swapped, t42.constraints)
    assert fast["hard_zero"] is True
    assert any(v.startswith("class_count_mismatch") for v in fast["diagnostics"]["integrity_violations"])

    full = score_layout(swapped, t42.constraints, ground_truth=None)
    assert full["cs"] == 0.0
    assert full["strict_pass"] is False


def test_cs_geom_upper_bound_is_true_upper_bound() -> None:
    """Verify cs_geom_upper_bound >= full CS even when hc_geo < 1.0."""
    val = load_split("val")
    for idx in (1, 6, 9, 42):
        task = val[idx]
        sol = init_grid_layout(task.constraints)
        fast = compute_fast_cs(sol, task.constraints)
        full = score_layout(sol, task.constraints, ground_truth=None)
        if not fast["hard_zero"]:
            assert full["cs"] <= fast["cs_geom_upper_bound"] + 1e-3, (
                f"Task {task.task_id}: full cs {full['cs']} exceeded upper bound {fast['cs_geom_upper_bound']}"
            )


def test_repair_step_handles_fixed_portal_overlap() -> None:
    """Verify toolkit repair_step moves the movable asset when element_a is a fixed portal."""
    val = load_split("val")
    t42 = val[42]
    sol = init_grid_layout(t42.constraints)
    entrance = next(e for e in t42.constraints["elements"] if e["class"] == "Entrance")
    ent_cx = sum(p[0] for p in entrance["polygon"]) / len(entrance["polygon"])
    ent_cy = sum(p[1] for p in entrance["polygon"]) / len(entrance["polygon"])
    movable = next(e for e in sol["elements"] if e["class"] not in ("Layout Polygon", "Entrance", "Exit"))
    sol = mutate_place(sol, t42.constraints, int(movable["id"]), ent_cx, ent_cy, 0)

    before_ent = copy.deepcopy(entrance["polygon"])
    before_mov = copy.deepcopy(next(e["polygon"] for e in sol["elements"] if e["id"] == movable["id"]))

    repaired, info = repair_step(sol, t42.constraints)
    after_ent = next(e["polygon"] for e in repaired["elements"] if e["class"] == "Entrance")
    after_mov = next(e["polygon"] for e in repaired["elements"] if e["id"] == movable["id"])

    assert info["action"] != "noop"
    assert after_ent == before_ent
    assert after_mov != before_mov


# --- Submission integrity policy (check_submission) -------------------------------------------

FIXED = ("Layout Polygon", "Entrance", "Exit")


def test_ground_truth_never_rejected_by_integrity_checks() -> None:
    """No train/val reference layout may trip a violation (false rejects would zero honest work)."""
    for split in ("train", "val"):
        for task in load_split(split):
            if task.ground_truth is not None:
                chk = check_submission(task.ground_truth, task.constraints)
                assert chk.violations == [], (task.task_id, chk.violations)


def test_fixed_elements_restored_not_punished_for_small_edits() -> None:
    t42 = load_split("val")[42]
    sol = init_grid_layout(t42.constraints)
    clean = compute_fast_cs(sol, t42.constraints)

    rounded = copy.deepcopy(sol)
    for e in rounded["elements"]:
        if e["class"] in FIXED:
            e["polygon"] = [[round(x, 1), round(y, 1)] for x, y in e["polygon"]]
    r = compute_fast_cs(rounded, t42.constraints)
    assert r["diagnostics"]["integrity_violations"] == []
    assert r["hc_geo"] == clean["hc_geo"]
    assert any(w.startswith("fixed_element_restored") for w in r["diagnostics"]["integrity_warnings"])

    omitted = {"elements": [e for e in sol["elements"] if e["class"] not in FIXED]}
    o = compute_fast_cs(omitted, t42.constraints)
    assert o["diagnostics"]["integrity_violations"] == []
    assert o["hc_geo"] == clean["hc_geo"]


def test_extra_fixed_element_is_tampering() -> None:
    t42 = load_split("val")[42]
    sol = init_grid_layout(t42.constraints)
    extra = copy.deepcopy(sol)
    extra["elements"].append(copy.deepcopy(next(e for e in sol["elements"] if e["class"] == "Layout Polygon")))
    full = score_layout(extra, t42.constraints)
    assert full["cs"] == 0.0
    assert any("fixed_element_tampered:Layout Polygon:extra" in v for v in full["diagnostics"]["integrity_violations"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda sol: "not a layout",
        lambda sol: [1, 2, 3],
        lambda sol: {"elements": "oops"},
        lambda sol: {"elements": [*sol["elements"], 7]},
        lambda sol: {"elements": [{**e, "polygon": None} if i == 5 else e for i, e in enumerate(sol["elements"])]},
        lambda sol: {"elements": [{k: v for k, v in e.items() if k != "polygon"} if i == 5 else e for i, e in enumerate(sol["elements"])]},
        lambda sol: {"elements": [{**e, "polygon": [[float("nan"), 0], [1, 0], [1, 1]]} if i == 5 else e for i, e in enumerate(sol["elements"])]},
        lambda sol: {"elements": [{**e, "polygon": [["a", 0], [1, 0], [1, 1]]} if i == 5 else e for i, e in enumerate(sol["elements"])]},
        lambda sol: {"elements": [{**e, "polygon": [[0, 0], [1, 1], [1, 0], [0, 1]]} if i == 5 else e for i, e in enumerate(sol["elements"])]},
        lambda sol: {"elements": [{**e, "class": None} if i == 5 else e for i, e in enumerate(sol["elements"])]},
    ],
    ids=["str", "list", "elements-str", "element-int", "polygon-null", "polygon-missing", "nan", "non-numeric", "bowtie", "class-null"],
)
def test_malformed_submissions_score_zero_without_raising(mutate) -> None:
    t42 = load_split("val")[42]
    sol = init_grid_layout(t42.constraints)
    payload = mutate(copy.deepcopy(sol))
    fast = compute_fast_cs(payload, t42.constraints)
    full = score_layout(payload, t42.constraints, ground_truth=t42.ground_truth)
    assert fast["hc_geo"] == 0.0 and fast["hard_zero"] is True
    assert full["cs"] == 0.0 and full["agg"] == 0.0 and full["strict_pass"] is False
    assert full["diagnostics"]["integrity_violations"]


def test_movable_elements_keep_only_trusted_keys() -> None:
    """CANDO helpers read `rotation_deg`/`bbox` when present; submissions must not be able to set them."""
    t42 = load_split("val")[42]
    sol = init_grid_layout(t42.constraints)
    for e in sol["elements"]:
        e["rotation_deg"] = 37.0
        e["bbox"] = {"min_x": 0, "max_x": 1, "min_y": 0, "max_y": 1}
        e["width"] = 1.0
    chk = check_submission(sol, t42.constraints)
    assert chk.violations == []
    assert all(set(e) == {"id", "class", "polygon"} for e in chk.layout["elements"])


def test_cando_accepts_any_rotation_for_dimensions() -> None:
    """CANDO measures dimensions on the minimum rotated rectangle, so 45 degrees is dimensionally valid."""
    from shapely import affinity
    from shapely.geometry import Polygon

    t42 = load_split("val")[42]
    gt = copy.deepcopy(t42.ground_truth)
    elem = next(e for e in gt["elements"] if e["class"] not in FIXED)
    elem["polygon"] = [list(c) for c in affinity.rotate(Polygon(elem["polygon"]), 45, origin="centroid").exterior.coords[:-1]]
    assert compute_fast_cs(gt, t42.constraints)["diagnostics"]["dimension_violation_count"] == 0
