"""Agent-facing CLI tools for inspecting, constructing, mutating, and verifying ALPS-Bench layouts.

Designed to be run both locally (`python -m cando_harness.tools_cli ...`) and copied
directly into Harbor Docker containers as `/app/alps_tools.py` so harnesses like
`hermes`, `pi`, and `opencode` can perform deterministic multi-turn spatial refinement.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from shapely.geometry import Point, Polygon

from .dataset import FIXED_INPUT_CLASSES
from .verifier import compute_fast_cs, render_layout_png, score_layout


def rect_polygon(cx: float, cy: float, width: float, height: float, angle_deg: int = 0) -> list[list[float]]:
    """Build an axis-aligned 4-corner rectangle matching CANDO's bbox dimension check.

    Allowed orthogonal angles: 0, 90, 180, 270 (swapping width/height on 90/270).
    """
    ang = int(angle_deg) % 360
    if ang not in (0, 90, 180, 270):
        raise ValueError(f"angle_deg must be in {{0, 90, 180, 270}}, got {angle_deg}")
    w, h = (height, width) if ang in (90, 270) else (width, height)
    hw, hh = w / 2.0, h / 2.0
    return [
        [round(cx - hw, 2), round(cy - hh, 2)],
        [round(cx + hw, 2), round(cy - hh, 2)],
        [round(cx + hw, 2), round(cy + hh, 2)],
        [round(cx - hw, 2), round(cy + hh, 2)],
    ]


def inspect_instance(constraints: dict[str, Any]) -> dict[str, Any]:
    """Summarize boundary polygon, fixed portals, and movable assets for an agent."""
    elems = constraints.get("elements", [])
    site_poly = None
    entrances = []
    exits = []
    movable = []

    for idx, elem in enumerate(elems):
        cls = elem.get("class")
        if cls == "Layout Polygon":
            site_poly = Polygon(elem["polygon"])
        elif cls == "Entrance":
            p = Polygon(elem["polygon"])
            entrances.append({"id": idx, "center": [round(p.centroid.x, 2), round(p.centroid.y, 2)]})
        elif cls == "Exit":
            p = Polygon(elem["polygon"])
            exits.append({"id": idx, "center": [round(p.centroid.x, 2), round(p.centroid.y, 2)]})
        else:
            movable.append(
                {
                    "id": idx,
                    "class": cls,
                    "width": elem.get("width"),
                    "height": elem.get("height"),
                }
            )

    minx, miny, maxx, maxy = site_poly.bounds if site_poly else (0.0, 0.0, 0.0, 0.0)
    return {
        "layout_id": constraints.get("id"),
        "site_area_m2": round(float(site_poly.area), 2) if site_poly else 0.0,
        "site_bounds": {
            "minx": round(minx, 2),
            "miny": round(miny, 2),
            "maxx": round(maxx, 2),
            "maxy": round(maxy, 2),
        },
        "entrances": entrances,
        "exits": exits,
        "total_elements": len(elems),
        "num_movable": len(movable),
        "movable_class_counts": dict(Counter(m["class"] for m in movable)),
        "movable_elements": movable,
    }


def init_grid_layout(constraints: dict[str, Any]) -> dict[str, Any]:
    """Generate a valid-dimension baseline layout placing movable assets inside the site.

    Prioritizes interior candidate points generated inside `Layout Polygon` with
    greedy clearance checks so harnesses have a concrete starting geometry to refine.
    """
    elems = constraints.get("elements", [])
    out_elems: list[dict[str, Any]] = []
    site_poly: Polygon | None = None
    occupied: list[Polygon] = []

    movable_specs: list[tuple[int, dict[str, Any]]] = []
    for idx, elem in enumerate(elems):
        cls = elem.get("class")
        if cls in FIXED_INPUT_CLASSES:
            out_elems.append({"id": idx, "class": cls, "polygon": copy.deepcopy(elem["polygon"])})
            poly = Polygon(elem["polygon"])
            if cls == "Layout Polygon":
                site_poly = poly
            else:
                occupied.append(poly)
        else:
            movable_specs.append((idx, elem))

    if site_poly is None:
        raise ValueError("Missing Layout Polygon in constraints")

    minx, miny, maxx, maxy = site_poly.bounds
    step = max(2.0, min(maxx - minx, maxy - miny) / 28.0)

    # Sort larger assets first so big footprints grab open site regions cleanly.
    movable_specs.sort(key=lambda pair: float(pair[1]["width"]) * float(pair[1]["height"]), reverse=True)
    placed_map: dict[int, dict[str, Any]] = {}

    y = miny + step
    candidates: list[tuple[float, float]] = []
    while y < maxy:
        x = minx + step
        while x < maxx:
            if site_poly.contains(Point(x, y)):
                candidates.append((x, y))
            x += step
        y += step

    if not candidates:
        c = site_poly.representative_point()
        candidates = [(c.x, c.y)]

    for idx, spec in movable_specs:
        w = float(spec["width"])
        h = float(spec["height"])
        chosen_poly: list[list[float]] | None = None
        best_fallback: tuple[float, list[list[float]]] | None = None

        for cx, cy in candidates:
            for ang in (0, 90):
                coords = rect_polygon(cx, cy, w, h, ang)
                cand = Polygon(coords)
                if not site_poly.contains(cand):
                    continue
                overlap_area = sum(cand.intersection(p).area for p in occupied)
                if overlap_area <= 0.05:
                    chosen_poly = coords
                    occupied.append(cand)
                    break
                if best_fallback is None or overlap_area < best_fallback[0]:
                    best_fallback = (overlap_area, coords)
            if chosen_poly is not None:
                break

        if chosen_poly is None:
            if best_fallback is not None:
                chosen_poly = best_fallback[1]
            else:
                rp = site_poly.representative_point()
                chosen_poly = rect_polygon(rp.x, rp.y, w, h, 0)
            occupied.append(Polygon(chosen_poly))

        placed_map[idx] = {"id": idx, "class": spec["class"], "polygon": chosen_poly}

    for idx, elem in enumerate(elems):
        if elem.get("class") not in FIXED_INPUT_CLASSES:
            out_elems.append(placed_map[idx])

    return {"id": constraints.get("id"), "elements": out_elems}


def _find_constraint(constraints: dict[str, Any], element_id: int) -> dict[str, Any]:
    elems = constraints.get("elements", [])
    if element_id < 0 or element_id >= len(elems):
        raise IndexError(f"element_id {element_id} out of range (0..{len(elems) - 1})")
    spec = elems[element_id]
    if spec.get("class") in FIXED_INPUT_CLASSES:
        raise ValueError(f"Element {element_id} ({spec.get('class')}) is fixed and cannot be moved")
    return spec


def _ensure_solution_base(solution_path: Path, constraints: dict[str, Any]) -> dict[str, Any]:
    if solution_path.exists():
        return json.loads(solution_path.read_text(encoding="utf-8"))
    sol = init_grid_layout(constraints)
    solution_path.write_text(json.dumps(sol), encoding="utf-8")
    return sol


def mutate_place(
    solution: dict[str, Any],
    constraints: dict[str, Any],
    element_id: int,
    cx: float,
    cy: float,
    angle_deg: int = 0,
) -> dict[str, Any]:
    spec = _find_constraint(constraints, element_id)
    out = copy.deepcopy(solution)
    coords = rect_polygon(cx, cy, float(spec["width"]), float(spec["height"]), angle_deg)
    for elem in out["elements"]:
        if int(elem["id"]) == element_id:
            elem["polygon"] = coords
            return out
    out["elements"].append({"id": element_id, "class": spec["class"], "polygon": coords})
    return out


def mutate_move(
    solution: dict[str, Any],
    constraints: dict[str, Any],
    element_id: int,
    dx: float,
    dy: float,
) -> dict[str, Any]:
    _find_constraint(constraints, element_id)
    out = copy.deepcopy(solution)
    for elem in out["elements"]:
        if int(elem["id"]) == element_id:
            elem["polygon"] = [[round(p[0] + dx, 2), round(p[1] + dy, 2)] for p in elem["polygon"]]
            return out
    raise KeyError(f"element_id {element_id} not present in solution")


def mutate_rotate(
    solution: dict[str, Any],
    constraints: dict[str, Any],
    element_id: int,
    angle_deg: int = 90,
) -> dict[str, Any]:
    spec = _find_constraint(constraints, element_id)
    out = copy.deepcopy(solution)
    for elem in out["elements"]:
        if int(elem["id"]) == element_id:
            p = Polygon(elem["polygon"])
            minx, miny, maxx, maxy = p.bounds
            cur_w, cur_h = maxx - minx, maxy - miny
            w, h = float(spec["width"]), float(spec["height"])
            currently_rotated = abs(cur_w - h) < abs(cur_w - w) and abs(w - h) > 0.05
            base_ang = 90 if currently_rotated else 0
            new_ang = (base_ang + int(angle_deg)) % 360
            cx, cy = p.centroid.x, p.centroid.y
            elem["polygon"] = rect_polygon(cx, cy, w, h, new_ang)
            return out
    raise KeyError(f"element_id {element_id} not present in solution")


def repair_step(
    solution: dict[str, Any],
    constraints: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one deterministic geometry repair step driven by `compute_fast_cs`.

    Explicitly handles CANDO's fixed-portal overlap convention where `detect_overlaps()`
    reports a smaller fixed `Entrance`/`Exit` polygon as `element_a_id`: when
    `element_a_id` is fixed, translates movable `element_b_id` by
    `(-x_correction, -y_correction)`.
    """
    fast = compute_fast_cs(solution, constraints)
    diag = fast["diagnostics"]
    fixed_ids = {
        int(e.get("id", idx))
        for idx, e in enumerate(constraints.get("elements", []))
        if e.get("class") in FIXED_INPUT_CLASSES
    }

    for b in diag.get("out_of_boundaries_top", []):
        eid = int(b["element_id"])
        if eid not in fixed_ids:
            updated = mutate_move(solution, constraints, eid, float(b["x_correction"]), float(b["y_correction"]))
            return updated, {"action": "move_oob", "element_id": eid}

    for ov in diag.get("overlaps_top", []):
        a_id, b_id = int(ov["element_a_id"]), int(ov["element_b_id"])
        if a_id not in fixed_ids:
            updated = mutate_move(solution, constraints, a_id, float(ov["x_correction"]), float(ov["y_correction"]))
            return updated, {"action": "move_overlap_a", "element_id": a_id}
        if b_id not in fixed_ids:
            updated = mutate_move(solution, constraints, b_id, -float(ov["x_correction"]), -float(ov["y_correction"]))
            return updated, {"action": "move_overlap_b_fixed_a", "element_id": b_id}

    return copy.deepcopy(solution), {"action": "noop", "element_id": None}


def run_scripted_repair(
    constraints: dict[str, Any],
    max_steps: int = 12,
) -> tuple[dict[str, Any], int]:
    """Run deterministic init-grid + multi-step `repair_step` loop (no ground truth)."""
    sol = init_grid_layout(constraints)
    calls = 1
    for _ in range(max_steps):
        fast = compute_fast_cs(sol, constraints)
        calls += 1
        if fast["compliant_geom"]:
            break
        sol, info = repair_step(sol, constraints)
        if info["action"] == "noop":
            break
        calls += 1
    return sol, calls


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ALPS-Bench spatial layout tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect site bounds, portals, and required elements")
    p_ins.add_argument("instance", type=Path)

    p_init = sub.add_parser("init-grid", help="Create baseline initial placement solution.json")
    p_init.add_argument("instance", type=Path)
    p_init.add_argument("solution", type=Path)

    p_place = sub.add_parser("place", help="Place element_id at (cx, cy) with angle in {0,90,180,270}")
    p_place.add_argument("instance", type=Path)
    p_place.add_argument("solution", type=Path)
    p_place.add_argument("--id", type=int, required=True)
    p_place.add_argument("--x", type=float, required=True)
    p_place.add_argument("--y", type=float, required=True)
    p_place.add_argument("--angle", type=int, default=0)

    p_move = sub.add_parser("move", help="Translate element_id by (dx, dy)")
    p_move.add_argument("instance", type=Path)
    p_move.add_argument("solution", type=Path)
    p_move.add_argument("--id", type=int, required=True)
    p_move.add_argument("--dx", type=float, required=True)
    p_move.add_argument("--dy", type=float, required=True)

    p_rot = sub.add_parser("rotate", help="Rotate element_id by 90/180/270 degrees")
    p_rot.add_argument("instance", type=Path)
    p_rot.add_argument("solution", type=Path)
    p_rot.add_argument("--id", type=int, required=True)
    p_rot.add_argument("--angle", type=int, default=90)

    p_ver = sub.add_parser("verify", help="Verify solution against constraints (--fast or --full)")
    p_ver.add_argument("instance", type=Path)
    p_ver.add_argument("solution", type=Path)
    p_ver.add_argument("--fast", action="store_true", help="Skip Voronoi flow for millisecond geom check")
    p_ver.add_argument("--gt", type=Path, default=None, help="Optional reference layout for RE comparison")

    p_ren = sub.add_parser("render", help="Render layout JSON to PNG")
    p_ren.add_argument("solution", type=Path)
    p_ren.add_argument("out_png", type=Path)
    p_ren.add_argument("--title", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "render":
        sol = json.loads(args.solution.read_text(encoding="utf-8"))
        out = render_layout_png(sol, args.out_png, title=args.title)
        print(json.dumps({"rendered": str(out)}))
        return 0

    cons = json.loads(args.instance.read_text(encoding="utf-8"))

    if args.cmd == "inspect":
        print(json.dumps(inspect_instance(cons), indent=2))
        return 0

    if args.cmd == "init-grid":
        sol = init_grid_layout(cons)
        args.solution.write_text(json.dumps(sol), encoding="utf-8")
        res = compute_fast_cs(sol, cons)
        print(json.dumps({"solution": str(args.solution), "fast_check": res}, indent=2))
        return 0

    if args.cmd in ("place", "move", "rotate"):
        sol = _ensure_solution_base(args.solution, cons)
        if args.cmd == "place":
            sol = mutate_place(sol, cons, args.id, args.x, args.y, args.angle)
        elif args.cmd == "move":
            sol = mutate_move(sol, cons, args.id, args.dx, args.dy)
        else:
            sol = mutate_rotate(sol, cons, args.id, args.angle)
        args.solution.write_text(json.dumps(sol), encoding="utf-8")
        res = compute_fast_cs(sol, cons)
        print(json.dumps({"updated_id": args.id, "fast_check": res}, indent=2))
        return 0

    if args.cmd == "verify":
        sol = json.loads(args.solution.read_text(encoding="utf-8"))
        if args.fast:
            print(json.dumps(compute_fast_cs(sol, cons), indent=2))
        else:
            gt = json.loads(args.gt.read_text(encoding="utf-8")) if args.gt else None
            print(json.dumps(score_layout(sol, cons, ground_truth=gt), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
