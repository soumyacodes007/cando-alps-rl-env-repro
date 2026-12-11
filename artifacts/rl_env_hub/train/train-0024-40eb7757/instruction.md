# Spatial Layout Design Task — ALPS-Bench (train-0024-40eb7757)

Design a valid operational facility layout for site `40eb7757-2611-47ee-bf48-08aa7fa75a8c` described in `/app/instance.json`
(read-only) and write your final placed layout JSON to `/workspace/solution.json`.

## Site & Asset Summary
- **Site area:** `2313.07` m^2 (`20` total elements, `17` movable assets to place)
- **Complexity tier:** `medium`
- **Fixed elements:** `Layout Polygon`, `Entrance`, `Exit` are always taken from the instance; you may omit
  them from your solution. Submitting a materially different or extra fixed element scores `0.0`.
- **Solution format:** `{"elements": [{"id": <int>, "class": <str>, "polygon": [[x, y], ...]}, ...]}`.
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
