"""ALPS-Bench (CANDO) dataset loader, metadata indexer, and hygiene checks."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon

from . import REPO_ROOT

DEFAULT_DATA_ROOT = REPO_ROOT / "vendor" / "cando" / "data"

FIXED_INPUT_CLASSES = frozenset({"Layout Polygon", "Entrance", "Exit"})


@dataclass(frozen=True)
class AlpsTask:
    """Normalized ALPS-Bench task pairing constraints with optional ground truth."""

    task_id: str
    layout_id: str
    split: str
    constraints: dict[str, Any]
    ground_truth: dict[str, Any] | None
    num_elements: int
    num_movable: int
    site_area_m2: float
    complexity: str
    class_counts: dict[str, int]
    boundary_hash: str
    # Rotation/reflection/translation-invariant site geometry: sorted edge lengths of the
    # `Layout Polygon` (unrounded). Compared with tolerances by `sites_match`, never hashed,
    # because augmented copies carry ~0.01 m coordinate noise that flips any rounding bucket.
    site_edges: tuple[float, ...] = ()

    @property
    def site_nverts(self) -> int:
        return len(self.site_edges)


# Tolerances for treating two site boundaries as the same physical site.
SITE_EDGE_TOL_M = 0.3
SITE_AREA_TOL_ABS_M2 = 2.0
SITE_AREA_TOL_REL = 5e-4
_SITE_AREA_BUCKET_M2 = 10.0


def _polygon_hash(elements: list[dict[str, Any]]) -> str:
    """Stable SHA-256 hash of Layout Polygon coordinates (exact-copy detection only)."""
    for elem in elements:
        if elem.get("class") == "Layout Polygon" and elem.get("polygon"):
            rounded = [[round(float(x), 2), round(float(y), 2)] for x, y in elem["polygon"]]
            payload = json.dumps(rounded, separators=(",", ":"))
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return ""


def site_edge_lengths(elements: list[dict[str, Any]]) -> tuple[float, ...]:
    """Sorted edge lengths of the first `Layout Polygon` (invariant to rotation, reflection, translation)."""
    for elem in elements:
        pts = elem.get("polygon") or []
        if elem.get("class") == "Layout Polygon" and len(pts) >= 3:
            try:
                ring = list(Polygon(pts).exterior.coords)
            except Exception:
                return ()
            return tuple(
                sorted(
                    math.hypot(ring[i + 1][0] - ring[i][0], ring[i + 1][1] - ring[i][1])
                    for i in range(len(ring) - 1)
                )
            )
    return ()


def _site_area_tol(area: float) -> float:
    # Capped below the bucket width so neighbouring buckets always cover the tolerance window.
    return min(max(SITE_AREA_TOL_ABS_M2, SITE_AREA_TOL_REL * area), _SITE_AREA_BUCKET_M2 - 1e-6)


def sites_match(a: AlpsTask, b: AlpsTask) -> bool:
    """True when two tasks share the same physical site up to rotation, reflection, and ~cm noise."""
    if not a.site_edges or not b.site_edges or a.site_nverts != b.site_nverts:
        return False
    if abs(a.site_area_m2 - b.site_area_m2) > _site_area_tol(max(a.site_area_m2, b.site_area_m2)):
        return False
    return max(abs(x - y) for x, y in zip(a.site_edges, b.site_edges)) <= SITE_EDGE_TOL_M


def _area_bucket(task: AlpsTask) -> int:
    return int(task.site_area_m2 // _SITE_AREA_BUCKET_M2)


def find_shared_sites(
    candidates: list[AlpsTask],
    held_out: list[AlpsTask],
) -> dict[str, list[str]]:
    """Map each candidate `task_id` to the held-out `task_id`s whose site it shares (tolerant match)."""
    index: dict[tuple[int, int], list[AlpsTask]] = {}
    for h in held_out:
        if h.site_edges:
            index.setdefault((h.site_nverts, _area_bucket(h)), []).append(h)
    shared: dict[str, list[str]] = {}
    for c in candidates:
        if not c.site_edges:
            continue
        bucket = _area_bucket(c)
        hits = [
            h.task_id
            for b in (bucket - 1, bucket, bucket + 1)
            for h in index.get((c.site_nverts, b), [])
            if sites_match(c, h)
        ]
        if hits:
            shared[c.task_id] = hits
    return shared


def _site_area(elements: list[dict[str, Any]]) -> float:
    for elem in elements:
        if elem.get("class") == "Layout Polygon" and elem.get("polygon"):
            try:
                return float(Polygon(elem["polygon"]).area)
            except Exception:
                return 0.0
    return 0.0


def _complexity_bucket(num_elements: int) -> str:
    if num_elements <= 18:
        return "easy"
    if num_elements <= 32:
        return "medium"
    return "hard"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_split(
    split: str = "val",
    data_root: Path | None = None,
    limit: int | None = None,
) -> list[AlpsTask]:
    """Load an ALPS-Bench split ('train', 'train_augmented', 'val', or 'test')."""
    root = Path(data_root) if data_root else DEFAULT_DATA_ROOT
    if split == "train":
        cons_path = root / "train" / "train_constraints.jsonl"
        gt_path = root / "train" / "train.jsonl"
    elif split == "train_augmented":
        cons_path = root / "train" / "train_augmented_constraints.jsonl"
        gt_path = root / "train" / "train_augmented.jsonl"
    elif split == "val":
        cons_path = root / "val" / "val_constraints.jsonl"
        gt_path = root / "val" / "val.jsonl"
    elif split == "test":
        cons_path = root / "test" / "test_constraints.jsonl"
        gt_path = None
    else:
        raise ValueError(f"Unknown ALPS-Bench split: {split!r}")

    cons_rows = load_jsonl(cons_path)
    gt_by_id: dict[str, dict[str, Any]] = {}
    if gt_path and gt_path.exists():
        for row in load_jsonl(gt_path):
            gt_by_id[str(row["id"])] = row

    tasks: list[AlpsTask] = []
    for idx, crow in enumerate(cons_rows):
        if limit is not None and len(tasks) >= limit:
            break
        lid = str(crow["id"])
        elems = crow.get("elements", [])
        movable = [e for e in elems if e.get("class") not in FIXED_INPUT_CLASSES]
        counts = dict(Counter(str(e.get("class", "unknown")) for e in movable))
        area = _site_area(elems)
        bhash = _polygon_hash(elems)
        edges = site_edge_lengths(elems)
        tasks.append(
            AlpsTask(
                task_id=f"{split}-{idx:04d}-{lid[:8]}",
                layout_id=lid,
                split=split,
                constraints=crow,
                ground_truth=gt_by_id.get(lid),
                num_elements=len(elems),
                num_movable=len(movable),
                site_area_m2=round(area, 2),
                complexity=_complexity_bucket(len(elems)),
                class_counts=counts,
                boundary_hash=bhash,
                site_edges=edges,
            )
        )
    return tasks


def verify_zero_overlap(
    data_root: Path | None = None,
    include_augmented: bool = True,
) -> dict[str, Any]:
    """Audit ALPS-Bench train/val/test splits for layout-ID and shared-site overlaps."""
    train = load_split("train", data_root=data_root)
    val = load_split("val", data_root=data_root)
    test = load_split("test", data_root=data_root)

    train_ids = {t.layout_id for t in train}
    val_ids = {t.layout_id for t in val}
    test_ids = {t.layout_id for t in test}

    train_hashes = {t.boundary_hash for t in train if t.boundary_hash}
    val_hashes = {t.boundary_hash for t in val if t.boundary_hash}
    test_hashes = {t.boundary_hash for t in test if t.boundary_hash}

    id_tv = sorted(train_ids & val_ids)
    id_tt = sorted(train_ids & test_ids)
    id_vt = sorted(val_ids & test_ids)
    hash_tv = sorted(train_hashes & val_hashes)
    hash_tt = sorted(train_hashes & test_hashes)

    # Tolerant geometric matching (rotation/reflection/translation + coordinate-noise invariant).
    site_tv = find_shared_sites(train, val)
    site_tt = find_shared_sites(train, test)
    site_vt = find_shared_sites(val, test)

    aug_shared: dict[str, list[str]] = {}
    aug_count = 0
    root = Path(data_root) if data_root else DEFAULT_DATA_ROOT
    if include_augmented and (root / "train" / "train_augmented_constraints.jsonl").exists():
        aug = load_split("train_augmented", data_root=data_root)
        aug_count = len(aug)
        aug_shared = find_shared_sites(aug, val + test)

    return {
        "counts": {
            "train": len(train),
            "train_augmented": aug_count,
            "val": len(val),
            "test": len(test),
        },
        "id_overlaps": {
            "train_val": len(id_tv),
            "train_test": len(id_tt),
            "val_test": len(id_vt),
        },
        "shared_site_overlaps": {
            "boundary_hash_train_val": len(hash_tv),
            "boundary_hash_train_test": len(hash_tt),
            "colliding_hashes": hash_tv + hash_tt,
            "tolerant_site_train_val": len(site_tv),
            "tolerant_site_train_test": len(site_tt),
            "tolerant_site_val_test": len(site_vt),
            "train_augmented_shared_sites": len(aug_shared),
            "shared_site_pairs": {**site_tv, **site_tt},
            "train_augmented_shared_site_pairs": aug_shared,
        },
        "clean": not (id_tv or id_tt or id_vt or hash_tv or hash_tt or site_tv or site_tt or site_vt),
    }


def filter_decontaminated(
    train_tasks: list[AlpsTask],
    held_out_tasks: list[AlpsTask],
) -> tuple[list[AlpsTask], list[str]]:
    """Drop any train task sharing a layout_id, exact boundary hash, or (tolerantly) the same site.

    The tolerant site match catches rotated/flipped `train_augmented` copies of a held-out
    site, which an exact or rounded hash misses because of ~0.01 m coordinate noise.
    """
    held_ids = {t.layout_id for t in held_out_tasks}
    held_hashes = {t.boundary_hash for t in held_out_tasks if t.boundary_hash}
    shared = find_shared_sites(train_tasks, held_out_tasks)
    clean: list[AlpsTask] = []
    dropped_ids: list[str] = []
    for t in train_tasks:
        if (
            t.layout_id in held_ids
            or (t.boundary_hash and t.boundary_hash in held_hashes)
            or t.task_id in shared
        ):
            dropped_ids.append(t.task_id)
        else:
            clean.append(t)
    return clean, dropped_ids


def select_stratified(
    tasks: list[AlpsTask],
    n: int,
    max_elements: int | None = None,
) -> list[AlpsTask]:
    """Deterministically select up to *n* tasks balanced across complexity buckets."""
    pool = [t for t in tasks if max_elements is None or t.num_elements <= max_elements]
    buckets: dict[str, list[AlpsTask]] = {"easy": [], "medium": [], "hard": []}
    for t in pool:
        buckets.setdefault(t.complexity, []).append(t)
    selected: list[AlpsTask] = []
    idx = 0
    while len(selected) < n:
        added = False
        for key in ("easy", "medium", "hard"):
            if idx < len(buckets[key]) and len(selected) < n:
                selected.append(buckets[key][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected
