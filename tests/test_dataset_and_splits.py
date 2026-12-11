"""Tests for ALPS-Bench dataset loading, shared-site audit, and rotation-invariant decontamination."""

from __future__ import annotations

import copy

from shapely.geometry import Polygon

from cando_harness.dataset import (
    AlpsTask,
    filter_decontaminated,
    find_shared_sites,
    load_split,
    select_stratified,
    site_edge_lengths,
    sites_match,
    verify_zero_overlap,
)


def test_split_counts() -> None:
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    assert len(train) == 800
    assert len(val) == 100
    assert len(test) == 100
    assert all(t.ground_truth is not None for t in train[:10])
    assert all(t.ground_truth is not None for t in val[:10])
    assert all(t.ground_truth is None for t in test[:10])


def test_hygiene_audit_and_decontamination() -> None:
    hyg = verify_zero_overlap()
    assert hyg["id_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    shared = hyg["shared_site_overlaps"]
    assert shared["boundary_hash_train_val"] == 1
    assert shared["shared_site_pairs"] == {"train-0367-81c4a513": ["val-0035-d15bb106"]}
    # All 8 augmented copies of that site (1 unrotated + 7 rotated/flipped) are found.
    assert shared["train_augmented_shared_sites"] == 8
    assert all(v == ["val-0035-d15bb106"] for v in shared["train_augmented_shared_site_pairs"].values())

    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    clean, dropped = filter_decontaminated(train, val + test)
    assert dropped == ["train-0367-81c4a513"]
    assert len(clean) == 799
    assert not find_shared_sites(clean, val + test)


def test_rotated_noisy_augmented_copies_are_dropped() -> None:
    val = load_split("val")
    test = load_split("test")
    aug = load_split("train_augmented")
    clean, dropped = filter_decontaminated(aug, val + test)
    assert len(dropped) == 8
    assert len(clean) == len(aug) - 8
    assert not find_shared_sites(clean, val + test)


def test_site_match_survives_rotation_with_coordinate_rounding() -> None:
    """A rotated copy rounded to 2 dp (as in the data) must still match; a different site must not."""
    import math as _m

    val = load_split("val")
    base = val[0]
    rot = copy.deepcopy(base.constraints)
    theta = _m.radians(37.0)
    for elem in rot["elements"]:
        if elem.get("class") == "Layout Polygon":
            elem["polygon"] = [
                [round(x * _m.cos(theta) - y * _m.sin(theta) + 13.0, 2), round(-(x * _m.sin(theta) + y * _m.cos(theta)) - 7.0, 2)]
                for x, y in elem["polygon"]
            ]
    edges = site_edge_lengths(rot["elements"])
    area = Polygon(next(e for e in rot["elements"] if e["class"] == "Layout Polygon")["polygon"]).area
    fake = AlpsTask(
        task_id="aug-rotated-val0",
        layout_id="aug-id",
        split="train_augmented",
        constraints=rot,
        ground_truth=None,
        num_elements=base.num_elements,
        num_movable=base.num_movable,
        site_area_m2=round(area, 2),
        complexity=base.complexity,
        class_counts=base.class_counts,
        boundary_hash="different_hash",
        site_edges=edges,
    )
    assert sites_match(fake, base)
    clean, dropped = filter_decontaminated([fake], [base])
    assert clean == [] and dropped == ["aug-rotated-val0"]
    # A genuinely different site of the same shape (scaled by 2%) must not match.
    scaled = AlpsTask(**{**fake.__dict__, "task_id": "scaled", "site_edges": tuple(e * 1.02 for e in edges), "site_area_m2": round(area * 1.02**2, 2)})
    assert not sites_match(scaled, base)
    assert not any(sites_match(fake, t) for t in val[1:])


def test_stratified_selection() -> None:
    val = load_split("val")
    sub = select_stratified(val, 9, max_elements=30)
    assert len(sub) <= 9
    assert all(t.num_elements <= 30 for t in sub)
    buckets = {t.complexity for t in sub}
    assert "easy" in buckets and "medium" in buckets
