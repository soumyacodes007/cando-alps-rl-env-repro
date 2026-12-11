"""PEFT Super-Adapter concatenation merger (`cat`) with LoRA alpha/r scaling."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _delta_vector(
    lora_weights: dict[str, tuple[np.ndarray, np.ndarray]],
    lora_alpha: float | None = None,
) -> np.ndarray:
    """Flatten `delta_W = (B @ A) * (alpha / r)` across all modules into one 1D vector."""
    parts: list[np.ndarray] = []
    for mod in sorted(lora_weights.keys()):
        a_mat, b_mat = lora_weights[mod]
        r = max(1, int(a_mat.shape[0]))
        scaling = (float(lora_alpha) / r) if lora_alpha is not None else 1.0
        delta = (b_mat.astype(np.float64) @ a_mat.astype(np.float64)) * scaling
        parts.append(delta.ravel())
    if not parts:
        return np.zeros((1,), dtype=np.float64)
    return np.concatenate(parts)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def compute_orthogonality_matrix(
    adapters: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    alphas: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute pairwise delta-W cosine similarity across trained LoRA adapters."""
    names = sorted(adapters.keys())
    alpha_map = alphas or {}
    vecs = {name: _delta_vector(adapters[name], lora_alpha=alpha_map.get(name)) for name in names}
    dim = max(1, len(vecs[names[0]])) if names else 1
    expected_random = round(1.0 / math.sqrt(dim), 6)

    matrix: dict[str, dict[str, float]] = {n: {} for n in names}
    off_diag: list[float] = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            sim = round(cosine_similarity(vecs[a], vecs[b]), 6)
            matrix[a][b] = sim
            if i < j:
                off_diag.append(abs(sim))
    max_abs = round(max(off_diag), 6) if off_diag else 0.0
    mean_abs = round(sum(off_diag) / len(off_diag), 6) if off_diag else 0.0
    return {
        "adapters": names,
        "vector_dim": dim,
        "expected_random_cosine": expected_random,
        "matrix": matrix,
        "max_abs_off_diagonal": max_abs,
        "mean_abs_off_diagonal": mean_abs,
    }


def merge_lora_cat(
    adapters: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    weight: float | None = None,
    weights: dict[str, float] | None = None,
    alphas: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Concatenate multi-harness LoRAs (`combination_type='cat'` semantics with `alpha/r` scaling).

    For each adapter `i` with rank `r_i`, optional `alpha_i` (defaults to `r_i`, so
    `scaling_i = alpha_i / r_i`), and merge weight `w_i` (defaults to `1 / k` for
    `k` adapters when neither `weight` nor `weights` is specified):
      A_cat = concat([w_i * scaling_i * A_i, ...], axis=0)   shape: (sum r_i, in)
      B_cat = concat([B_i, ...], axis=1)                     shape: (out, sum r_i)
    When merged with `lora_alpha_merged = r_merged` (effective scaling `1.0`),
      B_cat @ A_cat == sum_i w_i * scaling_i * (B_i @ A_i)
    matching PEFT's `add_weighted_adapter(..., combination_type="cat")` mathematically.
    """
    if not adapters:
        raise ValueError("No adapters supplied to merge_lora_cat")
    names = sorted(adapters.keys())
    module_names = sorted(adapters[names[0]].keys())
    alpha_map = alphas or {}

    if weights is not None:
        w_map = {n: float(weights[n]) for n in names}
    else:
        default_w = (1.0 / len(names)) if weight is None else float(weight)
        w_map = {n: default_w for n in names}

    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ranks_per_adapter: dict[str, int] = {}
    scalings_per_adapter: dict[str, float] = {}

    for mod in module_names:
        a_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        for name in names:
            a_i, b_i = adapters[name][mod]
            r_i = max(1, int(a_i.shape[0]))
            ranks_per_adapter[name] = r_i
            alpha_i = float(alpha_map[name]) if name in alpha_map else float(r_i)
            scaling_i = alpha_i / r_i
            scalings_per_adapter[name] = scaling_i
            a_list.append(a_i.astype(np.float32) * (w_map[name] * scaling_i))
            b_list.append(b_i.astype(np.float32))
        merged[mod] = (np.concatenate(a_list, axis=0), np.concatenate(b_list, axis=1))

    # Verify exact linear reconstruction invariant: B_cat @ A_cat == sum_i w_i * scaling_i * (B_i @ A_i)
    max_err = 0.0
    for mod in module_names:
        a_cat, b_cat = merged[mod]
        lhs = b_cat @ a_cat
        rhs = sum(
            (w_map[n] * scalings_per_adapter[n])
            * (adapters[n][mod][1].astype(np.float32) @ adapters[n][mod][0].astype(np.float32))
            for n in names
        )
        err = float(np.max(np.abs(lhs - rhs)))
        if err > max_err:
            max_err = err

    total_rank = sum(ranks_per_adapter.values())
    ortho = compute_orthogonality_matrix(adapters, alphas=alpha_map)
    return {
        "merged_weights": merged,
        "source_adapters": names,
        "ranks_per_adapter": ranks_per_adapter,
        "scalings_per_adapter": scalings_per_adapter,
        "weights": w_map,
        "merged_rank": total_rank,
        "merged_alpha": total_rank,
        "combination_type": "cat",
        "max_reconstruction_error": max_err,
        "orthogonality": ortho,
    }


def merge_peft_directories_if_available(
    adapter_dirs: dict[str, Path],
    base_model_id: str,
    out_dir: Path,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    """Merge saved HuggingFace PEFT adapter folders on GPU/CPU when `peft`+`torch` are installed."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    names = sorted(adapter_dirs.keys())
    w_list = weights or [1.0 / len(names)] * len(names)
    base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(adapter_dirs[names[0]]), adapter_name=names[0])
    for name in names[1:]:
        model.load_adapter(str(adapter_dirs[name]), adapter_name=name)
    model.add_weighted_adapter(
        adapters=names,
        weights=w_list,
        adapter_name="super_adapter",
        combination_type="cat",
    )
    model.set_adapter("super_adapter")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save only the merged adapter (PEFT writes a non-default adapter to out_dir/super_adapter/).
    model.save_pretrained(str(out_dir), selected_adapters=["super_adapter"])
    return {
        "saved_dir": str(out_dir / "super_adapter"),
        "adapters": names,
        "weights": w_list,
        "combination_type": "cat",
    }


def merge_lora_linear(
    checkpoints: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    weights: dict[str, float] | None = None,
    *,
    normalize_weights: bool = True,
) -> dict[str, Any]:
    """Same-harness linear checkpoint souping (`LoRA Avg`, e.g. `0.50*S300 + 0.35*S200 + 0.15*S100`).

    Validates all checkpoints share identical module shapes (same harness & rank),
    and averages `(A, B)` parameters in-place with explicit scalar weights.
    """
    if not checkpoints:
        raise ValueError("No checkpoints supplied to merge_lora_linear")
    names = list(checkpoints.keys())
    module_names = sorted(checkpoints[names[0]].keys())

    if weights is None:
        raw_w = {n: 1.0 / len(names) for n in names}
    else:
        raw_w = {n: float(weights[n]) for n in names}
    total_w = sum(raw_w.values())
    if normalize_weights and abs(total_w) > 1e-12:
        w_map = {n: v / total_w for n, v in raw_w.items()}
    else:
        w_map = raw_w

    souped: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mod in module_names:
        ref_a, ref_b = checkpoints[names[0]][mod]
        acc_a = np.zeros_like(ref_a, dtype=np.float32)
        acc_b = np.zeros_like(ref_b, dtype=np.float32)
        for name in names:
            a_i, b_i = checkpoints[name][mod]
            if a_i.shape != ref_a.shape or b_i.shape != ref_b.shape:
                raise ValueError(
                    f"Shape mismatch for {name}.{mod}: {(a_i.shape, b_i.shape)} != {(ref_a.shape, ref_b.shape)}"
                )
            w = float(w_map[name])
            acc_a += w * a_i.astype(np.float32)
            acc_b += w * b_i.astype(np.float32)
        souped[mod] = (acc_a, acc_b)

    return {
        "merged_weights": souped,
        "source_checkpoints": names,
        "weights": w_map,
        "combination_type": "linear",
    }


def merge_peft_linear_if_available(
    checkpoint_dirs: dict[str, Path],
    base_model_id: str,
    out_dir: Path,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    """Soup multiple HF PEFT checkpoints from one harness via `combination_type='linear'`."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    names = list(checkpoint_dirs.keys())
    w_list = weights or [1.0 / len(names)] * len(names)
    base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(checkpoint_dirs[names[0]]), adapter_name=names[0])
    for name in names[1:]:
        model.load_adapter(str(checkpoint_dirs[name]), adapter_name=name)
    model.add_weighted_adapter(
        adapters=names,
        weights=w_list,
        adapter_name="lora_avg_soup",
        combination_type="linear",
    )
    model.set_adapter("lora_avg_soup")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    return {"saved_dir": str(out_dir), "checkpoints": names, "weights": w_list, "combination_type": "linear"}


def save_super_adapter_artifact(merge_result: dict[str, Any], out_dir: Path) -> Path:
    """Save NumPy Super-Adapter `.npz` weights and JSON metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_dict: dict[str, np.ndarray] = {}
    for mod, (a_mat, b_mat) in merge_result["merged_weights"].items():
        safe = mod.replace(".", "__")
        npz_dict[f"{safe}__lora_A"] = a_mat
        npz_dict[f"{safe}__lora_B"] = b_mat
    np.savez_compressed(out_dir / "super_adapter_weights.npz", **npz_dict)
    meta = {
        "source_adapters": merge_result["source_adapters"],
        "ranks_per_adapter": merge_result["ranks_per_adapter"],
        "scalings_per_adapter": merge_result["scalings_per_adapter"],
        "weights": merge_result["weights"],
        "merged_rank": merge_result["merged_rank"],
        "merged_alpha": merge_result["merged_alpha"],
        "combination_type": merge_result["combination_type"],
        "max_reconstruction_error": round(float(merge_result["max_reconstruction_error"]), 8),
        "orthogonality": merge_result["orthogonality"],
    }
    (out_dir / "super_adapter_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir
