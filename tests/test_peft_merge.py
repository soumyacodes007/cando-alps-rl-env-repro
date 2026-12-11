"""Optional: real PEFT `cat` merge matches the NumPy merge (needs `pip install torch transformers peft`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from peft import LoraConfig, get_peft_model  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from cando_harness.super_adapter import merge_lora_cat, merge_peft_directories_if_available  # noqa: E402


def _modules(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    w = {k: v.float().numpy().astype(np.float64) for k, v in load_file(str(path)).items()}
    return {k[: -len(".lora_A.weight")]: (w[k], w[k[: -len("lora_A.weight")] + "lora_B.weight"]) for k in w if k.endswith("lora_A.weight")}


def test_peft_cat_merge_matches_numpy(tmp_path: Path) -> None:
    import json

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4)
    LlamaForCausalLM(cfg).save_pretrained(tmp_path / "base")
    alphas = {"hermes": 16.0, "opencode": 24.0, "pi": 8.0}
    dirs: dict[str, Path] = {}
    for i, (name, alpha) in enumerate(alphas.items()):
        torch.manual_seed(i + 1)
        model = get_peft_model(
            LlamaForCausalLM.from_pretrained(tmp_path / "base"),
            LoraConfig(r=8, lora_alpha=alpha, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
        )
        model.save_pretrained(tmp_path / name)
        dirs[name] = tmp_path / name

    res = merge_peft_directories_if_available(dirs, str(tmp_path / "base"), tmp_path / "merged")
    merged = Path(res["saved_dir"])
    mcfg = json.loads((merged / "adapter_config.json").read_text())
    peft_mods = _modules(merged / "adapter_model.safetensors")
    np_merge = merge_lora_cat({n: _modules(d / "adapter_model.safetensors") for n, d in dirs.items()}, weight=1 / 3, alphas=alphas)

    assert mcfg["r"] == np_merge["merged_rank"] == 24
    scaling = mcfg["lora_alpha"] / mcfg["r"]
    for mod, (a_np, b_np) in np_merge["merged_weights"].items():
        a_pf, b_pf = peft_mods[mod]
        d_np = b_np.astype(np.float64) @ a_np.astype(np.float64)
        d_pf = (b_pf @ a_pf) * scaling
        assert np.abs(d_np - d_pf).max() <= 2e-2 * np.abs(d_np).max()
