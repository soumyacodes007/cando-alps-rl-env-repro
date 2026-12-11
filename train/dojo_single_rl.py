"""One-click Modal Dojo single-agent RL recipe for CANDO (ALPS-Bench)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from cando_harness import REPO_ROOT
from cando_harness.openenv_server import compute_episode_reward
from cando_harness.verifier import score_layout


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> Any:
    """Parse a model completion that may wrap its JSON in prose or a ```json fence."""
    candidates = [text]
    candidates += [m.group(1) for m in _FENCE_RE.finditer(text or "")]
    start, end = (text or "").find("{"), (text or "").rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    last_err: Exception | None = None
    for cand in candidates:
        try:
            return json.loads(cand)
        except (TypeError, ValueError) as exc:
            last_err = exc
    raise ValueError(f"no JSON object found in completion ({last_err})")


def alps_bench_reward_fn(generated_json_str: str, instance_json_str: str, turns_used: int = 1) -> dict[str, Any]:
    """Deterministic reward function callable from Modal Dojo's `custom_rm_function`. Never raises.

    A Dojo completion is a single model call, so `turns_used` defaults to 1.
    """
    zero = {"reward": 0.0, "cs": 0.0, "hcm": {"score": 0.0, "hc_geo": 0.0, "hc_flow": 0.0}, "integrity_violations": []}
    try:
        cons = json.loads(instance_json_str)
        if not isinstance(cons, dict):
            raise ValueError("instance must be a JSON object")
    except Exception as exc:
        return {**zero, "error": f"bad instance: {exc}"}
    try:
        sol = extract_json_object(generated_json_str)
    except Exception as exc:
        return {**zero, "error": f"unparseable completion: {exc}"}
    try:
        res = score_layout(sol, cons, ground_truth=None)
    except Exception as exc:  # score_layout is designed not to raise; belt and braces for RL stability
        return {**zero, "error": f"scoring failed: {type(exc).__name__}: {exc}"}
    reward = compute_episode_reward(res, turns_used=turns_used, max_turns=20)
    return {
        "reward": reward,
        "cs": res["cs"],
        "hcm": res["hcm"],
        "integrity_violations": res["diagnostics"].get("integrity_violations", []),
    }


def build_dojo_config_dict(
    model_name: str = "Qwen3_5_4B",
    hf_dataset_repo: str = "alps-bench-harbor",
) -> dict[str, Any]:
    """Return declarative Modal Dojo configuration (avoids executing paid runs offline)."""
    return {
        "model": model_name,
        "dataset": {
            "hf_repo": hf_dataset_repo,
            "hf_split": "train",
            "input_column": "instruction",
            "output_column": "constraints_json",
        },
        "recipe": {
            "reward_fn": "alps_bench_reward_fn",
            "learning_rate": 2e-5,
            "lora_rank": 16,
            "thinking_enabled": False,
            "dashboard": "https://dojo.modal.dev",
        },
    }


def launch_modal_dojo(model_name: str, hf_dataset_repo: str) -> str:
    """Launch live training using `modal_dojo` when installed and authenticated."""
    import modal_dojo

    model_cls = getattr(modal_dojo, model_name)
    recipe_cls = getattr(modal_dojo, f"{model_name}_Recipe")
    model = model_cls()

    async def custom_rm(args: Any, sample: Any, **kwargs: Any) -> float:
        del args, kwargs
        text = model.parse_response(sample.response or "").content
        out = alps_bench_reward_fn(text, str(sample.label))
        return float(out["reward"])

    cfg = modal_dojo.TrainConfig(
        model=model,
        dataset=modal_dojo.HuggingFaceDataset(
            hf_repo=hf_dataset_repo,
            hf_split="train",
            input_column="instruction",
            output_column="constraints_json",
            input_format="text",
        ),
        recipe=recipe_cls(custom_rm_function=custom_rm),
    )
    run = cfg.launch()
    return str(run.training_run_id)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Modal Dojo single-agent RL launcher for ALPS-Bench")
    p.add_argument("--model", default="Qwen3_5_4B", choices=["Qwen3_5_4B", "Qwen3_5_9B"])
    p.add_argument("--dataset", default="your-hf-user/alps-bench-train")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "dojo_config.json")
    args = p.parse_args(argv)

    cfg = build_dojo_config_dict(args.model, args.dataset)
    if args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(json.dumps(cfg, indent=2))
        return 0

    run_id = launch_modal_dojo(args.model, args.dataset)
    print(json.dumps({"training_run_id": run_id}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
