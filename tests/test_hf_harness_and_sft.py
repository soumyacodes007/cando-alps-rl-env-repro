"""Tests for shared HF multi-harness helpers and Stage 1 train-only SFT trace generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cando_harness import REPO_ROOT
from cando_harness.dataset import filter_decontaminated, load_split
from cando_harness.hf_harness import (
    HARNESSES,
    build_initial_user_message,
    compact_positions,
    compact_site_polygon,
    generate_train_sft_episodes,
    messages_with_dict_args,
    new_env_for_tasks,
)

if str(REPO_ROOT / "infra") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "infra"))

import hf_sft_warmup_cando  # noqa: E402
import hf_multilora_grpo_cando  # noqa: E402
import hf_eval_matrix_cando  # noqa: E402


def test_compact_prompt_helpers_leak_free() -> None:
    val = load_split("val")[:1]
    env = new_env_for_tasks(val, split_name="val", max_turns=28)
    obs = env.reset(split="val", index=0, seed=7)["observation"]
    poly = compact_site_polygon(val[0].constraints)
    assert len(poly) >= 3
    assert all(len(p) == 2 for p in poly)

    pos = compact_positions(env._solution)
    assert len(pos) == val[0].num_movable
    assert all({"id", "class", "cx", "cy", "w", "h"} <= set(p.keys()) for p in pos)

    msg = build_initial_user_message(env, obs, max_tool_calls=28)
    parsed = json.loads(msg)
    assert "ground_truth" not in parsed
    assert len(parsed["site_polygon"]) >= 3
    assert len(parsed["current_positions"]) == val[0].num_movable
    assert parsed["max_tool_calls"] == 28


def test_generate_train_sft_episodes_strict_verified_and_decontaminated() -> None:
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    clean_train, _ = filter_decontaminated(train, val + test)
    held_ids = {t.task_id for t in val + test}

    episodes, stats = generate_train_sft_episodes(
        clean_train[:20],
        max_episodes=4,
        harnesses=HARNESSES,
        min_cs=0.70,
        max_tool_calls=28,
        max_elements=24,
        workers=1,
        seed=42,
    )
    assert len(episodes) == 4
    assert stats["kept"] == 4
    assert stats["by_type"]["type_a"] >= 1
    assert stats["by_type"]["type_b"] >= 1
    for ep in episodes:
        assert ep["task_id"] not in held_ids
        assert ep["cs"] >= 0.70
        assert ep["hcm_score"] == 1.0
        assert ep["reward"] >= 0.70
        assert ep["messages"][0]["role"] == "system"
        assert ep["messages"][1]["role"] == "user"
        assert ep["messages"][-1]["role"] == "tool"
        for msg in ep["messages"]:
            for tc in msg.get("tool_calls") or []:
                assert isinstance(tc["function"]["arguments"], dict)


def test_sft_warmup_plan_and_dry_run() -> None:
    plan = hf_sft_warmup_cando.build_sft_plan()
    assert plan["base_model"] == "Qwen/Qwen3.5-9B"
    assert plan["max_episodes"] == 360
    assert plan["min_cs"] == 0.70
    assert callable(hf_sft_warmup_cando.run_dry_run)


def test_grpo_plan_and_dry_run() -> None:
    plan = hf_multilora_grpo_cando.build_grpo_plan()
    assert plan["base_model"] == "Qwen/Qwen3.5-9B"
    assert plan["max_steps"] == 75
    assert plan["max_wall_s"] == 19200
    assert plan["harnesses"] == ["hermes", "pi", "opencode"]
    assert hf_multilora_grpo_cando.main(["--dry-run"]) == 0


def test_messages_with_dict_args_normalization() -> None:
    raw = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "place", "arguments": '{"id": 3, "x": 10.5, "extra": null}'}},
                {"id": "2", "type": "function", "function": {"name": "verify_fast", "arguments": "{bad json"}},
            ],
        },
    ]
    norm = messages_with_dict_args(raw)
    assert norm[1]["content"] == ""
    assert norm[1]["tool_calls"][0]["function"]["arguments"] == {"id": 3, "x": 10.5}
    assert norm[1]["tool_calls"][1]["function"]["arguments"] == {}


def test_eval_matrix_plan_and_dry_run() -> None:
    plan = hf_eval_matrix_cando.build_eval_plan()
    assert plan["base_model"] == "Qwen/Qwen3.5-9B"
    assert plan["eval_n_tasks"] == 20
    assert plan["eval_k_repeats"] == 2
    assert plan["harnesses"] == ["hermes", "pi", "opencode"]
    assert [m["name"] for m in plan["models"]] == [
        "qwen-base",
        "qwen-sft",
        "grpo-hermes",
        "grpo-pi",
        "grpo-opencode",
        "grpo-super",
    ]
    assert hf_eval_matrix_cando.main(["--dry-run"]) == 0
