"""Tests for OpenEnv environment, unified CS reward, seed selection, capture Datums, and Dojo."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from cando_harness import REPO_ROOT
from cando_harness.capture import (
    CapturedTrajectory,
    CapturedTurn,
    compute_grpo_advantages,
    group_to_tinker_batch,
)
from cando_harness.openenv_server import ALPSBenchEnvironment, compute_episode_reward
from cando_harness.screening import build_qualified_manifest, screen_task_rollouts
from cando_harness.verifier import score_layout

TRAIN_DIR = REPO_ROOT / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from dojo_single_rl import alps_bench_reward_fn  # noqa: E402


def test_efficiency_bonus_strictly_gated_on_hcm_and_unified_cs() -> None:
    invalid = {"cs": 0.45, "agg": 0.70, "hcm": {"score": 0.8}}
    r_fast = compute_episode_reward(invalid, turns_used=1, max_turns=20)
    r_slow = compute_episode_reward(invalid, turns_used=19, max_turns=20)
    assert r_fast == r_slow == 0.45

    valid = {"cs": 0.90, "agg": 0.75, "hcm": {"score": 1.0}}
    rv_fast = compute_episode_reward(valid, turns_used=2, call_cap=30)
    rv_slow = compute_episode_reward(valid, turns_used=18, call_cap=30)
    rv_capped = compute_episode_reward(valid, turns_used=45, call_cap=30)
    assert rv_fast > rv_slow > rv_capped
    assert rv_capped == 0.90


def test_openenv_episode_lifecycle_and_seed_sampling() -> None:
    env = ALPSBenchEnvironment(max_turns=8)
    assert env.list_splits() == ["train", "val"]
    assert env.num_tasks("train") == 799
    assert env.num_tasks("val") == 100

    # Seeding selects reproducibly and varies across seeds when index=None
    a1 = env.reset(split="val", index=None, seed=11)
    a2 = env.reset(split="val", index=None, seed=11)
    b1 = env.reset(split="val", index=None, seed=99)
    assert a1["observation"]["task"]["id"] == a2["observation"]["task"]["id"]
    assert a1["observation"]["task"]["id"] != b1["observation"]["task"]["id"]

    # Unified CS reward matches ground_truth=None and ground_truth=gt
    env.reset(split="val", index=42)
    gt = env._task.ground_truth
    assert gt is not None
    cs_no_gt = score_layout(gt, env._task.constraints, ground_truth=None)["cs"]
    cs_with_gt = score_layout(gt, env._task.constraints, ground_truth=gt)["cs"]
    assert cs_no_gt == cs_with_gt

    s1 = env.step({"type": "verify_fast"})
    assert s1["done"] is False
    s2 = env.step({"type": "submit", "solution": gt})
    assert s2["done"] is True
    assert s2["reward"] > cs_no_gt >= 0.90

    # Dojo reward function rejects boundary inflation exploit cleanly
    hacked = copy.deepcopy(gt)
    for e in hacked["elements"]:
        if e["class"] == "Layout Polygon":
            e["polygon"] = [[x * 20.0, y * 20.0] for x, y in e["polygon"]]
            break
    dojo_res = alps_bench_reward_fn(json.dumps(hacked), json.dumps(env._task.constraints))
    assert dojo_res["reward"] == 0.0
    assert dojo_res["integrity_violations"]


def test_k4_screening_and_grpo_tinker_datums() -> None:
    q = screen_task_rollouts(
        "t_mid",
        "train",
        [
            {"reward": 0.2, "cs": 0.2, "strict_pass": False},
            {"reward": 0.8, "cs": 0.8, "strict_pass": True},
            {"reward": 0.3, "cs": 0.3, "strict_pass": False},
            {"reward": 0.75, "cs": 0.75, "strict_pass": True},
        ],
    )
    hard = screen_task_rollouts("t_hard", "train", [{"reward": 0.0, "cs": 0.0, "strict_pass": False}] * 4)
    assert q.status == "qualified"
    assert hard.status == "too_hard"
    manifest = build_qualified_manifest([q, hard])
    assert manifest["qualified_task_ids"] == ["t_mid"]

    advs, degen = compute_grpo_advantages([0.2, 0.8, 0.3, 0.75])
    assert degen is False and len(advs) == 4 and abs(sum(advs)) < 1e-4

    trajs = [
        CapturedTrajectory(
            task_id="t_mid",
            harness="hermes",
            turns=[CapturedTurn([1, 2, 3], [4, 5], [-0.1, -0.2])],
            reward=r,
            cs=r,
            agg=r,
            strict_pass=(r > 0.5),
            tool_calls=2,
        )
        for r in (0.2, 0.8, 0.3, 0.75)
    ]
    batch = group_to_tinker_batch(trajs)
    assert batch["is_degenerate"] is False
    assert len(batch["datums"]) == 4
    d0 = batch["datums"][0]["loss_fn_inputs"]
    assert d0["weights"] == [0.0, 0.0, 1.0, 1.0]

    # All-pass group gating (UltraCyber v3): even with distinct bonus rewards, all strict_pass=True -> flattened!
    all_pass_trajs = [
        CapturedTrajectory(
            task_id="t_easy",
            harness="hermes",
            turns=[CapturedTurn([1, 2], [4, 5], [-0.1, -0.2])],
            reward=1.0 + 0.05 * i,
            cs=1.0,
            agg=1.0,
            strict_pass=True,
            tool_calls=2 + i,
            truncated=(i == 0),
        )
        for i in range(4)
    ]
    all_pass_batch = group_to_tinker_batch(all_pass_trajs)
    assert all_pass_batch["is_degenerate"] is True
    assert all_pass_batch["all_pass_skipped"] is True
    assert all_pass_batch["truncated_count"] == 1
    assert all_pass_batch["datums"] == []


def test_openenv_bad_actions_become_observations() -> None:
    env = ALPSBenchEnvironment(max_turns=20)
    env.reset(split="val", index=42)
    before = copy.deepcopy(env._solution)
    for action in (
        {"type": "move", "id": 0, "dx": 1.0, "dy": 1.0},          # fixed element
        {"type": "move", "id": 9999, "dx": 1.0, "dy": 1.0},       # unknown id
        {"type": "place", "id": 5},                                # missing args
        {"type": "rotate", "id": 5, "angle": 45},                  # illegal angle
        {"type": "move", "id": "abc", "dx": 1, "dy": 1},           # non-numeric
        {"type": "nonsense"},
    ):
        out = env.step(action)
        assert out["done"] is False
        assert "error" in out["observation"]
    assert env._solution == before
    garbage = env.step({"type": "submit", "solution": {"elements": "oops"}})
    assert garbage["done"] is True and garbage["reward"] == 0.0


def test_openenv_http_server_rejects_bad_requests() -> None:
    import threading
    import urllib.error
    import urllib.request

    from cando_harness.openenv_server import make_http_server

    srv = make_http_server(port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"

    def post(path: str, body: bytes) -> tuple[int, dict]:
        req = urllib.request.Request(base + path, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        assert post("/step", b"{}")[0] == 400                      # step before reset
        assert post("/reset", b"{not json")[0] == 400
        assert post("/reset", b'{"split": "nope"}')[0] == 400
        code, obs = post("/reset", b'{"split": "val", "index": 11}')
        assert code == 200 and obs["done"] is False
        code, out = post("/step", b'{"type": "move", "id": 0, "dx": 1, "dy": 1}')
        assert code == 200 and "error" in out["observation"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_dojo_reward_handles_fenced_and_garbage_completions() -> None:
    from dojo_single_rl import extract_json_object

    t = ALPSBenchEnvironment()._splits["val"][42]
    gt_json = json.dumps(t.ground_truth)
    inst = json.dumps(t.constraints)
    fenced = f"Here is the layout:\n```json\n{gt_json}\n```\nDone."
    assert extract_json_object(fenced) == t.ground_truth
    good = alps_bench_reward_fn(fenced, inst)
    assert good["reward"] >= 0.9 and "error" not in good
    for junk in ("", "no json here", '{"elements": [{"class": "X"}]}', "[1, 2]"):
        res = alps_bench_reward_fn(junk, inst)
        assert res["reward"] == 0.0
    assert alps_bench_reward_fn(gt_json, "not json")["reward"] == 0.0


def test_loss_mask_zeroes_masked_completion_tokens_and_tinker_keys() -> None:
    from cando_harness.capture import TINKER_IS_LOSS_KEYS, tinker_loss_inputs

    trajs = [
        CapturedTrajectory(
            task_id="t",
            harness="pi",
            turns=[CapturedTurn([1, 2, 3], [4, 5, 6], [-0.1, -0.2, -0.3], completion_loss_mask=[1, 0, 1])],
            reward=r,
            cs=r,
            agg=r,
            strict_pass=False,
            tool_calls=1,
        )
        for r in (0.1, 0.9)
    ]
    batch = group_to_tinker_batch(trajs)
    d = batch["datums"][1]
    # targets: [2, 3 | 4, 5, 6] -> 2 prompt positions, then completion mask [1, 0, 1]
    assert d["loss_fn_inputs"]["weights"] == [0.0, 0.0, 1.0, 0.0, 1.0]
    adv = d["loss_fn_inputs"]["advantages"]
    assert adv[0] == adv[1] == adv[3] == 0.0 and adv[2] > 0 and adv[4] > 0
    assert d["trainable_tokens"] == 2
    sent = tinker_loss_inputs(d)
    assert tuple(sent) == TINKER_IS_LOSS_KEYS and "weights" not in sent
