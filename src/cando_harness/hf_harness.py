"""Shared multi-harness rollout execution and verified SFT trace generator for ALPS-Bench.

Unifies the 3 target agent harnesses (`hermes`, `pi`, `opencode`), exact 7-tool schema
(`ALPS_OPENAI_TOOLS`), leak-free compact spatial observations (`site_polygon`,
`current_positions`, compact diagnostics), paired episode evaluation, and decontaminated
train-only multi-turn SFT trajectory synthesis across Stage 1 (SFT), Stage 2 (GRPO), and Stage 3 (Eval).
"""

from __future__ import annotations

import copy
import json
import math
import random
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
from typing import Any

from shapely.geometry import Polygon

from .dataset import FIXED_INPUT_CLASSES, AlpsTask
from .openenv_server import ALPSBenchEnvironment
from .verifier import _FAST_HC

HARNESSES: tuple[str, ...] = ("hermes", "pi", "opencode")

HARNESS_SYSTEM_PROMPTS: dict[str, str] = {
    "hermes": (
        "You are an autonomous CAD spatial optimization agent inside the Hermes tool harness. "
        "Your goal is to place and refine all movable facility elements within the irregular site "
        "Layout Polygon so there are zero overlaps, zero out-of-boundary violations, valid clearances "
        "to Entrance/Exit portals, and feasible vehicle routing (high CS in [0, 1]). "
        "Use `place`, `move`, `rotate`, and `verify_fast` iteratively, then `verify_full` and `submit`."
    ),
    "pi": (
        "You are operating in the Pi iterative verification harness for ALPS-Bench site layout design. "
        "Inspect element dimensions, site_polygon vertices, and fast_check feedback carefully. "
        "Fix hard geometric violations (overlap, boundary containment) before optimizing soft proximity, "
        "compositionality, and orientation, calling `verify_fast` after batches of mutations, then `verify_full` and `submit`."
    ),
    "opencode": (
        "You are an OpenCode geometric repair agent working on a live Home/Service-Site CAD layout. "
        "Call deterministic layout tools cleanly with valid JSON arguments (`id`, `x`, `y`, `dx`, `dy`, `angle`). "
        "Position movable elements inside `site_polygon`, check geometry via `verify_fast`, run `verify_full` "
        "for Voronoi routing check, and call `submit` before the turn limit."
    ),
}

ALPS_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect",
            "description": "Inspect the fixed boundary polygon, Entrance/Exit portals, and movable element dimensions.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place",
            "description": "Place movable element `id` centered at (x, y) with orthogonal angle in {0, 90, 180, 270}.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "angle": {"type": "integer", "enum": [0, 90, 180, 270]},
                },
                "required": ["id", "x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move",
            "description": "Translate movable element `id` by (dx, dy) meters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                },
                "required": ["id", "dx", "dy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rotate",
            "description": "Rotate movable element `id` by `angle` degrees (90, 180, or 270).",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "angle": {"type": "integer", "enum": [90, 180, 270]},
                },
                "required": ["id", "angle"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_fast",
            "description": "Run fast geometric and soft-constraint check on the current layout.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_full",
            "description": "Run full CANDO evaluation including Voronoi vehicle routing feasibility (hc_flow).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Submit the current layout for final official scoring and end the episode.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

_FIXED_DIAG_CLASSES = frozenset(FIXED_INPUT_CLASSES | {"OBSTACLE LAYOUT"})


def compact_site_polygon(constraints: dict[str, Any], max_verts: int = 24) -> list[list[float]]:
    """Extract the boundary `Layout Polygon` rounded to 1 decimal place and capped at `max_verts`."""
    for elem in constraints.get("elements", []):
        if elem.get("class") == "Layout Polygon" and elem.get("polygon"):
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in elem["polygon"]]
            if len(pts) > 1 and pts[0] == pts[-1]:
                pts = pts[:-1]
            if len(pts) <= max_verts:
                return pts
            step = len(pts) / float(max_verts)
            return [pts[int(i * step)] for i in range(max_verts)]
    return []


def compact_positions(solution: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize current movable element centers and bbox dimensions (rounded to 1 decimal)."""
    out: list[dict[str, Any]] = []
    for elem in solution.get("elements", []):
        cls = elem.get("class")
        if cls in _FIXED_DIAG_CLASSES:
            continue
        pts = elem.get("polygon") or []
        if len(pts) < 3:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        out.append(
            {
                "id": int(elem.get("id", -1)),
                "class": cls,
                "cx": round((minx + maxx) * 0.5, 1),
                "cy": round((miny + maxy) * 0.5, 1),
                "w": round(maxx - minx, 1),
                "h": round(maxy - miny, 1),
            }
        )
    return out


def compact_fast_check(fast: dict[str, Any]) -> dict[str, Any]:
    """Return compact geometric + soft score diagnostics for prompt efficiency."""
    diag = fast.get("diagnostics", {})
    return {
        "hc_geo": round(float(fast.get("hc_geo", 0.0)), 4),
        "co": round(float(fast.get("co", 0.0)), 4),
        "pr": round(float(fast.get("pr", 0.0)), 4),
        "or": round(float(fast.get("or", 0.0)), 4),
        "scm": round(float(fast.get("scm", 0.0)), 4),
        "cs_geom_upper_bound": round(float(fast.get("cs_geom_upper_bound", 0.0)), 4),
        "compliant_geom": bool(fast.get("compliant_geom", False)),
        "diagnostics": {
            "overlap_count": int(diag.get("overlap_count", 0)),
            "out_of_boundary_count": int(diag.get("out_of_boundary_count", 0)),
            "overlaps_top": [
                {
                    "element_a_id": o.get("element_a_id"),
                    "element_b_id": o.get("element_b_id"),
                    "x_correction": round(float(o.get("x_correction", 0.0)), 2),
                    "y_correction": round(float(o.get("y_correction", 0.0)), 2),
                }
                for o in diag.get("overlaps_top", [])[:6]
            ],
            "out_of_boundaries_top": [
                {
                    "element_id": b.get("element_id"),
                    "x_correction": round(float(b.get("x_correction", 0.0)), 2),
                    "y_correction": round(float(b.get("y_correction", 0.0)), 2),
                }
                for b in diag.get("out_of_boundaries_top", [])[:6]
            ],
        },
    }


def _compact_tool_observation(obs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "turn" in obs:
        out["turn"] = obs["turn"]
    if "action" in obs:
        out["action"] = obs["action"]
    if "error" in obs:
        out["error"] = obs["error"]
    if "fast_check" in obs:
        out["fast_check"] = compact_fast_check(obs["fast_check"])
    if "full_check" in obs:
        full = obs["full_check"]
        out["full_check"] = {
            "cs": full.get("cs"),
            "hcm": full.get("hcm"),
            "co": full.get("co"),
            "pr": full.get("pr"),
            "or": full.get("or"),
            "strict_pass": full.get("strict_pass"),
            "diagnostics": {
                "overlap_count": full.get("diagnostics", {}).get("overlap_count", 0),
                "out_of_boundary_count": full.get("diagnostics", {}).get("out_of_boundary_count", 0),
                "overlaps_top": full.get("diagnostics", {}).get("overlaps_top", [])[:4],
                "out_of_boundaries_top": full.get("diagnostics", {}).get("out_of_boundaries_top", [])[:4],
            },
        }
    if "site" in obs:
        out["site"] = obs["site"]
    return out


def build_initial_user_message(
    env: ALPSBenchEnvironment,
    reset_obs: dict[str, Any],
    max_tool_calls: int,
) -> str:
    """Build the initial leak-free user prompt from `env.reset()` output and constraints."""
    assert env._task is not None and env._solution is not None
    payload = {
        "task": reset_obs["task"],
        "site": reset_obs["site"],
        "site_polygon": compact_site_polygon(env._task.constraints),
        "current_positions": compact_positions(env._solution),
        "initial_fast_check": compact_fast_check(reset_obs["initial_fast_check"]),
        "max_tool_calls": int(max_tool_calls),
        "instruction": (
            "Optimize all movable element placements inside `site_polygon` to achieve zero overlaps, "
            "zero out-of-boundary violations, valid clearances to Entrance/Exit portals, and feasible vehicle "
            "routing. Use batched `place` calls, run `verify_fast` and apply `move`/`rotate` fixes using "
            "`x_correction`/`y_correction` until `compliant_geom=true`, then run `verify_full` and `submit`."
        ),
    }
    return json.dumps(payload, separators=(",", ":"))


def new_env_for_tasks(
    tasks: list[AlpsTask],
    split_name: str = "val",
    max_turns: int = 28,
) -> ALPSBenchEnvironment:
    """Construct an `ALPSBenchEnvironment` backed by an explicit task slice without reloading JSONLs."""
    env = object.__new__(ALPSBenchEnvironment)
    env.max_turns = max_turns
    env._splits = {split_name: tasks}
    env._rng = random.Random(0)
    env._task = None
    env._solution = None
    env._turns = 0
    env._done = False
    env._last_eval = None
    env._reward = 0.0
    env._history = []
    return env


def run_openai_episode(
    *,
    client: Any,
    model_name: str,
    tasks: list[AlpsTask],
    split_name: str = "val",
    task_idx: int,
    harness: str,
    rep_idx: int,
    max_tool_calls: int = 28,
    max_llm_turns: int = 10,
    max_calls_per_turn: int = 6,
    temperature: float = 0.7,
    seed: int = 2026,
    return_messages: bool = False,
) -> dict[str, Any]:
    """Run one multi-turn OpenAI tool-calling episode inside `ALPSBenchEnvironment`."""
    if harness not in HARNESS_SYSTEM_PROMPTS:
        raise ValueError(f"Unknown harness {harness!r}; expected one of {HARNESSES}")
    t0 = time.perf_counter()
    env = new_env_for_tasks(tasks, split_name=split_name, max_turns=max_tool_calls)
    reset_res = env.reset(split=split_name, index=task_idx, seed=seed)
    obs = reset_res["observation"]
    task_id = obs["task"]["id"]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": HARNESS_SYSTEM_PROMPTS[harness]},
        {"role": "user", "content": build_initial_user_message(env, obs, max_tool_calls=max_tool_calls)},
    ]

    completion_tokens = 0
    tool_calls_total = 0
    tool_calls_valid = 0
    tool_calls_error = 0
    submitted = False
    done = False
    reward = 0.0
    last_step_obs: dict[str, Any] = {}

    for _ in range(max_llm_turns):
        if done:
            break
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=ALPS_OPENAI_TOOLS,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=1024,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as exc:
            last_step_obs = {"api_error": f"{type(exc).__name__}: {exc}"}
            break

        if resp.usage and getattr(resp.usage, "completion_tokens", None):
            completion_tokens += int(resp.usage.completion_tokens)

        msg = resp.choices[0].message
        tcs = getattr(msg, "tool_calls", None) or []
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if tcs:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tcs
            ]
        messages.append(assistant_entry)

        if not tcs:
            tool_calls_total += 1
            step_res = env.step({"type": "verify_fast"})
            done = bool(step_res["done"])
            reward = float(step_res["reward"])
            last_step_obs = step_res["observation"]
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "No tool call detected. Emit JSON tool calls (`place`, `move`, `rotate`, "
                        "`verify_fast`, `verify_full`, `submit`). Current check: "
                        + json.dumps(_compact_tool_observation(last_step_obs), separators=(",", ":"))
                    ),
                }
            )
            continue

        for tc in tcs[:max_calls_per_turn]:
            if done:
                break
            tool_calls_total += 1
            fn_name = str(tc.function.name or "")
            raw_args = tc.function.arguments or "{}"
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(parsed, dict):
                    raise ValueError("tool arguments must be JSON object")
                action = {"type": fn_name, **parsed}
                if fn_name == "submit":
                    submitted = True
                step_res = env.step(action)
                done = bool(step_res["done"])
                reward = float(step_res["reward"])
                last_step_obs = step_res["observation"]
                if "error" in last_step_obs:
                    tool_calls_error += 1
                else:
                    tool_calls_valid += 1
                tool_text = json.dumps(_compact_tool_observation(last_step_obs), separators=(",", ":"))
            except Exception as exc:
                tool_calls_error += 1
                tool_text = json.dumps({"error": f"Invalid tool call JSON/args: {exc}"})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_text[:2500],
                }
            )

    if not done:
        while not done and env._turns < max_tool_calls:
            step_res = env.step({"type": "submit"})
            done = bool(step_res["done"])
            reward = float(step_res["reward"])

    final_eval = env._last_eval or {}
    final_cs = float(final_eval.get("cs", final_eval.get("cs_geom_upper_bound", 0.0)))
    hcm = final_eval.get("hcm") or {}
    hcm_score = float(hcm.get("score", 0.0))
    hc_geo = float(hcm.get("hc_geo", final_eval.get("hc_geo", 0.0)))
    hc_flow = float(hcm.get("hc_flow", 0.0))
    violations = final_eval.get("diagnostics", {}).get("integrity_violations", [])
    strict_pass = bool(final_eval.get("strict_pass", hcm_score >= 0.999 and final_cs >= 0.70))

    record: dict[str, Any] = {
        "task_id": task_id,
        "task_idx": int(task_idx),
        "harness": harness,
        "rep_idx": int(rep_idx),
        "cs": round(final_cs, 4),
        "reward": round(float(env._reward or reward), 4),
        "hcm_score": round(hcm_score, 4),
        "hc_geo": round(hc_geo, 4),
        "hc_flow": round(hc_flow, 4),
        "strict_pass": strict_pass,
        "turns": int(env._turns),
        "submitted": bool(submitted),
        "completion_tokens": int(completion_tokens),
        "output_tokens": int(completion_tokens),
        "tool_calls": int(tool_calls_total),
        "tool_calls_total": int(tool_calls_total),
        "tool_calls_valid": int(tool_calls_valid),
        "tool_calls_error": int(tool_calls_error),
        "integrity_violations": len(violations),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if return_messages:
        record["messages"] = messages
    return record


def summarize_episodes(episodes: list[dict[str, Any]], strict_threshold: float = 0.70) -> dict[str, Any]:
    """Summarize multi-harness episode records (metrics, GRPO signal health, tool integrity)."""
    if not episodes:
        return {"count": 0, "mean_cs": 0.0, "nonzero_var_frac": 0.0}
    cs_vals = [float(e["cs"]) for e in episodes]
    rew_vals = [float(e["reward"]) for e in episodes]
    n = len(cs_vals)
    mean_cs = sum(cs_vals) / n
    ci95 = (1.96 * statistics.stdev(cs_vals) / math.sqrt(n)) if n >= 2 else 0.0

    by_task: dict[str, list[float]] = defaultdict(list)
    for e in episodes:
        by_task[str(e["task_id"])].append(float(e["reward"]))
    stds: list[float] = []
    headrooms: list[float] = []
    nonzero = 0
    n_groups = 0
    for vals in by_task.values():
        if len(vals) >= 2:
            n_groups += 1
            sd = statistics.stdev(vals)
            stds.append(sd)
            if sd > 1e-6:
                nonzero += 1
        headrooms.append(max(vals) - (sum(vals) / len(vals)))

    total_calls = sum(int(e["tool_calls_total"]) for e in episodes)
    valid_calls = sum(int(e["tool_calls_valid"]) for e in episodes)
    error_calls = sum(int(e["tool_calls_error"]) for e in episodes)
    hcm1_cnt = sum(1 for e in episodes if float(e.get("hcm_score", 0.0)) >= 0.999)
    strict_cnt = sum(
        1 for e in episodes if bool(e.get("strict_pass", float(e["cs"]) >= strict_threshold and float(e.get("hcm_score", 1.0)) >= 0.999))
    )

    return {
        "count": n,
        "tasks": len(by_task),
        "groups_k_ge_2": n_groups,
        "mean_cs": round(mean_cs, 4),
        "cs_ci95": round(ci95, 4),
        "mean_reward": round(sum(rew_vals) / n, 4),
        "mean_hcm": round(sum(float(e.get("hcm_score", 0.0)) for e in episodes) / n, 4),
        "hcm_compliant_rate": round(hcm1_cnt / n, 4),
        "strict_pass_rate": round(strict_cnt / n, 4),
        "nonzero_var_frac": round(nonzero / max(1, n_groups), 4) if n_groups else 0.0,
        "mean_within_group_std": round(sum(stds) / len(stds), 4) if stds else 0.0,
        "mean_headroom": round(sum(headrooms) / len(headrooms), 4) if headrooms else 0.0,
        "valid_tool_call_rate": round(valid_calls / max(1, total_calls), 4) if total_calls else 0.0,
        "tool_error_rate": round(error_calls / max(1, total_calls), 4) if total_calls else 0.0,
        "integrity_violation_episodes": sum(1 for e in episodes if int(e.get("integrity_violations", 0)) > 0),
        "submit_rate": round(sum(1 for e in episodes if e["submitted"]) / n, 4),
        "mean_turns": round(sum(int(e["turns"]) for e in episodes) / n, 2),
        "mean_completion_tokens": round(sum(int(e["completion_tokens"]) for e in episodes) / n, 1),
    }


def _extract_target_placements(task: AlpsTask) -> list[dict[str, Any]]:
    """Extract orthogonal `(id, class, x, y, angle)` targets from a decontaminated train ground truth."""
    if task.ground_truth is None:
        return []
    gt_elems = {int(e.get("id", j)): e for j, e in enumerate(task.ground_truth.get("elements", []))}
    targets: list[dict[str, Any]] = []
    for idx, c_elem in enumerate(task.constraints.get("elements", [])):
        cls = c_elem.get("class")
        if cls in FIXED_INPUT_CLASSES:
            continue
        ge = gt_elems.get(idx)
        if not ge or not ge.get("polygon"):
            continue
        poly = Polygon(ge["polygon"])
        minx, miny, maxx, maxy = poly.bounds
        bw, bh = maxx - minx, maxy - miny
        w, h = float(c_elem["width"]), float(c_elem["height"])
        ang = 90 if (abs(bw - h) + abs(bh - w) < abs(bw - w) + abs(bh - h)) else 0
        targets.append(
            {
                "id": int(idx),
                "class": str(cls),
                "x": round(float(poly.centroid.x), 2),
                "y": round(float(poly.centroid.y), 2),
                "angle": int(ang),
            }
        )
    return targets


def _next_repair_move(
    fast: dict[str, Any],
    fixed_ids: set[int],
    step_cap: float = 12.0,
) -> dict[str, Any] | None:
    """Compute a single diagnostic `move` call dict `(id, dx, dy)` from `fast_check` diagnostics."""
    diag = fast.get("diagnostics", {})
    for b in diag.get("out_of_boundaries_top", []):
        eid = int(b["element_id"])
        if eid not in fixed_ids:
            dx = max(-step_cap, min(step_cap, round(float(b["x_correction"]), 2)))
            dy = max(-step_cap, min(step_cap, round(float(b["y_correction"]), 2)))
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                return {"id": eid, "dx": dx, "dy": dy}
    for ov in diag.get("overlaps_top", []):
        a_id, b_id = int(ov["element_a_id"]), int(ov["element_b_id"])
        if a_id not in fixed_ids:
            dx = max(-step_cap, min(step_cap, round(float(ov["x_correction"]), 2)))
            dy = max(-step_cap, min(step_cap, round(float(ov["y_correction"]), 2)))
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                return {"id": a_id, "dx": dx, "dy": dy}
        if b_id not in fixed_ids:
            dx = max(-step_cap, min(step_cap, round(-float(ov["x_correction"]), 2)))
            dy = max(-step_cap, min(step_cap, round(-float(ov["y_correction"]), 2)))
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                return {"id": b_id, "dx": dx, "dy": dy}
    return None


def _run_tool_turn(
    env: ALPSBenchEnvironment,
    calls: list[tuple[str, dict[str, Any]]],
    assistant_note: str,
    call_counter: list[int],
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any], bool, bool]:
    """Execute a batch of tool calls against `env` and append valid OpenAI `assistant` + `tool` messages."""
    tc_entries: list[dict[str, Any]] = []
    tool_msgs: list[dict[str, Any]] = []
    last_obs: dict[str, Any] = {}
    any_err = False
    done = False

    for fn_name, args_dict in calls:
        call_counter[0] += 1
        tc_id = f"call_{call_counter[0]:04d}"
        tc_entries.append(
            {
                "id": tc_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": copy.deepcopy(args_dict)},
            }
        )
        step_res = env.step({"type": fn_name, **args_dict})
        done = bool(step_res["done"])
        obs = step_res["observation"]
        last_obs = obs
        if "error" in obs:
            any_err = True
        tool_msgs.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": json.dumps(_compact_tool_observation(obs), separators=(",", ":"))[:2500],
            }
        )
        if done:
            break

    # Truncate tc_entries if episode terminated early via submit/max_turns.
    messages.append(
        {
            "role": "assistant",
            "content": assistant_note,
            "tool_calls": tc_entries[: len(tool_msgs)],
        }
    )
    messages.extend(tool_msgs)
    return last_obs, any_err, done


def _rollout_train_sft_episode(
    task: AlpsTask,
    harness: str,
    episode_type: str,
    *,
    max_tool_calls: int,
    min_cs: float,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Synthesize and strictly verify one multi-turn SFT episode on a single clean train task."""
    targets = _extract_target_placements(task)
    if not targets or len(targets) + 6 > max_tool_calls:
        return None

    env = new_env_for_tasks([task], split_name="train", max_turns=max_tool_calls)
    reset_res = env.reset(split="train", index=0, seed=rng.randint(1, 10_000_000))
    obs = reset_res["observation"]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": HARNESS_SYSTEM_PROMPTS[harness]},
        {"role": "user", "content": build_initial_user_message(env, obs, max_tool_calls=max_tool_calls)},
    ]
    call_counter = [0]
    fixed_ids = {
        int(e.get("id", idx))
        for idx, e in enumerate(task.constraints.get("elements", []))
        if e.get("class") in _FIXED_DIAG_CLASSES
    }

    placed_targets = copy.deepcopy(targets)
    perturbed_indices: list[int] = []
    if episode_type == "type_b" and len(targets) >= 3:
        n_perturb = min(3, max(2, len(targets) // 5))
        perturbed_indices = rng.sample(range(len(targets)), k=n_perturb)
        for pi in perturbed_indices:
            shift_x = rng.choice([-1.0, 1.0]) * round(rng.uniform(2.5, 4.8), 2)
            shift_y = rng.choice([-1.0, 1.0]) * round(rng.uniform(2.5, 4.8), 2)
            placed_targets[pi]["x"] = round(placed_targets[pi]["x"] + shift_x, 2)
            placed_targets[pi]["y"] = round(placed_targets[pi]["y"] + shift_y, 2)

    # Batch initial placements in groups of up to 5 to fit comfortably in 1024 output tokens.
    batch_size = 5
    for start in range(0, len(placed_targets), batch_size):
        chunk = placed_targets[start : start + batch_size]
        calls = [("place", dict(t_id_only)) for t_id_only in (
            {"id": c["id"], "x": c["x"], "y": c["y"], "angle": c["angle"]} for c in chunk
        )]
        ids_str = ", ".join(f"{c['id']}({c['class']})" for c in chunk)
        note = (
            f"Placing elements [{ids_str}] inside the site polygon with portal clearance."
            if start == 0
            else f"Continuing placement batch for elements [{ids_str}]."
        )
        _, any_err, done = _run_tool_turn(env, calls, note, call_counter, messages)
        if any_err or done:
            return None

    # Verify geometry after placement.
    last_obs, any_err, done = _run_tool_turn(
        env,
        [("verify_fast", {})],
        "Checking fast geometry constraints (containment, overlaps, and soft layout score).",
        call_counter,
        messages,
    )
    if any_err or done:
        return None

    fast = last_obs.get("fast_check", {})

    # If Type B perturbed elements, explicitly restore perturbed targets first if needed,
    # or follow real fast_check diagnostics iteratively.
    if episode_type == "type_b" and perturbed_indices and env._turns + len(perturbed_indices) + 3 <= max_tool_calls:
        diag = fast.get("diagnostics", {})
        if not fast.get("compliant_geom", False) or float(fast.get("cs_geom_upper_bound", 0.0)) < min_cs:
            # Prefer real diagnostic moves first if small; otherwise re-place perturbed items precisely.
            fix_calls: list[tuple[str, dict[str, Any]]] = []
            for pi in perturbed_indices:
                tgt = targets[pi]
                fix_calls.append(("place", {"id": tgt["id"], "x": tgt["x"], "y": tgt["y"], "angle": tgt["angle"]}))
            ov_n = diag.get("overlap_count", 0)
            oob_n = diag.get("out_of_boundary_count", 0)
            note = (
                f"Detected {ov_n} overlaps and {oob_n} out-of-boundary issues in `verify_fast`; "
                "repositioning the misaligned elements cleanly."
            )
            last_obs, any_err, done = _run_tool_turn(env, fix_calls, note, call_counter, messages)
            if any_err or done:
                return None
            last_obs, any_err, done = _run_tool_turn(
                env,
                [("verify_fast", {})],
                "Re-running `verify_fast` after targeted spatial correction.",
                call_counter,
                messages,
            )
            if any_err or done:
                return None
            fast = last_obs.get("fast_check", {})

    # Iterative diagnostic repair up to 4 moves if not yet compliant_geom
    for _ in range(4):
        if fast.get("compliant_geom", False):
            break
        if env._turns + 4 > max_tool_calls:
            break
        mv = _next_repair_move(fast, fixed_ids)
        if mv is None:
            break
        _, any_err, done = _run_tool_turn(
            env,
            [("move", mv)],
            f"Translating element {mv['id']} by (dx={mv['dx']}, dy={mv['dy']}) using fast_check correction.",
            call_counter,
            messages,
        )
        if any_err or done:
            return None
        last_obs, any_err, done = _run_tool_turn(
            env,
            [("verify_fast", {})],
            "Verifying geometry after diagnostic translation.",
            call_counter,
            messages,
        )
        if any_err or done:
            return None
        fast = last_obs.get("fast_check", {})

    # Run full CANDO Voronoi routing check + submit
    if env._turns + 2 > max_tool_calls:
        return None
    last_obs, any_err, done = _run_tool_turn(
        env,
        [("verify_full", {})],
        "Running full CANDO evaluation including Voronoi vehicle routing feasibility (hc_flow).",
        call_counter,
        messages,
    )
    if any_err or done:
        return None

    full = last_obs.get("full_check", {})
    hcm_score = float(full.get("hcm", {}).get("score", 0.0))
    cs_val = float(full.get("cs", 0.0))
    if hcm_score < 0.999 or cs_val < min_cs:
        return None

    last_obs, any_err, done = _run_tool_turn(
        env,
        [("submit", {})],
        f"Layout verified compliant (HCM={hcm_score:.2f}, CS={cs_val:.4f}); submitting final CAD layout.",
        call_counter,
        messages,
    )
    if any_err or not done:
        return None

    final_eval = env._last_eval or {}
    final_cs = float(final_eval.get("cs", 0.0))
    final_hcm = float(final_eval.get("hcm", {}).get("score", 0.0))
    violations = final_eval.get("diagnostics", {}).get("integrity_violations", [])
    if final_hcm < 0.999 or final_cs < min_cs or violations:
        return None

    return {
        "task_id": task.task_id,
        "harness": harness,
        "episode_type": episode_type,
        "cs": round(final_cs, 4),
        "reward": round(float(env._reward), 4),
        "hcm_score": round(final_hcm, 4),
        "turns": int(env._turns),
        "messages": messages,
        "tools": ALPS_OPENAI_TOOLS,
    }


def messages_with_json_string_args(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert `tool_calls[j].function.arguments` from dict -> compact JSON string when needed."""
    out = copy.deepcopy(messages)
    for msg in out:
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, dict):
                fn["arguments"] = json.dumps(args, separators=(",", ":"))
    return out


def messages_with_dict_args(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize `messages` so `content` is never None and `tool_calls[j].function.arguments` is a clean dict."""
    out = copy.deepcopy(messages)
    for msg in out:
        if msg.get("content") is None:
            msg["content"] = ""
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            parsed: dict[str, Any]
            if isinstance(raw_args, dict):
                parsed = raw_args
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args or "{}")
                    parsed = loaded if isinstance(loaded, dict) else {}
                except ValueError:
                    parsed = {}
            else:
                parsed = {}
            fn["arguments"] = {k: v for k, v in parsed.items() if v is not None}
            tc["function"] = fn
    return out


def _sft_worker_job(payload: tuple[AlpsTask, str, str, int, float, int]) -> dict[str, Any] | None:
    task, harness, ep_type, max_tool_calls, min_cs, ep_seed = payload
    return _rollout_train_sft_episode(
        task,
        harness,
        ep_type,
        max_tool_calls=max_tool_calls,
        min_cs=min_cs,
        rng=random.Random(ep_seed),
    )


def generate_train_sft_episodes(
    clean_train_tasks: list[AlpsTask],
    *,
    max_episodes: int = 360,
    harnesses: tuple[str, ...] = HARNESSES,
    min_cs: float = 0.70,
    max_tool_calls: int = 28,
    max_elements: int = 24,
    type_b_fraction: float = 0.35,
    workers: int | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate and verify multi-turn SFT episodes strictly from decontaminated train tasks."""
    rng = random.Random(seed)
    pool = [
        t for t in clean_train_tasks
        if t.ground_truth is not None and t.num_elements <= max_elements and _FAST_HC is not None
    ]
    rng.shuffle(pool)
    if not pool:
        return [], {
            "pool_size": 0,
            "attempted": 0,
            "kept": 0,
            "rejected": 0,
            "by_harness": {h: 0 for h in harnesses},
            "by_type": {"type_a": 0, "type_b": 0},
            "mean_cs": 0.0,
            "min_cs": 0.0,
            "mean_turns": 0.0,
        }

    episodes: list[dict[str, Any]] = []
    counts_by_harness: dict[str, int] = {h: 0 for h in harnesses}
    counts_by_type: dict[str, int] = {"type_a": 0, "type_b": 0}
    attempted = 0
    rejected = 0

    def _pick_type(idx: int) -> str:
        # Interleave type_a and type_b evenly starting from idx=0 (`type_a`, `type_b`, `type_a`, ...).
        step_period = max(2, int(round(1.0 / max(0.05, type_b_fraction))))
        return "type_b" if (idx % step_period) == 1 else "type_a"

    n_workers = workers if workers is not None else (min(8, max(2, os.cpu_count() or 2)) if max_episodes >= 16 else 1)

    if n_workers <= 1:
        task_cursor = 0
        while len(episodes) < max_episodes and task_cursor < len(pool) * 3:
            task = pool[task_cursor % len(pool)]
            h = harnesses[task_cursor % len(harnesses)]
            ep_type = _pick_type(task_cursor)
            task_cursor += 1
            attempted += 1
            ep = _rollout_train_sft_episode(
                task,
                h,
                ep_type,
                max_tool_calls=max_tool_calls,
                min_cs=min_cs,
                rng=rng,
            )
            if ep is None:
                rejected += 1
                continue
            episodes.append(ep)
            counts_by_harness[h] += 1
            counts_by_type[ep_type] += 1
    else:
        # Prepare a conservative candidate batch (~2.2x target) in interleaved harness/type order.
        n_candidates = min(len(pool) * 3, int(math.ceil(max_episodes * 2.4)))
        jobs = [
            (
                pool[i % len(pool)],
                harnesses[i % len(harnesses)],
                _pick_type(i),
                max_tool_calls,
                min_cs,
                seed + i * 97,
            )
            for i in range(n_candidates)
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for ep in ex.map(_sft_worker_job, jobs, chunksize=4):
                attempted += 1
                if ep is None:
                    rejected += 1
                    continue
                episodes.append(ep)
                counts_by_harness[ep["harness"]] += 1
                counts_by_type[ep["episode_type"]] += 1
                if len(episodes) >= max_episodes:
                    break

    mean_cs = round(sum(e["cs"] for e in episodes) / max(1, len(episodes)), 4)
    mean_turns = round(sum(e["turns"] for e in episodes) / max(1, len(episodes)), 2)
    stats = {
        "pool_size": len(pool),
        "attempted": attempted,
        "kept": len(episodes),
        "rejected": rejected,
        "workers": n_workers,
        "by_harness": counts_by_harness,
        "by_type": counts_by_type,
        "mean_cs": mean_cs,
        "min_cs": min((e["cs"] for e in episodes), default=0.0),
        "mean_turns": mean_turns,
    }
    return episodes, stats
