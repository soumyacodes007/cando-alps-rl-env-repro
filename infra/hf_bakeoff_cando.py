"""HF Jobs multi-harness zero-shot bakeoff: Qwen/Qwen3.5-4B vs Qwen/Qwen3.5-9B on ALPS-Bench (CANDO).

Runs on Hugging Face Jobs (`vllm/vllm-openai:latest`, `a100-large`) using the exact
OpenEnv `ALPSBenchEnvironment` tools and verified `score_layout` / `compute_episode_reward`
grader across all 3 target agent harness profiles (`hermes`, `pi`, `opencode`).

Local dry-run ($0):
    python infra/hf_bakeoff_cando.py --dry-run
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DEFAULT_MODELS = ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"]
DEFAULT_HARNESSES = ["hermes", "pi", "opencode"]

HARNESS_SYSTEM_PROMPTS: dict[str, str] = {
    "hermes": (
        "You are an autonomous CAD spatial optimization agent inside the Hermes tool harness. "
        "Your goal is to place and refine all movable facility elements within the irregular site "
        "Layout Polygon so there are zero overlaps, zero out-of-boundary violations, valid clearances "
        "to Entrance/Exit portals, and feasible vehicle routing (high CS in [0, 1]). "
        "Use `place`, `move`, `rotate`, and `verify_fast` iteratively, then `submit` once satisfied."
    ),
    "pi": (
        "You are operating in the Pi iterative verification harness for ALPS-Bench site layout design. "
        "Inspect element dimensions, site bounds, and initial fast_check feedback carefully. "
        "Fix hard geometric violations (overlap, boundary containment) before optimizing soft proximity, "
        "compositionality, and orientation, calling `verify_fast` after batches of mutations and `submit` to finish."
    ),
    "opencode": (
        "You are an OpenCode geometric repair agent working on a live Home/Service-Site CAD layout. "
        "Call deterministic layout tools cleanly with valid JSON arguments (`id`, `x`, `y`, `dx`, `dy`, `angle`). "
        "Check geometry via `verify_fast` (or `verify_full` for Voronoi routing check) and call `submit` before turn limit."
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


def _ensure_deps() -> None:
    req = [
        ("shapely", "shapely>=2.0"),
        ("geopandas", "geopandas>=1.0"),
        ("networkx", "networkx>=3.2"),
        ("scipy", "scipy>=1.14"),
        ("matplotlib", "matplotlib>=3.9"),
        ("pandas", "pandas>=2.2"),
        ("pyarrow", "pyarrow>=18.0"),
        ("sklearn", "scikit-learn>=1.5"),
        ("huggingface_hub", "huggingface_hub>=0.30"),
        ("openai", "openai>=1.50"),
    ]
    missing = []
    for mod, pkg in req:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[bakeoff] Installing missing packages: {missing}", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
        except subprocess.CalledProcessError:
            subprocess.check_call(["uv", "pip", "install", "--system", "-q", *missing])


def _wait_vllm(url: str, proc: subprocess.Popen[Any], log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    last_print = 0.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM exited early (code={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=3) as resp:
                if resp.status == 200:
                    print("[bakeoff] vLLM /health OK", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        if time.monotonic() - last_print > 25:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-3:] if log_path.is_file() else []
            print(f"[bakeoff] Waiting for vLLM... {lines}", flush=True)
            last_print = time.monotonic()
        time.sleep(3.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
    raise TimeoutError(f"vLLM failed /health within {timeout_s}s.\n{tail}")


def _new_env_for_tasks(val_tasks: list[Any], max_turns: int) -> Any:
    from cando_harness.openenv_server import ALPSBenchEnvironment

    env = object.__new__(ALPSBenchEnvironment)
    env.max_turns = max_turns
    env._splits = {"val": val_tasks}
    env._rng = random.Random(0)
    env._task = None
    env._solution = None
    env._turns = 0
    env._done = False
    env._last_eval = None
    env._reward = 0.0
    env._history = []
    return env


def _summarize_episodes(episodes: list[dict[str, Any]], strict_threshold: float = 0.70) -> dict[str, Any]:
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

    return {
        "count": n,
        "tasks": len(by_task),
        "groups_k_ge_2": n_groups,
        "mean_cs": round(mean_cs, 4),
        "cs_ci95": round(ci95, 4),
        "mean_reward": round(sum(rew_vals) / n, 4),
        "strict_pass_rate": round(sum(1 for c in cs_vals if c >= strict_threshold) / n, 4),
        "nonzero_var_frac": round(nonzero / max(1, n_groups), 4) if n_groups else 0.0,
        "mean_within_group_std": round(sum(stds) / len(stds), 4) if stds else 0.0,
        "mean_headroom": round(sum(headrooms) / len(headrooms), 4) if headrooms else 0.0,
        "valid_tool_call_rate": round(valid_calls / max(1, total_calls), 4) if total_calls else 0.0,
        "tool_error_rate": round(error_calls / max(1, total_calls), 4) if total_calls else 0.0,
        "submit_rate": round(sum(1 for e in episodes if e["submitted"]) / n, 4),
        "mean_turns": round(sum(int(e["turns"]) for e in episodes) / n, 2),
        "mean_completion_tokens": round(sum(int(e["completion_tokens"]) for e in episodes) / n, 1),
    }


def _run_episode(
    *,
    client: Any,
    model_name: str,
    val_tasks: list[Any],
    task_idx: int,
    harness: str,
    rep_idx: int,
    max_turns: int,
    seed: int,
) -> dict[str, Any]:
    env = _new_env_for_tasks(val_tasks, max_turns=max_turns)
    reset_res = env.reset(split="val", index=task_idx, seed=seed)
    obs = reset_res["observation"]
    task_id = obs["task"]["id"]

    # Trim full polygon points inside prompt only if huge, while keeping exact site_bounds, portals, elements
    site = obs["site"]
    fast0 = obs["initial_fast_check"]
    user_intro = json.dumps(
        {
            "task": obs["task"],
            "site": site,
            "initial_fast_check": fast0,
            "max_turns": max_turns,
            "instruction": (
                "Optimize all movable element placements to satisfy boundary containment, zero overlap, "
                "clearances, and vehicle routing. Call tools iteratively and finish with `submit`."
            ),
        }
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": HARNESS_SYSTEM_PROMPTS[harness]},
        {"role": "user", "content": user_intro},
    ]

    completion_tokens = 0
    tool_calls_total = 0
    tool_calls_valid = 0
    tool_calls_error = 0
    submitted = False
    done = False
    reward = 0.0
    last_step_obs: dict[str, Any] = {}

    for _ in range(max_turns):
        if done:
            break
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=ALPS_OPENAI_TOOLS,
                tool_choice="auto",
                temperature=0.7,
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
                        "No tool call detected. Emit one or more JSON tool calls (`place`, `move`, `rotate`, "
                        "`verify_fast`, `submit`). Current fast check: " + json.dumps(last_step_obs)
                    ),
                }
            )
            continue

        for tc in tcs[:4]:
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
                # Compact observation payload to keep prompt short across turns
                compact_obs = {
                    "turn": last_step_obs.get("turn"),
                    "action": last_step_obs.get("action"),
                    "error": last_step_obs.get("error"),
                    "fast_check": last_step_obs.get("fast_check"),
                    "full_check": last_step_obs.get("full_check"),
                }
                tool_text = json.dumps({k: v for k, v in compact_obs.items() if v is not None})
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
        # Force end-of-episode full scoring
        while not done and env._turns < max_turns:
            step_res = env.step({"type": "submit"})
            done = bool(step_res["done"])
            reward = float(step_res["reward"])

    final_eval = env._last_eval or {}
    final_cs = float(final_eval.get("cs", final_eval.get("cs_geom_upper_bound", 0.0)))
    return {
        "task_id": task_id,
        "task_idx": task_idx,
        "harness": harness,
        "rep_idx": rep_idx,
        "cs": round(final_cs, 4),
        "reward": round(float(env._reward or reward), 4),
        "turns": int(env._turns),
        "submitted": bool(submitted),
        "completion_tokens": int(completion_tokens),
        "tool_calls_total": int(tool_calls_total),
        "tool_calls_valid": int(tool_calls_valid),
        "tool_calls_error": int(tool_calls_error),
    }


def build_bakeoff_plan() -> dict[str, Any]:
    return {
        "artifacts_repo": os.environ.get("ARTIFACTS_REPO", "debojyotidm/cando-rl-artifacts"),
        "models": [m.strip() for m in os.environ.get("MODELS", ",".join(DEFAULT_MODELS)).split(",") if m.strip()],
        "harnesses": list(DEFAULT_HARNESSES),
        "n_tasks": int(os.environ.get("N_TASKS", "10")),
        "k_repeats": int(os.environ.get("K_REPEATS", "4")),
        "max_turns": int(os.environ.get("MAX_TURNS", "12")),
        "max_elements": int(os.environ.get("MAX_ELEMENTS", "24")),
        "max_workers": int(os.environ.get("MAX_WORKERS", "12")),
    }


def run_bakeoff(plan: dict[str, Any]) -> dict[str, Any]:
    _ensure_deps()
    from huggingface_hub import HfApi, snapshot_download
    from openai import OpenAI

    hf_token = os.environ["HF_TOKEN"]
    bundle_root = Path("/tmp/cando_bundle")
    print(f"[bakeoff] Downloading {plan['artifacts_repo']} ...", flush=True)
    snapshot_download(
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        allow_patterns=["code/**"],
        local_dir=str(bundle_root),
        token=hf_token,
    )
    code_root = bundle_root / "code"
    for p in (str(code_root / "src"), str(code_root / "vendor" / "cando" / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from cando_harness.dataset import load_split, select_stratified

    val_all = load_split("val")
    val_tasks = select_stratified(val_all, n=plan["n_tasks"], max_elements=plan["max_elements"])
    print(f"[bakeoff] Selected {len(val_tasks)} stratified val tasks (max_elements={plan['max_elements']})", flush=True)

    out_root = Path("/tmp/bakeoff_out")
    out_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"plan": plan, "models": {}}

    for model_id in plan["models"]:
        slug = model_id.replace("/", "__").lower()
        vllm_log = out_root / f"vllm_{slug}.log"
        vllm_cmd = [
            "vllm",
            "serve",
            model_id,
            "--port",
            "8000",
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.88",
            "--max-model-len",
            "16384",
            "--enable-prefix-caching",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
            "--reasoning-parser",
            "qwen3",
            "--served-model-name",
            "qwen",
        ]
        print(f"[bakeoff] Starting vLLM for {model_id} ...", flush=True)
        vfh = vllm_log.open("w", encoding="utf-8")
        vproc = subprocess.Popen(vllm_cmd, stdout=vfh, stderr=subprocess.STDOUT)
        t_model0 = time.monotonic()
        episodes: list[dict[str, Any]] = []
        try:
            _wait_vllm("http://127.0.0.1:8000", vproc, vllm_log, timeout_s=600)
            client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-hf")
            jobs = [
                (harness, t_idx, rep)
                for harness in plan["harnesses"]
                for t_idx in range(len(val_tasks))
                for rep in range(plan["k_repeats"])
            ]
            print(f"[bakeoff] Running {len(jobs)} episodes for {model_id} (workers={plan['max_workers']}) ...", flush=True)
            with ThreadPoolExecutor(max_workers=plan["max_workers"]) as pool:
                futs = {
                    pool.submit(
                        _run_episode,
                        client=client,
                        model_name="qwen",
                        val_tasks=val_tasks,
                        task_idx=t_idx,
                        harness=harness,
                        rep_idx=rep,
                        max_turns=plan["max_turns"],
                        seed=2026 + t_idx * 100 + rep,
                    ): (harness, t_idx, rep)
                    for harness, t_idx, rep in jobs
                }
                done_cnt = 0
                for fut in as_completed(futs):
                    ep = fut.result()
                    episodes.append(ep)
                    done_cnt += 1
                    if done_cnt % 20 == 0 or done_cnt == len(jobs):
                        print(f"[bakeoff:{model_id}] {done_cnt}/{len(jobs)} last={ep['harness']}:{ep['task_id']} cs={ep['cs']}", flush=True)
        finally:
            if vproc.poll() is None:
                vproc.terminate()
                try:
                    vproc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    vproc.kill()
            vfh.close()
            time.sleep(5.0)

        ep_file = out_root / f"episodes_{slug}.jsonl"
        ep_file.write_text("\n".join(json.dumps(e) for e in episodes) + "\n", encoding="utf-8")

        by_h = {
            h: _summarize_episodes([e for e in episodes if e["harness"] == h])
            for h in plan["harnesses"]
        }
        overall = _summarize_episodes(episodes)
        report["models"][model_id] = {
            "wall_seconds": round(time.monotonic() - t_model0, 1),
            "overall": overall,
            "by_harness": by_h,
        }
        print(f"[bakeoff] {model_id} overall: {json.dumps(overall)}", flush=True)

    best_model = max(
        report["models"],
        key=lambda m: (
            float(report["models"][m]["overall"].get("nonzero_var_frac", 0.0)) * 0.5
            + float(report["models"][m]["overall"].get("mean_headroom", 0.0))
            + float(report["models"][m]["overall"].get("mean_cs", 0.0)) * 0.25
        ),
    )
    best_valid_rate = float(report["models"][best_model]["overall"].get("valid_tool_call_rate", 0.0))
    report["recommended_for_rl"] = best_model
    report["sft_warmup_recommended"] = best_valid_rate < 0.85
    report["recommendation_reason"] = (
        f"Selected {best_model} on combined GRPO nonzero_var_frac + headroom + CS; "
        f"valid_tool_call_rate={best_valid_rate:.3f} "
        f"({'SFT format warmup recommended before GRPO' if best_valid_rate < 0.85 else 'ready directly for GRPO'})."
    )

    rep_path = out_root / "bakeoff_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"recommended_for_rl": best_model, "sft_warmup_recommended": report["sft_warmup_recommended"], "models": {k: v["overall"] for k, v in report["models"].items()}}, indent=2), flush=True)

    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(out_root),
        path_in_repo="bakeoff",
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        commit_message="Upload zero-shot Qwen3.5-4B vs Qwen3.5-9B multi-harness bakeoff results",
    )
    print(f"[bakeoff] Uploaded results to hf://datasets/{plan['artifacts_repo']}/bakeoff/", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HF Jobs Qwen3.5-4B vs 9B bakeoff for ALPS-Bench.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    plan = build_bakeoff_plan()
    if args.dry_run:
        print(json.dumps({"plan": plan, "n_tools": len(ALPS_OPENAI_TOOLS), "harnesses": list(HARNESS_SYSTEM_PROMPTS)}, indent=2))
        return 0
    run_bakeoff(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
