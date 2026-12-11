"""Modal Dojo + Spindle Simultaneous 3-Harness Multi-LoRA GRPO (`Qwen/Qwen3.5-2B`).

Runs `hermes`, `pi`, and `opencode` LoRA adapters concurrently on ONE shared
Spindle `1x H100` trainer + `1x H100` SGLang Stitch sampler, streaming live
step metrics, GRPO advantages, rollout samples, and phase timings into the
Modal Dojo observability dashboard under a strict 19-minute active cap.

Note: Always stop Spindle server/backend apps after the run finishes (`modal app stop`)
so GPU spend drops to $0/hr while the CPU-only Dojo Dashboard stays live.

Local dry-run ($0):
    python infra/modal_dojo_spindle_cando.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "vendor" / "cando" / "src")):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

CODE_ROOT_IN_IMAGE = "/root/cando_code"

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

HARNESS_INSTRUCTIONS: dict[str, str] = {
    "hermes": (
        "You are an autonomous CAD spatial layout agent in the Hermes harness. "
        "Move and rotate all movable elements inside `site_polygon` to eliminate overlaps "
        "and boundary violations while maintaining clean routing clearances."
    ),
    "pi": (
        "You are operating in the Pi iterative spatial verification harness. "
        "Read `fast_check` overlap/boundary corrections carefully and output clean coordinates "
        "and orthogonal rotations (0 or 90 deg) for all movable elements."
    ),
    "opencode": (
        "You are an OpenCode CAD geometry repair agent. Return strictly valid JSON with "
        "`placements` so every movable element sits inside `site_polygon` with zero overlaps."
    ),
}


def extract_placements_json(text: str) -> dict[str, Any] | None:
    """Extract a JSON object containing `placements` from model output."""
    if not text:
        return None
    candidates: list[str] = [text.strip()]
    candidates.extend(m.group(1).strip() for m in _FENCE_RE.finditer(text))
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1].strip())
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("placements"), list):
                return obj
        except Exception:
            continue
    return None


def build_compact_prompt_messages(
    task: Any,
    baseline_sol: dict[str, Any],
    fast_check: dict[str, Any],
    harness: str,
) -> list[dict[str, str]]:
    """Build leak-free CANDO layout repair chat messages for `Qwen/Qwen3.5-2B`."""
    elems = task.constraints.get("elements", [])
    site_pts: list[list[float]] = []
    portals: list[dict[str, Any]] = []
    spec_by_id: dict[int, dict[str, Any]] = {}

    for idx, e in enumerate(elems):
        cls = e.get("class")
        if cls == "Layout Polygon" and e.get("polygon"):
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in e["polygon"]]
            if len(pts) > 1 and pts[0] == pts[-1]:
                pts = pts[:-1]
            if len(pts) > 20:
                step = len(pts) / 20.0
                pts = [pts[int(i * step)] for i in range(20)]
            site_pts = pts
        elif cls in ("Entrance", "Exit") and e.get("polygon"):
            xs = [float(p[0]) for p in e["polygon"]]
            ys = [float(p[1]) for p in e["polygon"]]
            portals.append(
                {
                    "class": cls,
                    "cx": round(sum(xs) / len(xs), 1),
                    "cy": round(sum(ys) / len(ys), 1),
                }
            )
        else:
            spec_by_id[idx] = e

    cur_items: list[dict[str, Any]] = []
    for e in baseline_sol.get("elements", []):
        eid = int(e.get("id", -1))
        if eid not in spec_by_id:
            continue
        pts = e.get("polygon") or []
        if len(pts) < 3:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        sp = spec_by_id[eid]
        cur_items.append(
            {
                "id": eid,
                "class": str(sp.get("class")),
                "w": round(float(sp["width"]), 1),
                "h": round(float(sp["height"]), 1),
                "cx": round((min(xs) + max(xs)) * 0.5, 1),
                "cy": round((min(ys) + max(ys)) * 0.5, 1),
            }
        )

    diag = fast_check.get("diagnostics", {})
    payload = {
        "task_id": task.task_id,
        "site_polygon": site_pts,
        "portals": portals,
        "movable_elements": cur_items,
        "fast_check": {
            "hc_geo": round(float(fast_check.get("hc_geo", 0.0)), 3),
            "cs_upper": round(float(fast_check.get("cs_geom_upper_bound", 0.0)), 3),
            "overlaps": len(diag.get("overlaps_top", [])),
            "oob": len(diag.get("out_of_boundaries_top", [])),
            "overlaps_top": diag.get("overlaps_top", [])[:4],
            "oob_top": diag.get("out_of_boundaries_top", [])[:4],
        },
        "output_schema": '{"placements":[{"id":3,"x":12.5,"y":18.0,"angle":0}]}',
    }
    return [
        {"role": "system", "content": HARNESS_INSTRUCTIONS[harness]},
        {
            "role": "user",
            "content": (
                "Return ONLY one JSON object `{\"placements\":[...]}` placing movable elements "
                "(valid `id`, center `(x, y)` inside `site_polygon`, `angle` 0 or 90). "
                + json.dumps(payload, separators=(",", ":"))
            ),
        },
    ]


def score_cando_completion(
    response_text: str,
    task: Any,
    baseline_sol: dict[str, Any],
) -> dict[str, Any]:
    """Score one completion deterministically with real CANDO `score_layout` (reference-free)."""
    from cando_harness.dataset import FIXED_INPUT_CLASSES
    from cando_harness.tools_cli import mutate_place
    from cando_harness.verifier import score_layout

    parsed = extract_placements_json(response_text)
    if parsed is None:
        return {
            "reward": 0.0,
            "cs": 0.0,
            "hc_geo": 0.0,
            "hc_flow": 0.0,
            "hcm": 0.0,
            "valid_json": False,
            "moved_count": 0,
        }

    fixed_ids = {
        int(e.get("id", idx))
        for idx, e in enumerate(task.constraints.get("elements", []))
        if e.get("class") in FIXED_INPUT_CLASSES
    }
    movable_ids = {
        int(e.get("id", idx))
        for idx, e in enumerate(task.constraints.get("elements", []))
        if idx not in fixed_ids
    }
    sol = copy.deepcopy(baseline_sol)
    moved_ids: set[int] = set()
    for item in parsed.get("placements", []):
        if not isinstance(item, dict):
            continue
        try:
            eid = int(item["id"])
            cx = float(item["x"])
            cy = float(item["y"])
            ang_raw = int(item.get("angle", 0))
            ang = ang_raw if ang_raw in (0, 90, 180, 270) else 0
            if eid not in movable_ids or not (math.isfinite(cx) and math.isfinite(cy)):
                continue
            sol = mutate_place(sol, task.constraints, eid, cx, cy, ang)
            moved_ids.add(eid)
        except Exception:
            continue

    if not moved_ids:
        return {
            "reward": 0.02,
            "cs": 0.0,
            "hc_geo": 0.0,
            "hc_flow": 0.0,
            "hcm": 0.0,
            "valid_json": True,
            "moved_count": 0,
        }

    ev = score_layout(sol, task.constraints, ground_truth=None)
    cs = float(ev.get("cs", 0.0))
    hcm_dict = ev.get("hcm") or {}
    hc_geo = float(hcm_dict.get("hc_geo", ev.get("hc_geo", 0.0)))
    hc_flow = float(hcm_dict.get("hc_flow", 0.0))
    hcm_score = float(hcm_dict.get("score", 0.0))
    moved_frac = len(moved_ids) / max(1, len(movable_ids))
    reward = 0.10 + 0.10 * moved_frac + 0.30 * hc_geo + 0.50 * cs
    reward = max(0.0, min(1.0, round(reward, 4)))
    return {
        "reward": reward,
        "cs": round(cs, 4),
        "hc_geo": round(hc_geo, 4),
        "hc_flow": round(hc_flow, 4),
        "hcm": round(hcm_score, 4),
        "valid_json": True,
        "moved_count": len(moved_ids),
    }


def compute_group_advantages(rewards: list[float]) -> tuple[list[float], float, bool]:
    """Return GRPO z-normalized advantages clamped to [-3, 3], group std, and degeneracy flag."""
    if len(rewards) < 2:
        return [0.0] * len(rewards), 0.0, True
    mean_r = sum(rewards) / len(rewards)
    std_r = statistics.stdev(rewards)
    if std_r < 1e-6:
        return [0.0] * len(rewards), 0.0, True
    advs = [max(-3.0, min(3.0, (r - mean_r) / (std_r + 1e-6))) for r in rewards]
    return advs, float(std_r), False


def build_importance_sampling_datum(
    prompt_ids: list[int],
    action_tokens: list[int],
    action_logprobs: list[float],
    advantage: float,
) -> Any:
    """Construct right-shifted `tinker.Datum` matching `tinker_cookbook` importance_sampling format."""
    import torch
    from tinker import types

    if len(action_tokens) == 0:
        raise ValueError("action_tokens must be non-empty")
    lps = list(action_logprobs) if action_logprobs and len(action_logprobs) == len(action_tokens) else [0.0] * len(action_tokens)
    all_tokens = list(prompt_ids) + list(action_tokens)
    n_p = len(prompt_ids)
    n_a = len(action_tokens)
    if len(all_tokens) < 2:
        raise ValueError("Total token sequence must be >= 2")

    target_tokens = all_tokens[1:]
    logprobs_shifted = ([0.0] * n_p + lps)[1:]
    adv_shifted = ([0.0] * n_p + [float(advantage)] * n_a)[1:]
    mask_shifted = ([0.0] * n_p + [1.0] * n_a)[1:]
    assert len(all_tokens[:-1]) == len(target_tokens) == len(logprobs_shifted) == len(adv_shifted) == len(mask_shifted)

    return types.Datum(
        model_input=types.ModelInput.from_ints(all_tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_torch(torch.tensor(target_tokens, dtype=torch.int64)),
            "logprobs": types.TensorData.from_torch(torch.tensor(logprobs_shifted, dtype=torch.float32)),
            "advantages": types.TensorData.from_torch(torch.tensor(adv_shifted, dtype=torch.float32)),
            "mask": types.TensorData.from_torch(torch.tensor(mask_shifted, dtype=torch.float32)),
        },
    )


def _format_prompt_ids(tokenizer: Any, msgs: list[dict[str, str]]) -> list[int]:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        rendered = tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(msgs, **kwargs)
    return list(tokenizer.encode(rendered, add_special_tokens=False))


class CandoSpindleMultiLoRAProgram:
    """Simultaneous 3-harness Multi-LoRA GRPO TinkerProgram streaming live metrics to Modal Dojo."""

    model_name: str = "Qwen/Qwen3.5-2B"
    max_steps: int = 60
    max_wall_s: int = 2400
    hard_timeout_s: int = 3000
    k_group: int = 6
    lora_rank: int = 16
    lr: float = 5e-5
    max_tokens: int = 512
    temperature: float = 0.85
    max_elements: int = 18
    harnesses: tuple[str, ...] = ("hermes", "pi", "opencode")
    artifacts_repo: str = "debojyotidm/cando-rl-artifacts"
    seed: int = 101

    async def run(self, client: Any, ctx: Any) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self.hard_timeout_s):
                return await self._run(client, ctx)
        except TimeoutError:
            raise RuntimeError(
                f"hard timeout: run exceeded {self.hard_timeout_s}s including startup; stopped to cap GPU spend"
            ) from None

    async def _run(self, client: Any, ctx: Any) -> dict[str, Any]:
        from tinker import types

        code_root = Path(CODE_ROOT_IN_IMAGE)
        if not (code_root / "src" / "cando_harness").is_dir():
            raise RuntimeError(f"CANDO code bundle missing at {code_root}")
        for p in (str(code_root / "src"), str(code_root / "vendor" / "cando" / "src")):
            if p not in sys.path:
                sys.path.insert(0, p)

        import cando_harness  # noqa: F401
        if sys.platform != "win32":
            sys.path[:] = [p for p in sys.path if not p.rstrip("/\\").endswith(".deps")]
        from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split
        from cando_harness.tools_cli import init_grid_layout
        from cando_harness.verifier import compute_fast_cs

        raw_train = load_split("train")
        val_all = load_split("val")
        test_all = load_split("test")
        clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)
        assert not find_shared_sites(clean_train, val_all + test_all), "Shared-site contamination detected!"

        pool = [t for t in clean_train if t.num_elements <= self.max_elements]
        rng = random.Random(self.seed)
        rng.shuffle(pool)
        if not pool:
            raise RuntimeError(f"Empty clean train pool for max_elements={self.max_elements}")
        print(f"[spindle-dojo] Clean train pool={len(pool)} (dropped={dropped}); creating 3 Multi-LoRA clients on Spindle ...", flush=True)

        # Allocate all 3 harness LoRA clients concurrently on the shared Spindle H100 node.
        created = await asyncio.gather(
            *(
                client.create_lora_training_client_async(
                    base_model=self.model_name,
                    rank=self.lora_rank,
                    seed=self.seed + i,
                    user_metadata={"harness": h, "project": "cando-alps"},
                )
                for i, h in enumerate(self.harnesses)
            )
        )
        train_clients: dict[str, Any] = dict(zip(self.harnesses, created))
        tokenizer = train_clients[self.harnesses[0]].get_tokenizer()

        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        steps_done = 0
        history: list[dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=6) as score_pool:
            for step in range(1, self.max_steps + 1):
                elapsed_so_far = time.monotonic() - t0
                if elapsed_so_far >= self.max_wall_s:
                    print(f"[spindle-dojo] Hit max_wall_s={self.max_wall_s}s at step {step - 1}; stopping cleanly.", flush=True)
                    break

                t_step0 = time.monotonic()
                task = pool[(step - 1) % len(pool)]
                baseline_sol = await loop.run_in_executor(score_pool, init_grid_layout, task.constraints)
                fast_check = await loop.run_in_executor(score_pool, compute_fast_cs, baseline_sol, task.constraints)

                # 1. Stitch weight sync across all 3 adapters concurrently
                with ctx.phase("checkpoint", step):
                    samplers_list = await asyncio.gather(
                        *(
                            train_clients[h].save_weights_and_get_sampling_client_async(
                                name=f"{h}_s{step:03d}"
                            )
                            for h in self.harnesses
                        )
                    )
                    samplers = dict(zip(self.harnesses, samplers_list))

                # 2. Sample k_group rollouts for all 3 harnesses concurrently & score via real CANDO
                with ctx.phase("rollout", step):
                    prompts_by_h: dict[str, tuple[list[dict[str, str]], list[int]]] = {}
                    for h in self.harnesses:
                        msgs = build_compact_prompt_messages(task, baseline_sol, fast_check, h)
                        pids = _format_prompt_ids(tokenizer, msgs)
                        prompts_by_h[h] = (msgs, pids)

                    sample_params = types.SamplingParams(
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                    )
                    sample_resps = await asyncio.gather(
                        *(
                            samplers[h].sample_async(
                                prompt=types.ModelInput.from_ints(prompts_by_h[h][1]),
                                num_samples=self.k_group,
                                sampling_params=sample_params,
                            )
                            for h in self.harnesses
                        )
                    )

                    # Decode & score all 18 rollouts concurrently in CPU worker pool
                    decode_jobs: list[tuple[str, int, str, str, list[int], list[float]]] = []
                    score_futs = []
                    for h, resp in zip(self.harnesses, sample_resps):
                        msgs, pids = prompts_by_h[h]
                        prompt_txt = msgs[1]["content"]
                        for r_i, seq in enumerate(resp.sequences):
                            toks = list(seq.tokens) if getattr(seq, "tokens", None) is not None else seq.tokens_np.tolist()
                            lps_raw = getattr(seq, "logprobs", None)
                            if lps_raw is not None:
                                lps = [float(x) for x in lps_raw]
                            elif getattr(seq, "logprobs_np", None) is not None:
                                lps = [float(x) for x in seq.logprobs_np.tolist()]
                            else:
                                raise RuntimeError(f"sampler returned no logprobs for {h} rollout {r_i}; importance sampling needs them")
                            if len(lps) != len(toks):
                                raise RuntimeError(f"sampler returned {len(lps)} logprobs for {len(toks)} tokens ({h} rollout {r_i})")
                            resp_txt = tokenizer.decode(toks, skip_special_tokens=True)
                            decode_jobs.append((h, r_i, prompt_txt, resp_txt, toks, lps))
                            score_futs.append(loop.run_in_executor(score_pool, score_cando_completion, resp_txt, task, baseline_sol))

                    scored_list = await asyncio.gather(*score_futs)

                # Organize per harness, compute GRPO advantages, log rollouts + metrics to Dojo
                datums_by_h: dict[str, list[Any]] = {}
                rollout_samples_for_dojo: list[dict[str, Any]] = []
                per_h_stats: dict[str, Any] = {}
                all_rewards: list[float] = []
                all_cs: list[float] = []
                all_hc_geo: list[float] = []
                all_valid: list[float] = []
                all_stds: list[float] = []
                total_datums_step = 0

                idx_cursor = 0
                for g_idx, h in enumerate(self.harnesses):
                    _, pids = prompts_by_h[h]
                    h_rows = decode_jobs[idx_cursor : idx_cursor + self.k_group]
                    h_scores = scored_list[idx_cursor : idx_cursor + self.k_group]
                    idx_cursor += self.k_group

                    rewards = [float(sc["reward"]) for sc in h_scores]
                    advs, grp_std, is_degen = compute_group_advantages(rewards)
                    all_stds.append(grp_std)
                    h_datums: list[Any] = []

                    for (h_name, r_i, p_txt, r_txt, toks, lps), sc, adv in zip(h_rows, h_scores, advs):
                        all_rewards.append(float(sc["reward"]))
                        all_cs.append(float(sc["cs"]))
                        all_hc_geo.append(float(sc["hc_geo"]))
                        all_valid.append(1.0 if sc["valid_json"] else 0.0)
                        rollout_samples_for_dojo.append(
                            {
                                "prompt": p_txt,
                                "response": r_txt,
                                "score": float(sc["reward"]),
                                "group": g_idx,
                                "metadata": {
                                    "harness": h_name,
                                    "task_id": task.task_id,
                                    "repeat": r_i,
                                    "cs": sc["cs"],
                                    "hc_geo": sc["hc_geo"],
                                    "hcm": sc["hcm"],
                                    "valid_json": sc["valid_json"],
                                    "advantage": round(float(adv), 4),
                                },
                            }
                        )
                        if not is_degen and abs(adv) > 1e-6 and len(toks) > 0:
                            try:
                                h_datums.append(build_importance_sampling_datum(pids, toks, lps, adv))
                            except Exception:
                                pass

                    datums_by_h[h] = h_datums
                    total_datums_step += len(h_datums)
                    n_h = max(1, len(h_scores))
                    per_h_stats[h] = {
                        "mean_reward": round(sum(rewards) / max(1, len(rewards)), 4),
                        "max_reward": round(max(rewards) if rewards else 0.0, 4),
                        "mean_cs": round(sum(sc["cs"] for sc in h_scores) / n_h, 4),
                        "mean_hc_geo": round(sum(sc["hc_geo"] for sc in h_scores) / n_h, 4),
                        "valid_json": round(sum(1.0 for sc in h_scores if sc["valid_json"]) / n_h, 4),
                        "group_std": round(grp_std, 4),
                        "datums": len(h_datums),
                    }

                step_metrics = {
                    "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
                    "mean_cs": round(sum(all_cs) / max(1, len(all_cs)), 4),
                    "mean_hc_geo": round(sum(all_hc_geo) / max(1, len(all_hc_geo)), 4),
                    "valid_json_rate": round(sum(all_valid) / max(1, len(all_valid)), 4),
                    "adv_group_std": round(sum(all_stds) / max(1, len(all_stds)), 4),
                    "trainable_datums": float(total_datums_step),
                }
                for h in self.harnesses:
                    s = per_h_stats[h]
                    step_metrics[f"{h}_reward"] = s["mean_reward"]
                    step_metrics[f"{h}_best_reward"] = s["max_reward"]
                    step_metrics[f"{h}_cs"] = s["mean_cs"]
                    step_metrics[f"{h}_hc_geo"] = s["mean_hc_geo"]
                    step_metrics[f"{h}_valid_json"] = s["valid_json"]
                    step_metrics[f"{h}_adv_std"] = s["group_std"]
                ctx.log_rollouts(step, rollout_samples_for_dojo, metrics=step_metrics)

                # 3. Train all active harness LoRAs concurrently on the shared Spindle H100
                with ctx.phase("train", step):
                    adam_params = types.AdamParams(learning_rate=self.lr, beta1=0.9, beta2=0.95, eps=1e-8, grad_clip_norm=1.0)

                    async def _update_one(h_name: str, datums: list[Any]) -> None:
                        if not datums:
                            return
                        cli = train_clients[h_name]
                        fb_fut = await cli.forward_backward_async(datums, "importance_sampling")
                        opt_fut = await cli.optim_step_async(adam_params)
                        await fb_fut
                        await opt_fut

                    await asyncio.gather(*(_update_one(h, datums_by_h[h]) for h in self.harnesses))

                step_wall_s = round(time.monotonic() - t_step0, 2)
                step_metrics["step_time_s"] = step_wall_s
                ctx.log_metrics(step, **step_metrics)

                steps_done = step
                history.append({"step": step, "task_id": task.task_id, "step_time_s": step_wall_s, **per_h_stats})
                print(
                    f"[spindle-dojo:step {step}/{self.max_steps}] wall={step_wall_s}s "
                    f"mean_r={step_metrics['mean_reward']:.3f} cs={step_metrics['mean_cs']:.3f} "
                    f"datums={total_datums_step} | H={per_h_stats['hermes']['mean_reward']:.3f} "
                    f"P={per_h_stats['pi']['mean_reward']:.3f} O={per_h_stats['opencode']['mean_reward']:.3f}",
                    flush=True,
                )

        return {
            "steps_completed": steps_done,
            "total_wall_s": round(time.monotonic() - t0, 1),
            "history": history,
        }


def build_spindle_recipe(*, hf_token: str | None = None, detach: bool = True) -> Any:
    import modal
    from modal_dojo import SpindleRecipe

    program = CandoSpindleMultiLoRAProgram()
    secrets = [modal.Secret.from_dict({"HF_TOKEN": hf_token})] if hf_token else []
    ignore = ["**/__pycache__/**", "**/*.pyc"]

    def overlay(img: Any) -> Any:
        return img.pip_install(
            "shapely>=2.0",
            "geopandas>=1.0",
            "networkx>=3.2",
            "scipy>=1.14",
            "pandas>=2.2",
            "pyarrow>=18.0",
            "huggingface_hub>=0.30",
        ).add_local_dir(
            str(REPO_ROOT / "src"), f"{CODE_ROOT_IN_IMAGE}/src", copy=True, ignore=ignore
        ).add_local_dir(
            str(REPO_ROOT / "vendor" / "cando" / "src"), f"{CODE_ROOT_IN_IMAGE}/vendor/cando/src", copy=True, ignore=ignore
        ).add_local_dir(
            str(REPO_ROOT / "vendor" / "cando" / "data"), f"{CODE_ROOT_IN_IMAGE}/vendor/cando/data", copy=True, ignore=ignore
        )

    return SpindleRecipe(
        program,
        context_length=32768,
        trainer_gpu="H100",
        trainer_gpus_per_node=1,
        trainer_nodes=1,
        inference_gpu="H100",
        inference_gpus_per_node=1,
        detach=detach,
        max_retries=0,
        cpu=4.0,
        memory=8192,
        image_overlay=overlay,
        secrets=secrets,
    )


def run_dry_run() -> dict[str, Any]:
    from modal_dojo.frameworks.spindle.deployment import Requirements, select_config
    from spindle.deployments import DeploymentConfig

    import cando_harness  # noqa: F401
    if sys.platform != "win32":
        sys.path[:] = [p for p in sys.path if not p.rstrip("/\\").endswith(".deps")]
    from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split
    from cando_harness.tools_cli import init_grid_layout
    from cando_harness.verifier import compute_fast_cs

    program = CandoSpindleMultiLoRAProgram()
    req = Requirements(
        program.model_name,
        0,
        program.lora_rank,
        32768,
        {
            "trainer_gpu": "H100",
            "trainer_gpus_per_node": 1,
            "trainer_nodes": 1,
            "inference_gpu": "H100",
            "inference_gpus_per_node": 1,
        },
    )
    cfg = select_config(req)
    compiled = DeploymentConfig.create(cfg)
    assert cfg.trainer_gpu == "H100" and int(cfg.trainer_gpus_per_node) == 1
    inf_gpu = cfg.inference_gpu[0] if isinstance(cfg.inference_gpu, (list, tuple)) else cfg.inference_gpu
    assert inf_gpu == "H100" and int(getattr(cfg, "inference_gpus_per_node", 1)) == 1

    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)
    assert not find_shared_sites(clean_train, val_all + test_all)
    pool = [t for t in clean_train if t.num_elements <= program.max_elements]
    task = pool[0]
    baseline_sol = init_grid_layout(task.constraints)
    fast_check = compute_fast_cs(baseline_sol, task.constraints)

    sample_placements = []
    for e in baseline_sol["elements"]:
        eid = int(e["id"])
        cls = e.get("class")
        if cls in ("Layout Polygon", "Entrance", "Exit", "OBSTACLE LAYOUT"):
            continue
        xs = [float(p[0]) for p in e["polygon"]]
        ys = [float(p[1]) for p in e["polygon"]]
        sample_placements.append(
            {
                "id": eid,
                "x": round((min(xs) + max(xs)) * 0.5 + 0.5, 2),
                "y": round((min(ys) + max(ys)) * 0.5 + 0.5, 2),
                "angle": 0,
            }
        )
    valid_json_str = json.dumps({"placements": sample_placements})
    good_score = score_cando_completion(valid_json_str, task, baseline_sol)
    bad_score = score_cando_completion("not json at all", task, baseline_sol)
    assert good_score["valid_json"] and good_score["reward"] > bad_score["reward"]
    advs, grp_std, is_degen = compute_group_advantages(
        [bad_score["reward"], good_score["reward"], good_score["reward"] * 0.8]
    )
    assert not is_degen and grp_std > 0

    return {
        "mode": "dry_run_modal_dojo_spindle_verified",
        "spindle_preset": cfg.name,
        "trainer_gpu": f"{cfg.trainer_gpus_per_node}x {cfg.trainer_gpu}",
        "inference_gpu": f"{getattr(cfg, 'inference_gpus_per_node', 1)}x {inf_gpu}",
        "max_loaded_loras": compiled.inference_settings.get("max_loaded_loras"),
        "pool_size": len(pool),
        "dropped_contamination": dropped,
        "sample_task": task.task_id,
        "prompt_chars_hermes": len(build_compact_prompt_messages(task, baseline_sol, fast_check, "hermes")[1]["content"]),
        "good_score": good_score,
        "bad_score": bad_score,
        "sample_adv_std": round(grp_std, 4),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Modal Dojo + Spindle Simultaneous 3-Harness Multi-LoRA GRPO.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--launch", action="store_true")
    args = p.parse_args(argv)
    if args.dry_run:
        print(json.dumps(run_dry_run(), indent=2))
        return 0
    if args.launch:
        recipe = build_spindle_recipe(hf_token=os.environ.get("HF_TOKEN"), detach=True)
        run = recipe.launch(show_output=True, yes=True)
        print(
            json.dumps(
                {
                    "training_run_id": run.training_run_id,
                    "modal_app_id": getattr(run, "modal_app_id", None),
                    "app_name": getattr(run, "app_name", None),
                    "status": str(getattr(run, "status", "")),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    p.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
