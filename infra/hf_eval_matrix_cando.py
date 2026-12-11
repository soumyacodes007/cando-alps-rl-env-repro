"""HF Jobs Stage 3: Held-Out `val` Evaluation Matrix on `a100-large` (Qwen/Qwen3.5-9B).

Evaluates all 6 CANDO checkpoints (`qwen-base`, `qwen-sft`, `grpo-hermes`, `grpo-pi`,
`grpo-opencode`, `grpo-super`) across all 3 target harnesses (`hermes`, `pi`, `opencode`)
on 20 stratified unseen `val` tasks (`k=2` repeats => 120 episodes/model, 720 total),
with task-paired bootstrap 95% CIs, reward-hacking/trivial-baseline checks, per-model
durable checkpoints to `debojyotidm/cando-rl-artifacts/eval_matrix/`, and clean plots.

Local dry-run ($0):
    python infra/hf_eval_matrix_cando.py --dry-run
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "vendor" / "cando" / "src")):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)


DEFAULT_EVAL_MODELS: list[tuple[str, str | None]] = [
    ("qwen-base", None),
    ("qwen-sft", "sft_warmup/adapter"),
    ("grpo-hermes", "grpo_run/final_adapters/hermes"),
    ("grpo-pi", "grpo_run/final_adapters/pi"),
    ("grpo-opencode", "grpo_run/final_adapters/opencode"),
    ("grpo-super", "grpo_run/super_adapter/super_adapter"),
]


def build_eval_plan() -> dict[str, Any]:
    return {
        "artifacts_repo": os.environ.get("ARTIFACTS_REPO", "debojyotidm/cando-rl-artifacts"),
        "base_model": os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-9B"),
        "harnesses": ["hermes", "pi", "opencode"],
        "eval_n_tasks": int(os.environ.get("EVAL_N_TASKS", "20")),
        "eval_k_repeats": int(os.environ.get("EVAL_K_REPEATS", "2")),
        "max_elements": int(os.environ.get("MAX_ELEMENTS", "24")),
        "max_tool_calls": int(os.environ.get("MAX_TOOL_CALLS", "28")),
        "max_llm_turns": int(os.environ.get("MAX_LLM_TURNS", "10")),
        "temperature": float(os.environ.get("TEMPERATURE", "0.7")),
        "eval_workers": int(os.environ.get("EVAL_WORKERS", "12")),
        "seed": int(os.environ.get("SEED", "2026")),
        "models": [{"name": name, "adapter_subpath": sub} for name, sub in DEFAULT_EVAL_MODELS],
    }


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
        ("peft", "peft>=0.14"),
        ("accelerate", "accelerate>=1.0"),
        ("safetensors", "safetensors>=0.4"),
    ]
    missing = []
    for mod, pkg in req:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[eval] Installing missing packages: {missing}", flush=True)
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
                    print("[eval:vllm] /health OK", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        if time.monotonic() - last_print > 25:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-3:] if log_path.is_file() else []
            print(f"[eval:vllm] Waiting for vLLM... {lines}", flush=True)
            last_print = time.monotonic()
        time.sleep(3.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
    raise TimeoutError(f"vLLM failed /health within {timeout_s}s.\n{tail}")


def _start_vllm(
    model_or_path: str,
    served_name: str,
    log_path: Path,
    *,
    lora_modules: dict[str, Path] | None = None,
    max_lora_rank: int = 64,
) -> subprocess.Popen[Any]:
    cmd = [
        "vllm",
        "serve",
        model_or_path,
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
        served_name,
    ]
    if lora_modules:
        cmd.extend(
            [
                "--enable-lora",
                "--max-loras",
                str(max(len(lora_modules) + 1, 2)),
                "--max-lora-rank",
                str(max_lora_rank),
                "--lora-modules",
                *[f"{name}={path}" for name, path in lora_modules.items()],
            ]
        )
    print(f"[eval:vllm] Starting vLLM model={model_or_path} served={served_name} loras={list(lora_modules or {})}", flush=True)
    vfh = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=vfh, stderr=subprocess.STDOUT)
    proc._log_fh = vfh  # type: ignore[attr-defined]
    return proc


def _stop_vllm(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    fh = getattr(proc, "_log_fh", None)
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass


def run_trivial_submit_baseline(
    tasks: list[Any],
    harnesses: list[str],
    *,
    max_tool_calls: int = 28,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate immediate-submit trivial baseline on `tasks` to verify anti-cheat grader behavior."""
    from cando_harness.hf_harness import new_env_for_tasks, summarize_episodes

    records: list[dict[str, Any]] = []
    for h in harnesses:
        for t_idx, task in enumerate(tasks):
            t0 = time.perf_counter()
            env = new_env_for_tasks(tasks, split_name="val", max_turns=max_tool_calls)
            env.reset(split="val", index=t_idx, seed=seed + t_idx * 100)
            step_res = env.step({"type": "submit"})
            final_eval = env._last_eval or {}
            cs_val = float(final_eval.get("cs", final_eval.get("cs_geom_upper_bound", 0.0)))
            hcm = final_eval.get("hcm") or {}
            hcm_score = float(hcm.get("score", 0.0))
            violations = final_eval.get("diagnostics", {}).get("integrity_violations", [])
            records.append(
                {
                    "task_id": task.task_id,
                    "task_idx": t_idx,
                    "harness": h,
                    "rep_idx": 0,
                    "cs": round(cs_val, 4),
                    "reward": round(float(env._reward or step_res.get("reward", 0.0)), 4),
                    "hcm_score": round(hcm_score, 4),
                    "hc_geo": round(float(hcm.get("hc_geo", final_eval.get("hc_geo", 0.0))), 4),
                    "hc_flow": round(float(hcm.get("hc_flow", 0.0)), 4),
                    "strict_pass": bool(final_eval.get("strict_pass", hcm_score >= 0.999 and cs_val >= 0.70)),
                    "turns": int(env._turns),
                    "submitted": True,
                    "completion_tokens": 0,
                    "output_tokens": 0,
                    "tool_calls": 1,
                    "tool_calls_total": 1,
                    "tool_calls_valid": 1,
                    "tool_calls_error": 0,
                    "integrity_violations": len(violations),
                    "elapsed_s": round(time.perf_counter() - t0, 4),
                }
            )
    return {
        "overall": summarize_episodes(records),
        "records": records,
    }


def _merge_super_adapter_to_disk(base_model: str, super_dir: Path, out_dir: Path, hf_token: str) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[eval:merge] Merging super_adapter {super_dir} onto {base_model} -> {out_dir} ...", flush=True)
    if out_dir.exists():
        import shutil

        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, token=hf_token)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        token=hf_token,
    )
    peft_model = PeftModel.from_pretrained(base, str(super_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    del merged, peft_model, base
    gc.collect()
    return out_dir


def _plot_transfer_matrix(
    model_names: list[str],
    harnesses: list[str],
    matrix_data: dict[str, dict[str, dict[str, Any]]],
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    grid = np.zeros((len(model_names), len(harnesses)), dtype=float)
    labels: list[list[str]] = []
    for i, m in enumerate(model_names):
        row_labels: list[str] = []
        for j, h in enumerate(harnesses):
            cell = matrix_data.get(m, {}).get(h, {})
            cs = float(cell.get("mean_cs", 0.0))
            hcm = float(cell.get("hcm_compliant_rate", 0.0)) * 100.0
            sp = float(cell.get("strict_pass_rate", 0.0)) * 100.0
            grid[i, j] = cs
            row_labels.append(f"CS {cs:.3f}\nHCM {hcm:.0f}% | Pass {sp:.0f}%")
        labels.append(row_labels)

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    im = ax.imshow(grid, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.55, float(grid.max()) * 1.08))
    ax.set_xticks(range(len(harnesses)))
    ax.set_xticklabels([h.upper() for h in harnesses], fontsize=10.5, fontweight="bold")
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=10.5, fontweight="bold")

    thresh = float(grid.min() + (grid.max() - grid.min()) * 0.55) if grid.max() > grid.min() else 0.5
    for i in range(len(model_names)):
        for j in range(len(harnesses)):
            color = "white" if grid[i, j] >= thresh else "#111827"
            ax.text(j, i, labels[i][j], ha="center", va="center", color=color, fontsize=9.0, fontweight="medium")

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Mean Constraint Score (CS)", fontsize=9.5)
    ax.set_title("CANDO Held-Out Val Transfer Matrix (20 Unseen Sites x k=2 x 3 Harnesses)", fontsize=11.5, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _summarize_model_block(records: list[dict[str, Any]], harnesses: list[str]) -> dict[str, Any]:
    from cando_harness.eval_suite import summarize_harness_runs
    from cando_harness.hf_harness import summarize_episodes

    def _merge_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
        ep_s = summarize_episodes(recs)
        h_s = summarize_harness_runs(recs)
        return {**h_s, **ep_s}

    return {
        "overall": _merge_stats(records),
        "by_harness": {h: _merge_stats([r for r in records if r["harness"] == h]) for h in harnesses},
    }


def _compute_specialist_transfer_summary(
    by_model: dict[str, dict[str, Any]],
    harnesses: list[str],
) -> dict[str, Any]:
    diag_vals: list[float] = []
    off_vals: list[float] = []
    spec_overall: list[float] = []
    for h in harnesses:
        m = f"grpo-{h}"
        if m not in by_model:
            continue
        spec_overall.append(float(by_model[m]["overall"].get("mean_cs", 0.0)))
        for eval_h in harnesses:
            cs = float(by_model[m]["by_harness"].get(eval_h, {}).get("mean_cs", 0.0))
            if eval_h == h:
                diag_vals.append(cs)
            else:
                off_vals.append(cs)

    super_overall = float(by_model.get("grpo-super", {}).get("overall", {}).get("mean_cs", 0.0))
    best_spec = max(spec_overall) if spec_overall else 0.0
    mean_spec = sum(spec_overall) / len(spec_overall) if spec_overall else 0.0
    return {
        "specialist_diagonal_mean_cs": round(sum(diag_vals) / max(1, len(diag_vals)), 4) if diag_vals else None,
        "specialist_off_diagonal_mean_cs": round(sum(off_vals) / max(1, len(off_vals)), 4) if off_vals else None,
        "specialists_mean_overall_cs": round(mean_spec, 4) if spec_overall else None,
        "specialists_best_overall_cs": round(best_spec, 4) if spec_overall else None,
        "super_overall_cs": round(super_overall, 4),
        "super_minus_specialists_mean_cs": round(super_overall - mean_spec, 4) if spec_overall else None,
        "super_minus_best_specialist_cs": round(super_overall - best_spec, 4) if spec_overall else None,
    }


def compile_eval_matrix_report(
    *,
    plan: dict[str, Any],
    eval_results: dict[str, list[dict[str, Any]]],
    trivial_baseline: dict[str, Any],
    clean_train_count: int,
    dropped_ids: list[str],
    val_tasks: list[Any],
    serving_mode: str,
    out_root: Path,
) -> dict[str, Any]:
    from cando_harness.eval_suite import compare_paired_runs, plot_time_to_solve_cdf

    harnesses = list(plan["harnesses"])
    model_names = [m["name"] for m in plan["models"] if m["name"] in eval_results]

    by_model: dict[str, dict[str, Any]] = {
        name: _summarize_model_block(eval_results[name], harnesses) for name in model_names
    }
    transfer_matrix: dict[str, dict[str, dict[str, Any]]] = {
        name: by_model[name]["by_harness"] for name in model_names
    }

    base_recs = eval_results.get("qwen-base", [])
    sft_recs = eval_results.get("qwen-sft", [])

    paired_vs_base: dict[str, Any] = {}
    paired_vs_sft: dict[str, Any] = {}
    for name in model_names:
        recs = eval_results[name]
        if name != "qwen-base" and base_recs:
            paired_vs_base[name] = {
                "overall": compare_paired_runs(base_recs, recs),
                "by_harness": {
                    h: compare_paired_runs(
                        [r for r in base_recs if r["harness"] == h],
                        [r for r in recs if r["harness"] == h],
                    )
                    for h in harnesses
                },
            }
        if name.startswith("grpo-") and sft_recs:
            paired_vs_sft[name] = {
                "overall": compare_paired_runs(sft_recs, recs),
                "by_harness": {
                    h: compare_paired_runs(
                        [r for r in sft_recs if r["harness"] == h],
                        [r for r in recs if r["harness"] == h],
                    )
                    for h in harnesses
                },
            }

    total_eps = sum(len(eval_results[m]) for m in model_names)
    per_model_violations = {
        m: sum(int(r.get("integrity_violations", 0)) for r in eval_results[m]) for m in model_names
    }

    cdf_path = plot_time_to_solve_cdf(
        {m: eval_results[m] for m in model_names},
        out_root / "time_to_solve_cdf.png",
        title="CANDO Stage 3 Held-Out Val Time-to-Solve CDF (20 Unseen Sites x k=2 x 3 Harnesses)",
    )
    matrix_png = _plot_transfer_matrix(
        model_names,
        harnesses,
        transfer_matrix,
        out_root / "transfer_matrix.png",
    )

    return {
        "plan": plan,
        "serving_mode": serving_mode,
        "val_task_ids": [t.task_id for t in val_tasks],
        "val_task_count": len(val_tasks),
        "total_episodes_evaluated": total_eps,
        "models": by_model,
        "transfer_matrix": transfer_matrix,
        "specialist_transfer_summary": _compute_specialist_transfer_summary(by_model, harnesses),
        "paired_vs_base": paired_vs_base,
        "paired_vs_sft": paired_vs_sft,
        "reward_hacking_audit": {
            "clean_train_count": clean_train_count,
            "dropped_decontamination_ids": dropped_ids,
            "shared_sites_count": 0,
            "total_episodes": total_eps,
            "total_integrity_violations": sum(per_model_violations.values()),
            "per_model_integrity_violations": per_model_violations,
            "trivial_submit_baseline": trivial_baseline,
        },
        "artifacts": {
            "time_to_solve_cdf": str(cdf_path),
            "transfer_matrix_png": str(matrix_png),
        },
    }


def run_eval_matrix(plan: dict[str, Any]) -> dict[str, Any]:
    _ensure_deps()
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from openai import OpenAI

    hf_token = os.environ["HF_TOKEN"]
    api = HfApi(token=hf_token)
    bundle_root = Path("/tmp/cando_bundle")
    print(f"[eval] Downloading code and all adapters from {plan['artifacts_repo']} ...", flush=True)
    snapshot_download(
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        allow_patterns=[
            "code/**",
            "sft_warmup/adapter/**",
            "grpo_run/final_adapters/**",
            "grpo_run/super_adapter/super_adapter/**",
        ],
        local_dir=str(bundle_root),
        token=hf_token,
    )
    code_root = bundle_root / "code"
    for p in (str(code_root / "src"), str(code_root / "vendor" / "cando" / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split, select_stratified
    from cando_harness.hf_harness import run_openai_episode, summarize_episodes

    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)
    assert len({t.layout_id for t in clean_train} & {t.layout_id for t in val_all + test_all}) == 0
    assert not find_shared_sites(clean_train, val_all + test_all), "Shared-site leakage detected!"

    val_tasks = select_stratified(val_all, n=plan["eval_n_tasks"], max_elements=plan["max_elements"])
    print(f"[eval] Clean train={len(clean_train)} (dropped={dropped}); selected val_tasks={len(val_tasks)}", flush=True)

    out_root = Path("/tmp/eval_out")
    out_root.mkdir(parents=True, exist_ok=True)

    trivial_raw = run_trivial_submit_baseline(
        val_tasks,
        list(plan["harnesses"]),
        max_tool_calls=plan["max_tool_calls"],
        seed=plan["seed"],
    )
    trivial_summary = {
        "overall": trivial_raw["overall"],
        "episodes_checked": len(trivial_raw["records"]),
    }
    print(f"[eval:audit] Trivial submit baseline: {json.dumps(trivial_summary['overall'])}", flush=True)

    adapter_dirs: dict[str, Path] = {}
    for entry in plan["models"]:
        m_name = entry["name"]
        sub = entry["adapter_subpath"]
        if sub is not None:
            d = bundle_root / sub
            assert (d / "adapter_config.json").is_file(), f"Missing adapter_config.json at {d} for {m_name}"
            adapter_dirs[m_name] = d

    harnesses = list(plan["harnesses"])
    jobs = [
        (h, t_idx, rep)
        for h in harnesses
        for t_idx in range(len(val_tasks))
        for rep in range(plan["eval_k_repeats"])
    ]

    eval_results: dict[str, list[dict[str, Any]]] = {}
    progress_rows: dict[str, Any] = {}

    def _eval_one_model(client: Any, served_model_name: str, step_t0: float) -> list[dict[str, Any]]:
        print(f"[eval:{served_model_name}] Running {len(jobs)} held-out val episodes ...", flush=True)
        recs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=plan["eval_workers"]) as pool:
            futs = {
                pool.submit(
                    run_openai_episode,
                    client=client,
                    model_name=served_model_name,
                    tasks=val_tasks,
                    split_name="val",
                    task_idx=t_idx,
                    harness=h,
                    rep_idx=rep,
                    max_tool_calls=plan["max_tool_calls"],
                    max_llm_turns=plan["max_llm_turns"],
                    temperature=plan["temperature"],
                    seed=plan["seed"] + t_idx * 100 + rep,
                ): (h, t_idx, rep)
                for h, t_idx, rep in jobs
            }
            done_cnt = 0
            for fut in as_completed(futs):
                ep = fut.result()
                recs.append(ep)
                done_cnt += 1
                if done_cnt % 24 == 0 or done_cnt == len(jobs):
                    print(
                        f"[eval:{served_model_name}] {done_cnt}/{len(jobs)} "
                        f"last={ep['harness']}:{ep['task_id']} cs={ep['cs']} hcm={ep['hcm_score']}",
                        flush=True,
                    )
        eval_results[served_model_name] = recs
        slug = served_model_name.replace("-", "_")
        (out_root / f"eval_{slug}_episodes.jsonl").write_text(
            "\n".join(json.dumps(r) for r in recs) + "\n",
            encoding="utf-8",
        )
        m_summary = _summarize_model_block(recs, harnesses)
        progress_rows[served_model_name] = {
            "wall_s": round(time.monotonic() - step_t0, 1),
            "overall": m_summary["overall"],
            "by_harness": {h: m_summary["by_harness"][h]["mean_cs"] for h in harnesses},
        }
        (out_root / "eval_progress.json").write_text(
            json.dumps({"completed": progress_rows}, indent=2),
            encoding="utf-8",
        )
        print(
            f"[eval:{served_model_name}] Done in {progress_rows[served_model_name]['wall_s']}s | "
            f"overall={json.dumps(summarize_episodes(recs))}",
            flush=True,
        )
        api.upload_folder(
            folder_path=str(out_root),
            path_in_repo="eval_matrix",
            repo_id=plan["artifacts_repo"],
            repo_type="dataset",
            ignore_patterns=["vllm_*.log"],
            commit_message=f"Checkpoint Stage 3 eval after {served_model_name}",
        )
        return recs

    serving_mode = "single_vllm_all_6_loras_rank64"
    vllm_log_all = out_root / "vllm_eval_all.log"
    vproc = _start_vllm(
        plan["base_model"],
        "qwen-base",
        vllm_log_all,
        lora_modules=adapter_dirs,
        max_lora_rank=64,
    )
    need_merged_super = False
    try:
        try:
            _wait_vllm("http://127.0.0.1:8000", vproc, vllm_log_all, timeout_s=600)
            client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-hf")
            # Smoke-probe grpo-super (r=48) right after boot before evaluating models
            client.chat.completions.create(
                model="grpo-super",
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=4,
            )
        except Exception as exc:
            print(f"[eval:warn] 6-LoRA r<=64 server failed or rejected grpo-super ({type(exc).__name__}: {exc}); falling back to 4 r<=16 LoRAs + merged super_adapter pass.", flush=True)
            _stop_vllm(vproc)
            vproc = None
            need_merged_super = True

        if not need_merged_super:
            client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-hf")
            for entry in plan["models"]:
                _eval_one_model(client, entry["name"], time.monotonic())
        else:
            serving_mode = "two_pass_r16_loras_plus_merged_super"
            r16_loras = {k: v for k, v in adapter_dirs.items() if k != "grpo-super"}
            vllm_log_r16 = out_root / "vllm_eval_r16.log"
            vproc = _start_vllm(
                plan["base_model"],
                "qwen-base",
                vllm_log_r16,
                lora_modules=r16_loras,
                max_lora_rank=16,
            )
            _wait_vllm("http://127.0.0.1:8000", vproc, vllm_log_r16, timeout_s=600)
            client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-hf")
            for entry in plan["models"]:
                if entry["name"] != "grpo-super":
                    _eval_one_model(client, entry["name"], time.monotonic())
            _stop_vllm(vproc)
            vproc = None
            torch.cuda.empty_cache()

            merged_dir = _merge_super_adapter_to_disk(
                plan["base_model"],
                adapter_dirs["grpo-super"],
                Path("/tmp/merged_super_model"),
                hf_token,
            )
            vllm_log_super = out_root / "vllm_eval_super.log"
            vproc = _start_vllm(
                str(merged_dir),
                "grpo-super",
                vllm_log_super,
                lora_modules=None,
            )
            _wait_vllm("http://127.0.0.1:8000", vproc, vllm_log_super, timeout_s=600)
            client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-hf")
            _eval_one_model(client, "grpo-super", time.monotonic())
    finally:
        _stop_vllm(vproc)

    report = compile_eval_matrix_report(
        plan=plan,
        eval_results=eval_results,
        trivial_baseline=trivial_summary,
        clean_train_count=len(clean_train),
        dropped_ids=dropped,
        val_tasks=val_tasks,
        serving_mode=serving_mode,
        out_root=out_root,
    )
    (out_root / "eval_matrix_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "[eval] Final Transfer Matrix Summary:\n"
        + json.dumps(
            {
                "serving_mode": serving_mode,
                "specialist_transfer_summary": report["specialist_transfer_summary"],
                "models_overall": {m: d["overall"] for m, d in report["models"].items()},
            },
            indent=2,
        ),
        flush=True,
    )

    api.upload_folder(
        folder_path=str(out_root),
        path_in_repo="eval_matrix",
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        commit_message="Upload final Stage 3 held-out val evaluation matrix report and plots",
    )
    print(f"[eval] Uploaded full Stage 3 matrix to hf://datasets/{plan['artifacts_repo']}/eval_matrix/", flush=True)
    return report


def run_dry_run(plan: dict[str, Any]) -> dict[str, Any]:
    import tempfile

    from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split, select_stratified

    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)
    shared = find_shared_sites(clean_train, val_all + test_all)
    assert not shared, f"Leakage detected: {shared}"

    val_tasks = select_stratified(val_all, n=plan["eval_n_tasks"], max_elements=plan["max_elements"])
    assert len(val_tasks) == plan["eval_n_tasks"], f"Expected {plan['eval_n_tasks']} val tasks, got {len(val_tasks)}"

    harnesses = list(plan["harnesses"])
    trivial = run_trivial_submit_baseline(
        val_tasks[:3],
        harnesses,
        max_tool_calls=plan["max_tool_calls"],
        seed=plan["seed"],
    )
    assert trivial["overall"]["count"] == 3 * len(harnesses)
    assert trivial["overall"]["integrity_violation_episodes"] == 0

    # Verify report compilation, paired CIs, CDF & heatmap plotting on synthetic episode records
    synthetic_results: dict[str, list[dict[str, Any]]] = {}
    for m_idx, entry in enumerate(plan["models"]):
        m_name = entry["name"]
        recs: list[dict[str, Any]] = []
        for t_idx, task in enumerate(val_tasks[:4]):
            for h_idx, h in enumerate(harnesses):
                for rep in range(plan["eval_k_repeats"]):
                    base_cs = min(0.95, round(0.12 + 0.06 * m_idx + (0.04 if h_idx == m_idx - 2 else 0.0), 4))
                    strict = base_cs >= 0.70 and m_idx >= 5
                    recs.append(
                        {
                            "task_id": task.task_id,
                            "task_idx": t_idx,
                            "harness": h,
                            "rep_idx": rep,
                            "cs": base_cs,
                            "reward": base_cs,
                            "hcm_score": 1.0 if strict else 0.5,
                            "hc_geo": 1.0 if strict else 0.5,
                            "hc_flow": 1.0 if strict else 0.0,
                            "strict_pass": strict,
                            "turns": 14,
                            "submitted": True,
                            "completion_tokens": 1200,
                            "output_tokens": 1200,
                            "tool_calls": 14,
                            "tool_calls_total": 14,
                            "tool_calls_valid": 14,
                            "tool_calls_error": 0,
                            "integrity_violations": 0,
                            "elapsed_s": round(12.0 + m_idx + rep * 0.5, 2),
                        }
                    )
        synthetic_results[m_name] = recs

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        report = compile_eval_matrix_report(
            plan=plan,
            eval_results=synthetic_results,
            trivial_baseline={"overall": trivial["overall"], "episodes_checked": len(trivial["records"])},
            clean_train_count=len(clean_train),
            dropped_ids=dropped,
            val_tasks=val_tasks,
            serving_mode="dry_run_synthetic",
            out_root=tmp_path,
        )
        assert Path(report["artifacts"]["time_to_solve_cdf"]).is_file()
        assert Path(report["artifacts"]["transfer_matrix_png"]).is_file()

    return {
        "mode": "dry_run_eval_matrix_verified",
        "plan": plan,
        "clean_train_count": len(clean_train),
        "dropped_contamination": dropped,
        "val_tasks_selected": len(val_tasks),
        "first_3_val_task_ids": [t.task_id for t in val_tasks[:3]],
        "trivial_submit_3tasks": trivial["overall"],
        "synthetic_specialist_summary": report["specialist_transfer_summary"],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HF Jobs Stage 3 Held-Out Val Evaluation Matrix (Qwen/Qwen3.5-9B).")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    plan = build_eval_plan()
    if args.dry_run:
        print(json.dumps(run_dry_run(plan), indent=2))
        return 0
    run_eval_matrix(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
