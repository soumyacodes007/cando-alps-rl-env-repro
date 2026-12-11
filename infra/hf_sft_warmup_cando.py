"""HF Jobs Stage 1: Decontaminated Train-Only Spatial + Self-Repair SFT Warmup for Qwen/Qwen3.5-9B.

Workflow on `a100-large`:
  1. Download clean code bundle from `debojyotidm/cando-rl-artifacts`.
  2. Assert 0% train/val/test contamination via `filter_decontaminated` + `find_shared_sites`.
  3. Generate verified multi-turn SFT trajectories (`CS >= 0.70, HCM == 1.0`) across
     `hermes`, `pi`, and `opencode` using clean train ground-truth targets + perturbed-placement
     self-repair trajectories executed live inside `ALPSBenchEnvironment`.
  4. Fine-tune `Qwen/Qwen3.5-9B` LoRA (`r=16`, bf16) with exact assistant-only loss masking.
  5. Immediately upload `/tmp/sft_out/adapter` + train stats to `debojyotidm/cando-rl-artifacts/sft_warmup/`.
  6. Serve `vllm` (`qwen-base` + `--lora-modules qwen-sft=...`) and run paired held-out `val`
     evaluation (`10` stratified val tasks x `k=2` x `3` harnesses = `60` Base + `60` SFT episodes).

Local dry-run ($0):
    python infra/hf_sft_warmup_cando.py --dry-run
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import random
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


def build_sft_plan() -> dict[str, Any]:
    return {
        "artifacts_repo": os.environ.get("ARTIFACTS_REPO", "debojyotidm/cando-rl-artifacts"),
        "base_model": os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-9B"),
        "max_episodes": int(os.environ.get("MAX_EPISODES", "360")),
        "min_cs": float(os.environ.get("MIN_CS", "0.70")),
        "max_elements": int(os.environ.get("MAX_ELEMENTS", "24")),
        "max_tool_calls": int(os.environ.get("MAX_TOOL_CALLS", "28")),
        "max_llm_turns": int(os.environ.get("MAX_LLM_TURNS", "10")),
        "lora_rank": int(os.environ.get("LORA_RANK", "16")),
        "lora_alpha": int(os.environ.get("LORA_ALPHA", "32")),
        "lora_dropout": float(os.environ.get("LORA_DROPOUT", "0.05")),
        "epochs": int(os.environ.get("EPOCHS", "2")),
        "lr": float(os.environ.get("LR", "1.5e-4")),
        "grad_accum": int(os.environ.get("GRAD_ACCUM", "8")),
        "max_seq_len": int(os.environ.get("MAX_SEQ_LEN", "6144")),
        "eval_n_tasks": int(os.environ.get("EVAL_N_TASKS", "10")),
        "eval_k_repeats": int(os.environ.get("EVAL_K_REPEATS", "2")),
        "eval_workers": int(os.environ.get("EVAL_WORKERS", "10")),
        "gen_workers": int(os.environ.get("GEN_WORKERS", str(min(12, max(4, os.cpu_count() or 4))))),
        "seed": int(os.environ.get("SEED", "42")),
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
    ]
    missing = []
    for mod, pkg in req:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[sft] Installing missing packages: {missing}", flush=True)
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
                    print("[sft] vLLM /health OK", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        if time.monotonic() - last_print > 25:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-3:] if log_path.is_file() else []
            print(f"[sft] Waiting for vLLM... {lines}", flush=True)
            last_print = time.monotonic()
        time.sleep(3.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
    raise TimeoutError(f"vLLM failed /health within {timeout_s}s.\n{tail}")


def _mask_assistant_chatml(
    input_ids: list[int],
    tokenizer: Any,
) -> list[int]:
    """Compute assistant-only labels (`-100` on system/user/tool prompt tokens).

    Scans for `<|im_start|>` followed by `"assistant"` header (up through the newline),
    marking assistant tokens up through `<|im_end|>` (inclusive) as trainable.
    """
    im_start_ids = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_start_ids) != 1 or len(im_end_ids) != 1:
        raise ValueError(f"Expected single special token IDs for im_start/im_end, got {im_start_ids}, {im_end_ids}")
    im_start = im_start_ids[0]
    im_end = im_end_ids[0]

    labels = [-100] * len(input_ids)
    i = 0
    n = len(input_ids)
    while i < n:
        if input_ids[i] == im_start:
            header_slice = input_ids[i + 1 : min(n, i + 6)]
            header_text = tokenizer.decode(header_slice, skip_special_tokens=False)
            if header_text.startswith("assistant"):
                # Skip tokens belonging to `assistant\n` header
                j = i + 1
                seen_nl = False
                while j < n:
                    tok_txt = tokenizer.decode([input_ids[j]], skip_special_tokens=False)
                    j += 1
                    if "\n" in tok_txt:
                        seen_nl = True
                        break
                if not seen_nl:
                    j = min(n, i + 2)
                while j < n:
                    labels[j] = input_ids[j]
                    if input_ids[j] == im_end:
                        j += 1
                        break
                    j += 1
                i = j
                continue
        i += 1
    return labels


def _render_and_tokenize_episode(
    ep: dict[str, Any],
    tokenizer: Any,
    *,
    use_json_string_args: bool,
    max_seq_len: int,
) -> tuple[list[int], list[int], str]:
    from cando_harness.hf_harness import ALPS_OPENAI_TOOLS, messages_with_json_string_args

    msgs = messages_with_json_string_args(ep["messages"]) if use_json_string_args else ep["messages"]
    kwargs: dict[str, Any] = {
        "tools": ALPS_OPENAI_TOOLS,
        "tokenize": False,
        "add_generation_prompt": False,
    }
    try:
        rendered = tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(msgs, **kwargs)

    enc = tokenizer(rendered, truncation=True, max_length=max_seq_len, add_special_tokens=False)
    input_ids = list(enc["input_ids"])
    labels = _mask_assistant_chatml(input_ids, tokenizer)
    return input_ids, labels, rendered


def _detect_template_arg_mode(ep: dict[str, Any], tokenizer: Any, max_seq_len: int) -> tuple[bool, str]:
    """Try dict tool arguments first (OpenEnv Qwen3.5 standard), falling back to JSON strings if needed."""
    for use_str in (False, True):
        try:
            ids, labels, rendered = _render_and_tokenize_episode(
                ep, tokenizer, use_json_string_args=use_str, max_seq_len=max_seq_len
            )
            trainable = sum(1 for x in labels if x != -100)
            if trainable > 0:
                print(
                    f"[sft] Template arg mode: {'json_str' if use_str else 'dict'} "
                    f"(len={len(ids)}, trainable={trainable}, frac={trainable / max(1, len(ids)):.3f})",
                    flush=True,
                )
                return use_str, rendered
        except Exception as exc:
            print(f"[sft] Template test (use_str={use_str}) raised {type(exc).__name__}: {exc}", flush=True)
    raise RuntimeError("Neither dict nor JSON-string tool arguments produced valid assistant tokens")


def _build_tokenized_dataset(
    episodes: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
) -> dict[str, Any]:
    use_str, sample_rendered = _detect_template_arg_mode(episodes[0], tokenizer, max_seq_len=max_seq_len)
    print(f"[sft] Rendered preview (first 900 chars):\n{sample_rendered[:900]}\n---", flush=True)

    rows: list[tuple[list[int], list[int]]] = []
    skipped_zero = 0
    fracs: list[float] = []
    for ep in episodes:
        ids, labels, _ = _render_and_tokenize_episode(
            ep, tokenizer, use_json_string_args=use_str, max_seq_len=max_seq_len
        )
        trainable = sum(1 for x in labels if x != -100)
        if trainable == 0:
            skipped_zero += 1
            continue
        fracs.append(trainable / max(1, len(ids)))
        rows.append((ids, labels))

    mean_frac = sum(fracs) / max(1, len(fracs))
    print(
        f"[sft] Tokenized {len(rows)}/{len(episodes)} episodes (skipped_zero={skipped_zero}), "
        f"mean_trainable_frac={mean_frac:.3f}, max_len={max(len(r[0]) for r in rows)}",
        flush=True,
    )
    if not (0.05 <= mean_frac <= 0.85):
        raise RuntimeError(f"Suspicious trainable token fraction: {mean_frac:.3f} (expected 0.05..0.85)")
    return {
        "rows": rows,
        "use_json_string_args": use_str,
        "skipped_zero": skipped_zero,
        "mean_trainable_frac": round(mean_frac, 4),
    }


def run_sft_and_eval(plan: dict[str, Any]) -> dict[str, Any]:
    _ensure_deps()
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from openai import OpenAI
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ["HF_TOKEN"]
    bundle_root = Path("/tmp/cando_bundle")
    print(f"[sft] Downloading {plan['artifacts_repo']} ...", flush=True)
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

    from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split, select_stratified
    from cando_harness.eval_suite import compare_paired_runs
    from cando_harness.hf_harness import (
        HARNESSES,
        generate_train_sft_episodes,
        run_openai_episode,
        summarize_episodes,
    )

    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)

    # Strict zero-leakage assertions
    held_ids = {t.layout_id for t in val_all + test_all}
    clean_ids = {t.layout_id for t in clean_train}
    assert len(clean_ids & held_ids) == 0, "Layout ID leakage detected!"
    assert not find_shared_sites(clean_train, val_all + test_all), "Shared-site leakage detected!"
    print(f"[sft] Decontaminated clean_train={len(clean_train)} (dropped={len(dropped)})", flush=True)

    out_root = Path("/tmp/sft_out")
    out_root.mkdir(parents=True, exist_ok=True)

    t_gen0 = time.monotonic()
    episodes, ds_stats = generate_train_sft_episodes(
        clean_train,
        max_episodes=plan["max_episodes"],
        harnesses=HARNESSES,
        min_cs=plan["min_cs"],
        max_tool_calls=plan["max_tool_calls"],
        max_elements=plan["max_elements"],
        workers=plan["gen_workers"],
        seed=plan["seed"],
    )
    ds_stats["generation_wall_s"] = round(time.monotonic() - t_gen0, 1)
    ds_stats["dropped_decontamination_ids"] = dropped
    print(f"[sft] Generated episodes stats: {json.dumps(ds_stats)}", flush=True)
    if len(episodes) < 120:
        raise RuntimeError(f"Too few verified SFT episodes generated: {len(episodes)}")

    (out_root / "sft_dataset_stats.json").write_text(json.dumps(ds_stats, indent=2), encoding="utf-8")
    (out_root / "sft_episodes_preview.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes[:6]) + "\n", encoding="utf-8"
    )

    print(f"[sft] Loading tokenizer & base model {plan['base_model']} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(plan["base_model"], token=hf_token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tok_bundle = _build_tokenized_dataset(episodes, tokenizer, max_seq_len=plan["max_seq_len"])
    train_rows = tok_bundle["rows"]

    model = AutoModelForCausalLM.from_pretrained(
        plan["base_model"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=plan["lora_rank"],
        lora_alpha=plan["lora_alpha"],
        lora_dropout=plan["lora_dropout"],
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    epochs = plan["epochs"]
    if len(train_rows) < 240 and epochs < 3:
        epochs = 3
    grad_accum = plan["grad_accum"]
    total_micro_steps = epochs * len(train_rows)
    total_opt_steps = max(1, math.ceil(total_micro_steps / grad_accum))
    warmup_steps = max(2, int(0.08 * total_opt_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=plan["lr"],
        weight_decay=0.01,
    )

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(1, warmup_steps))
        progress = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    rng = random.Random(plan["seed"])
    model.train()
    device = next(model.parameters()).device
    opt_step = 0
    accum_loss = 0.0
    accum_cnt = 0
    loss_log: list[dict[str, Any]] = []
    t_train0 = time.monotonic()

    optimizer.zero_grad(set_to_none=True)
    for ep_idx in range(epochs):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        for step_in_ep, row_idx in enumerate(order, start=1):
            ids, labels = train_rows[row_idx]
            input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
            label_tensor = torch.tensor([labels], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_tensor, labels=label_tensor)
                loss = out.loss / float(grad_accum)
            loss.backward()
            accum_loss += float(out.loss.detach().item())
            accum_cnt += 1

            is_last = ep_idx == epochs - 1 and step_in_ep == len(order)
            if accum_cnt >= grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_step_loss = accum_loss / max(1, accum_cnt)
                accum_loss = 0.0
                accum_cnt = 0
                if opt_step == 1 or opt_step % 10 == 0 or is_last:
                    cur_lr = scheduler.get_last_lr()[0]
                    rec = {
                        "opt_step": opt_step,
                        "total_opt_steps": total_opt_steps,
                        "epoch": ep_idx + 1,
                        "loss": round(mean_step_loss, 4),
                        "lr": round(cur_lr, 8),
                        "elapsed_s": round(time.monotonic() - t_train0, 1),
                    }
                    loss_log.append(rec)
                    print(f"[sft:train] {json.dumps(rec)}", flush=True)

    train_wall_s = round(time.monotonic() - t_train0, 1)
    adapter_dir = out_root / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    train_summary = {
        "base_model": plan["base_model"],
        "epochs": epochs,
        "episodes_trained": len(train_rows),
        "optimizer_steps": opt_step,
        "final_loss": loss_log[-1]["loss"] if loss_log else None,
        "train_wall_s": train_wall_s,
        "use_json_string_args": tok_bundle["use_json_string_args"],
        "mean_trainable_frac": tok_bundle["mean_trainable_frac"],
        "loss_log": loss_log,
    }
    (out_root / "sft_train_log.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")

    # Free training memory cleanly before launching vLLM eval
    del optimizer, scheduler, model
    gc.collect()
    torch.cuda.empty_cache()

    # Upload adapter immediately so Stage 1 checkpoint is durable before eval runs
    api = HfApi(token=hf_token)
    api.upload_folder(
        folder_path=str(out_root),
        path_in_repo="sft_warmup",
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        commit_message="Upload Stage 1 SFT adapter and training log before paired eval",
    )
    print(f"[sft] Saved & uploaded Stage 1 adapter to hf://datasets/{plan['artifacts_repo']}/sft_warmup/", flush=True)

    # Launch vLLM with base + SFT LoRA for paired held-out val eval
    val_tasks = select_stratified(val_all, n=plan["eval_n_tasks"], max_elements=plan["max_elements"])
    print(f"[sft:eval] Selected {len(val_tasks)} stratified held-out val tasks", flush=True)

    vllm_log = out_root / "vllm_eval.log"
    vllm_cmd = [
        "vllm",
        "serve",
        plan["base_model"],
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
        "qwen-base",
        "--enable-lora",
        "--max-lora-rank",
        str(plan["lora_rank"]),
        "--lora-modules",
        f"qwen-sft={adapter_dir}",
    ]
    print(f"[sft:eval] Starting vLLM (qwen-base + qwen-sft={adapter_dir}) ...", flush=True)
    vfh = vllm_log.open("w", encoding="utf-8")
    vproc = subprocess.Popen(vllm_cmd, stdout=vfh, stderr=subprocess.STDOUT)

    eval_results: dict[str, list[dict[str, Any]]] = {"qwen-base": [], "qwen-sft": []}
    try:
        _wait_vllm("http://127.0.0.1:8000", vproc, vllm_log, timeout_s=600)
        client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-hf")
        jobs = [
            (h, t_idx, rep)
            for h in HARNESSES
            for t_idx in range(len(val_tasks))
            for rep in range(plan["eval_k_repeats"])
        ]
        for served_name in ("qwen-base", "qwen-sft"):
            t_ev0 = time.monotonic()
            print(f"[sft:eval] Running {len(jobs)} held-out val episodes for {served_name} ...", flush=True)
            recs: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=plan["eval_workers"]) as pool:
                futs = {
                    pool.submit(
                        run_openai_episode,
                        client=client,
                        model_name=served_name,
                        tasks=val_tasks,
                        split_name="val",
                        task_idx=t_idx,
                        harness=h,
                        rep_idx=rep,
                        max_tool_calls=plan["max_tool_calls"],
                        max_llm_turns=plan["max_llm_turns"],
                        seed=2026 + t_idx * 100 + rep,
                    ): (h, t_idx, rep)
                    for h, t_idx, rep in jobs
                }
                done_cnt = 0
                for fut in as_completed(futs):
                    ep = fut.result()
                    recs.append(ep)
                    done_cnt += 1
                    if done_cnt % 15 == 0 or done_cnt == len(jobs):
                        print(
                            f"[sft:eval:{served_name}] {done_cnt}/{len(jobs)} "
                            f"last={ep['harness']}:{ep['task_id']} cs={ep['cs']} hcm={ep['hcm_score']}",
                            flush=True,
                        )
            eval_results[served_name] = recs
            slug = served_name.replace("-", "_")
            (out_root / f"eval_{slug}_episodes.jsonl").write_text(
                "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
            )
            print(
                f"[sft:eval:{served_name}] wall={time.monotonic() - t_ev0:.1f}s "
                f"summary={json.dumps(summarize_episodes(recs))}",
                flush=True,
            )
    finally:
        if vproc.poll() is None:
            vproc.terminate()
            try:
                vproc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vproc.kill()
        vfh.close()

    base_recs = eval_results["qwen-base"]
    sft_recs = eval_results["qwen-sft"]
    report = {
        "plan": plan,
        "dataset_stats": ds_stats,
        "train_summary": train_summary,
        "held_out_val": {
            "base": {
                "overall": summarize_episodes(base_recs),
                "by_harness": {h: summarize_episodes([r for r in base_recs if r["harness"] == h]) for h in HARNESSES},
            },
            "sft": {
                "overall": summarize_episodes(sft_recs),
                "by_harness": {h: summarize_episodes([r for r in sft_recs if r["harness"] == h]) for h in HARNESSES},
            },
            "paired_comparison_overall": compare_paired_runs(base_recs, sft_recs),
            "paired_comparison_by_harness": {
                h: compare_paired_runs(
                    [r for r in base_recs if r["harness"] == h],
                    [r for r in sft_recs if r["harness"] == h],
                )
                for h in HARNESSES
            },
        },
    }
    (out_root / "sft_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[sft] Final Stage 1 report:\n" + json.dumps(report["held_out_val"], indent=2), flush=True)

    api.upload_folder(
        folder_path=str(out_root),
        path_in_repo="sft_warmup",
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        commit_message="Upload Stage 1 SFT paired held-out val evaluation report",
    )
    print(f"[sft] Uploaded full Stage 1 report to hf://datasets/{plan['artifacts_repo']}/sft_warmup/", flush=True)
    return report


def run_dry_run(plan: dict[str, Any]) -> dict[str, Any]:
    from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split
    from cando_harness.hf_harness import HARNESSES, generate_train_sft_episodes

    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)
    shared = find_shared_sites(clean_train, val_all + test_all)
    assert not shared, f"Leakage found: {shared}"

    episodes, stats = generate_train_sft_episodes(
        clean_train,
        max_episodes=6,
        harnesses=HARNESSES,
        min_cs=plan["min_cs"],
        max_tool_calls=plan["max_tool_calls"],
        max_elements=plan["max_elements"],
        workers=1,
        seed=plan["seed"],
    )
    assert len(episodes) == 6, f"Expected 6 verified dry-run episodes, got {len(episodes)}"
    assert all(e["cs"] >= plan["min_cs"] and e["hcm_score"] == 1.0 for e in episodes)
    return {
        "mode": "dry_run_sft_verified",
        "plan": plan,
        "dropped_contamination": dropped,
        "stats": stats,
        "sample_episodes": [
            {
                "task_id": e["task_id"],
                "harness": e["harness"],
                "episode_type": e["episode_type"],
                "cs": e["cs"],
                "reward": e["reward"],
                "hcm_score": e["hcm_score"],
                "turns": e["turns"],
                "n_messages": len(e["messages"]),
            }
            for e in episodes
        ],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HF Jobs Stage 1 SFT warmup for Qwen/Qwen3.5-9B on ALPS-Bench.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    plan = build_sft_plan()
    if args.dry_run:
        print(json.dumps(run_dry_run(plan), indent=2))
        return 0
    run_sft_and_eval(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
