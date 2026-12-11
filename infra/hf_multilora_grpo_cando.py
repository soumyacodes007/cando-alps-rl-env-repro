"""HF Jobs Stage 2: Co-Located 3-Harness Multi-LoRA GRPO on 1x H200 (Qwen/Qwen3.5-9B).

Starts from the verified Stage-1 SFT adapter (`sft_warmup/adapter`), launches co-located
`vllm` with `--enable-lora` + live adapter hot-reloading, trains 3 separate harness LoRA
adapters (`hermes`, `pi`, `opencode`) simultaneously on ONE shared frozen `Qwen/Qwen3.5-9B`
backbone + frozen `sft_ref` adapter for KL regularization, and merges the final adapters
into a single PEFT `cat` Super-Adapter (`combination_type="cat"`).

Local dry-run ($0):
    python infra/hf_multilora_grpo_cando.py --dry-run
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import random
import shutil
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


def build_grpo_plan() -> dict[str, Any]:
    return {
        "artifacts_repo": os.environ.get("ARTIFACTS_REPO", "debojyotidm/cando-rl-artifacts"),
        "sft_adapter_subpath": os.environ.get("SFT_ADAPTER_SUBPATH", "sft_warmup/adapter"),
        "base_model": os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-9B"),
        "harnesses": ["hermes", "pi", "opencode"],
        "max_steps": int(os.environ.get("MAX_STEPS", "75")),
        "max_wall_s": int(os.environ.get("MAX_WALL_S", "19200")),
        "groups_per_step": int(os.environ.get("GROUPS_PER_STEP", "2")),
        "k_group": int(os.environ.get("K_GROUP", "6")),
        "max_elements": int(os.environ.get("MAX_ELEMENTS", "24")),
        "max_tool_calls": int(os.environ.get("MAX_TOOL_CALLS", "28")),
        "max_llm_turns": int(os.environ.get("MAX_LLM_TURNS", "10")),
        "max_seq_len": int(os.environ.get("MAX_SEQ_LEN", "5120")),
        "max_lora_rank": int(os.environ.get("MAX_LORA_RANK", "16")),
        "temperature": float(os.environ.get("TEMPERATURE", "0.85")),
        "lr": float(os.environ.get("LR", "1.5e-5")),
        "kl_beta": float(os.environ.get("KL_BETA", "0.02")),
        "adv_clip": float(os.environ.get("ADV_CLIP", "3.0")),
        "grad_clip": float(os.environ.get("GRAD_CLIP", "1.0")),
        "rollout_workers": int(os.environ.get("ROLLOUT_WORKERS", "18")),
        "save_every": int(os.environ.get("SAVE_EVERY", "5")),
        "vllm_gpu_mem": float(os.environ.get("VLLM_GPU_MEM", "0.42")),
        "seed": int(os.environ.get("SEED", "101")),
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
        print(f"[grpo] Installing missing packages: {missing}", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
        except subprocess.CalledProcessError:
            subprocess.check_call(["uv", "pip", "install", "--system", "-q", *missing])


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: int = 30) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-hf"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return int(exc.code), body


def _start_vllm(
    plan: dict[str, Any],
    lora_map: dict[str, Path],
    log_path: Path,
) -> subprocess.Popen[Any]:
    vllm_cmd = [
        "vllm",
        "serve",
        plan["base_model"],
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(plan["vllm_gpu_mem"]),
        "--max-model-len",
        "12288",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--served-model-name",
        "qwen-base",
        "--enable-lora",
        "--max-loras",
        "4",
        "--max-lora-rank",
        str(plan["max_lora_rank"]),
        "--lora-modules",
        *[f"{name}={path}" for name, path in sorted(lora_map.items())],
    ]
    env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
    print(f"[grpo:vllm] Launching with LoRAs={sorted(lora_map.keys())}", flush=True)
    vfh = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=vfh, stderr=subprocess.STDOUT, env=env)
    proc._log_fh = vfh  # type: ignore[attr-defined]
    deadline = time.monotonic() + 600.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3500:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM exited early (code={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
                if resp.status == 200:
                    print("[grpo:vllm] /health OK", flush=True)
                    return proc
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(3.0)
    raise TimeoutError("vLLM failed /health within 600s")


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


def _resolve_saved_adapter_dir(save_root: Path, adapter_name: str) -> Path:
    sub = save_root / adapter_name
    if (sub / "adapter_config.json").is_file():
        return sub
    if (save_root / "adapter_config.json").is_file():
        return save_root
    raise FileNotFoundError(f"Missing adapter_config.json under {save_root} for {adapter_name}")


def _mask_assistant_chatml(input_ids: list[int], tokenizer: Any) -> list[int]:
    im_start_ids = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_start_ids) != 1 or len(im_end_ids) != 1:
        raise ValueError(f"Unexpected special token lengths: {im_start_ids}, {im_end_ids}")
    im_start, im_end = im_start_ids[0], im_end_ids[0]

    labels = [-100] * len(input_ids)
    i = 0
    n = len(input_ids)
    while i < n:
        if input_ids[i] == im_start:
            header = tokenizer.decode(input_ids[i + 1 : min(n, i + 6)], skip_special_tokens=False)
            if header.startswith("assistant"):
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


def _render_and_mask_episode(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    tools: list[dict[str, Any]],
    *,
    use_json_string_args: bool,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    from cando_harness.hf_harness import messages_with_dict_args, messages_with_json_string_args

    msgs = (
        messages_with_json_string_args(messages_with_dict_args(messages))
        if use_json_string_args
        else messages_with_dict_args(messages)
    )
    kwargs: dict[str, Any] = {"tools": tools, "tokenize": False, "add_generation_prompt": False}
    try:
        rendered = tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(msgs, **kwargs)
    enc = tokenizer(rendered, truncation=True, max_length=max_seq_len, add_special_tokens=False)
    ids = list(enc["input_ids"])
    labels = _mask_assistant_chatml(ids, tokenizer)
    return ids, labels


def _detect_arg_mode(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    tools: list[dict[str, Any]],
    max_seq_len: int,
) -> bool:
    errors: list[str] = []
    for use_str in (False, True):
        try:
            _, labels = _render_and_mask_episode(
                messages, tokenizer, tools, use_json_string_args=use_str, max_seq_len=max_seq_len
            )
            if any(x != -100 for x in labels):
                print(f"[grpo] Chat template tool-arg mode: {'json_str' if use_str else 'dict'}", flush=True)
                return use_str
        except Exception as exc:
            errors.append(f"use_str={use_str}:{type(exc).__name__}:{exc}")
    raise RuntimeError(f"Chat template failed for both dict and json_str tool arguments: {errors}")


def _extract_lora_np_dict(adapter_dir: Path) -> dict[str, tuple[Any, Any]]:
    from safetensors.torch import load_file

    st_path = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(str(st_path), device="cpu")
    grouped: dict[str, dict[str, Any]] = {}
    for key, val in tensors.items():
        if ".lora_A." in key:
            mod = key.split(".lora_A.", 1)[0]
            grouped.setdefault(mod, {})["A"] = val.float().numpy()
        elif ".lora_B." in key:
            mod = key.split(".lora_B.", 1)[0]
            grouped.setdefault(mod, {})["B"] = val.float().numpy()
    return {m: (d["A"], d["B"]) for m, d in grouped.items() if "A" in d and "B" in d}


def run_grpo(plan: dict[str, Any]) -> dict[str, Any]:
    _ensure_deps()
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, snapshot_download
    from openai import OpenAI
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ["HF_TOKEN"]
    api = HfApi(token=hf_token)
    bundle_root = Path("/tmp/cando_bundle")
    sft_sub = plan["sft_adapter_subpath"].strip("/")
    print(f"[grpo] Downloading code/** and {sft_sub}/** from {plan['artifacts_repo']} ...", flush=True)
    snapshot_download(
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        allow_patterns=["code/**", f"{sft_sub}/**"],
        local_dir=str(bundle_root),
        token=hf_token,
    )
    code_root = bundle_root / "code"
    for p in (str(code_root / "src"), str(code_root / "vendor" / "cando" / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    sft_adapter_src = bundle_root / sft_sub
    assert (sft_adapter_src / "adapter_config.json").is_file(), f"Missing Stage-1 SFT adapter at {sft_adapter_src}"

    from cando_harness.capture import compute_grpo_advantages
    from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split
    from cando_harness.hf_harness import ALPS_OPENAI_TOOLS, run_openai_episode
    from cando_harness.super_adapter import (
        compute_orthogonality_matrix,
        merge_peft_directories_if_available,
    )

    raw_train = load_split("train")
    val_all = load_split("val")
    test_all = load_split("test")
    clean_train, dropped = filter_decontaminated(raw_train, val_all + test_all)
    assert not find_shared_sites(clean_train, val_all + test_all), "Contamination detected!"
    train_pool = [t for t in clean_train if t.num_elements <= plan["max_elements"]]
    rng = random.Random(plan["seed"])
    rng.shuffle(train_pool)
    print(f"[grpo] Clean train_pool={len(train_pool)} (max_elements={plan['max_elements']}, dropped={len(dropped)})", flush=True)

    out_root = Path("/tmp/grpo_out")
    live_root = Path("/tmp/live_adapters")
    out_root.mkdir(parents=True, exist_ok=True)
    live_root.mkdir(parents=True, exist_ok=True)

    harnesses = list(plan["harnesses"])
    served_lora_names: dict[str, str] = {}
    served_lora_dirs: dict[str, Path] = {}
    for h in harnesses:
        name = f"{h}_s000"
        d = live_root / name
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(sft_adapter_src, d)
        served_lora_names[h] = name
        served_lora_dirs[h] = d

    vllm_log = out_root / "vllm_grpo.log"
    vllm_proc = _start_vllm(plan, {served_lora_names[h]: served_lora_dirs[h] for h in harnesses}, vllm_log)
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-hf")

    tokenizer = AutoTokenizer.from_pretrained(plan["base_model"], token=hf_token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[grpo] Loading shared trainer model {plan['base_model']} ...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        plan["base_model"],
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        token=hf_token,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    peft_model = PeftModel.from_pretrained(base_model, str(sft_adapter_src), adapter_name=harnesses[0], is_trainable=True)
    for h in harnesses[1:]:
        peft_model.load_adapter(str(sft_adapter_src), adapter_name=h, is_trainable=True)
    peft_model.load_adapter(str(sft_adapter_src), adapter_name="sft_ref", is_trainable=False)

    optimizers: dict[str, torch.optim.AdamW] = {}
    for h in harnesses:
        peft_model.set_adapter(h)
        h_params = [p for p in peft_model.parameters() if p.requires_grad]
        optimizers[h] = torch.optim.AdamW(h_params, lr=plan["lr"], weight_decay=0.01)
    # Explicitly freeze sft_ref weights
    for n, p in peft_model.named_parameters():
        if ".sft_ref." in n:
            p.requires_grad_(False)

    device = next(peft_model.parameters()).device
    use_json_str_mode: bool | None = None
    hot_reload_works: bool | None = None
    metrics_path = out_root / "grpo_metrics.jsonl"

    t_start = time.monotonic()
    cursor = 0
    steps_completed = 0
    step_summaries: list[dict[str, Any]] = []

    def _sync_adapter(h: str, step: int, new_dir: Path) -> None:
        nonlocal vllm_proc, hot_reload_works
        old_name = served_lora_names[h]
        new_name = f"{h}_s{step:03d}"
        if hot_reload_works is not False:
            code_l, body_l = _http_post_json(
                "http://127.0.0.1:8000/v1/load_lora_adapter",
                {"lora_name": new_name, "lora_path": str(new_dir)},
            )
            if 200 <= code_l < 300:
                _http_post_json("http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": old_name})
                served_lora_names[h] = new_name
                served_lora_dirs[h] = new_dir
                hot_reload_works = True
                return
            print(f"[grpo:vllm] Runtime load_lora_adapter unsupported ({code_l}: {body_l[:200]}); switching to clean restart.", flush=True)
            hot_reload_works = False

        served_lora_names[h] = new_name
        served_lora_dirs[h] = new_dir
        _stop_vllm(vllm_proc)
        vllm_proc = _start_vllm(plan, {served_lora_names[k]: served_lora_dirs[k] for k in harnesses}, vllm_log)

    try:
        for step in range(1, plan["max_steps"] + 1):
            if time.monotonic() - t_start >= plan["max_wall_s"]:
                print(f"[grpo] Reached max_wall_s={plan['max_wall_s']}s at step={step - 1}; finalizing.", flush=True)
                break

            t_step0 = time.monotonic()
            # 1. Sample rollouts for all 3 harnesses in parallel against current live vLLM adapters
            task_indices = [((cursor + g) % len(train_pool)) for g in range(plan["groups_per_step"])]
            cursor += plan["groups_per_step"]

            rollout_jobs = [
                (h, t_idx, rep)
                for h in harnesses
                for t_idx in task_indices
                for rep in range(plan["k_group"])
            ]
            grouped_eps: dict[tuple[str, int], list[dict[str, Any]]] = {(h, t_idx): [] for h in harnesses for t_idx in task_indices}
            with ThreadPoolExecutor(max_workers=plan["rollout_workers"]) as pool:
                futs = {
                    pool.submit(
                        run_openai_episode,
                        client=client,
                        model_name=served_lora_names[h],
                        tasks=train_pool,
                        split_name="train",
                        task_idx=t_idx,
                        harness=h,
                        rep_idx=rep,
                        max_tool_calls=plan["max_tool_calls"],
                        max_llm_turns=plan["max_llm_turns"],
                        temperature=plan["temperature"],
                        seed=plan["seed"] + step * 1000 + t_idx * 31 + rep,
                        return_messages=True,
                    ): (h, t_idx, rep)
                    for h, t_idx, rep in rollout_jobs
                }
                for fut in as_completed(futs):
                    h, t_idx, _ = futs[fut]
                    grouped_eps[(h, t_idx)].append(fut.result())

            # Detect chat template arg mode on first episode that contains real tool calls
            if use_json_str_mode is None:
                all_step_eps = [ep for lst in grouped_eps.values() for ep in lst]
                first_ep = next(
                    (ep for ep in all_step_eps if any(m.get("tool_calls") for m in ep["messages"])),
                    all_step_eps[0],
                )
                use_json_str_mode = _detect_arg_mode(first_ep["messages"], tokenizer, ALPS_OPENAI_TOOLS, plan["max_seq_len"])

            # 2. Compute advantages and run GRPO updates per harness
            per_h_report: dict[str, Any] = {}
            for h in harnesses:
                h_eps_all = [ep for t_idx in task_indices for ep in grouped_eps[(h, t_idx)]]
                mean_cs = sum(float(e["cs"]) for e in h_eps_all) / max(1, len(h_eps_all))
                mean_rew = sum(float(e["reward"]) for e in h_eps_all) / max(1, len(h_eps_all))
                hcm_rate = sum(1 for e in h_eps_all if float(e["hcm_score"]) >= 0.999) / max(1, len(h_eps_all))
                strict_rate = sum(1 for e in h_eps_all if bool(e["strict_pass"])) / max(1, len(h_eps_all))

                trainable_samples: list[tuple[list[int], list[int], float]] = []
                skipped_degen = 0
                for t_idx in task_indices:
                    grp = grouped_eps[(h, t_idx)]
                    rewards = [float(e["reward"]) for e in grp]
                    all_strict = all(bool(e["strict_pass"]) for e in grp)
                    advs, is_degen = compute_grpo_advantages(rewards)
                    if all_strict or is_degen:
                        skipped_degen += 1
                        continue
                    for ep, adv in zip(grp, advs):
                        if abs(adv) < 1e-6:
                            continue
                        try:
                            ids, labels = _render_and_mask_episode(
                                ep["messages"],
                                tokenizer,
                                ALPS_OPENAI_TOOLS,
                                use_json_string_args=bool(use_json_str_mode),
                                max_seq_len=plan["max_seq_len"],
                            )
                        except Exception as exc:
                            print(f"[grpo:warn] Skipping malformed episode {ep.get('task_id')}: {type(exc).__name__}: {exc}", flush=True)
                            continue
                        if sum(1 for x in labels if x != -100) == 0:
                            continue
                        clamped_adv = max(-plan["adv_clip"], min(plan["adv_clip"], float(adv)))
                        trainable_samples.append((ids, labels, clamped_adv))

                updated = False
                mean_loss_val = 0.0
                mean_kl_val = 0.0
                if trainable_samples:
                    optimizers[h].zero_grad(set_to_none=True)
                    n_tr = float(len(trainable_samples))
                    acc_loss = 0.0
                    acc_kl = 0.0
                    for ids, labels, adv in trainable_samples:
                        in_t = torch.tensor([ids], dtype=torch.long, device=device)
                        lab_t = torch.tensor([labels], dtype=torch.long, device=device)
                        tgt_t = in_t[0, 1:]
                        mask_t = lab_t[0, 1:] != -100
                        sel_tgt = tgt_t[mask_t].unsqueeze(-1)

                        # Reference log-probs under frozen Stage-1 SFT adapter
                        peft_model.set_adapter("sft_ref")
                        peft_model.eval()
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ref_logits = peft_model(input_ids=in_t).logits[0, :-1, :][mask_t].float()
                            ref_logp = F.log_softmax(ref_logits, dim=-1).gather(-1, sel_tgt).squeeze(-1).detach()

                        # Active policy log-probs under harness adapter `h`
                        peft_model.set_adapter(h)
                        peft_model.train()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pi_logits = peft_model(input_ids=in_t).logits[0, :-1, :][mask_t].float()
                            pi_logp = F.log_softmax(pi_logits, dim=-1).gather(-1, sel_tgt).squeeze(-1)
                            log_ratio = (ref_logp - pi_logp).clamp(-10.0, 10.0)
                            kl = (torch.exp(log_ratio) - log_ratio - 1.0).clamp(0.0, 20.0)
                            ep_loss = (-(adv * pi_logp).mean() + plan["kl_beta"] * kl.mean()) / n_tr
                        ep_loss.backward()
                        acc_loss += float(ep_loss.detach().item())
                        acc_kl += float(kl.mean().detach().item())

                    torch.nn.utils.clip_grad_norm_(
                        [p for p in peft_model.parameters() if p.requires_grad],
                        plan["grad_clip"],
                    )
                    optimizers[h].step()
                    optimizers[h].zero_grad(set_to_none=True)
                    updated = True
                    mean_loss_val = round(acc_loss, 4)
                    mean_kl_val = round(acc_kl / max(1.0, n_tr), 4)

                    save_root = live_root / f"save_{h}_s{step:03d}"
                    if save_root.exists():
                        shutil.rmtree(save_root)
                    peft_model.save_pretrained(str(save_root), selected_adapters=[h])
                    new_dir = _resolve_saved_adapter_dir(save_root, h)
                    _sync_adapter(h, step, new_dir)

                per_h_report[h] = {
                    "mean_cs": round(mean_cs, 4),
                    "mean_reward": round(mean_rew, 4),
                    "hcm_rate": round(hcm_rate, 4),
                    "strict_pass": round(strict_rate, 4),
                    "trainable_eps": len(trainable_samples),
                    "skipped_groups": skipped_degen,
                    "updated": updated,
                    "loss": mean_loss_val,
                    "kl": mean_kl_val,
                }

            steps_completed = step
            step_rec = {
                "step": step,
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "step_wall_s": round(time.monotonic() - t_step0, 1),
                "harnesses": per_h_report,
            }
            step_summaries.append(step_rec)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(step_rec) + "\n")
            print(
                f"[grpo:step {step}/{plan['max_steps']}] wall={step_rec['step_wall_s']}s elapsed={step_rec['elapsed_s']}s "
                + " | ".join(
                    f"{h}:cs={v['mean_cs']:.3f},hcm={v['hcm_rate']:.2f},n={v['trainable_eps']},kl={v['kl']:.3f}"
                    for h, v in per_h_report.items()
                ),
                flush=True,
            )

            if step % plan["save_every"] == 0:
                latest_dir = out_root / "latest_adapters"
                latest_dir.mkdir(parents=True, exist_ok=True)
                for h in harnesses:
                    dst = latest_dir / h
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(served_lora_dirs[h], dst)
                api.upload_folder(
                    folder_path=str(out_root),
                    path_in_repo="grpo_run",
                    repo_id=plan["artifacts_repo"],
                    repo_type="dataset",
                    ignore_patterns=["vllm_grpo.log"],
                    commit_message=f"Checkpoint Stage 2 Multi-LoRA GRPO at step {step}",
                )
    finally:
        _stop_vllm(vllm_proc)

    # Save final adapters to clean directories
    final_dirs: dict[str, Path] = {}
    final_root = out_root / "final_adapters"
    final_root.mkdir(parents=True, exist_ok=True)
    for h in harnesses:
        tmp_save = out_root / f"_tmp_{h}"
        if tmp_save.exists():
            shutil.rmtree(tmp_save)
        peft_model.save_pretrained(str(tmp_save), selected_adapters=[h])
        src_dir = _resolve_saved_adapter_dir(tmp_save, h)
        dst = final_root / h
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src_dir, dst)
        shutil.rmtree(tmp_save)
        final_dirs[h] = dst

    del optimizers, peft_model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    print("[grpo] Merging hermes + pi + opencode into PEFT cat Super-Adapter ...", flush=True)
    merge_res = merge_peft_directories_if_available(
        final_dirs,
        plan["base_model"],
        out_root / "super_adapter",
        weights=[1.0 / len(harnesses)] * len(harnesses),
    )
    np_weights = {h: _extract_lora_np_dict(d) for h, d in final_dirs.items()}
    ortho = compute_orthogonality_matrix(np_weights)
    super_report = {
        "merge": merge_res,
        "orthogonality": ortho,
    }
    (out_root / "super_adapter_report.json").write_text(json.dumps(super_report, indent=2), encoding="utf-8")

    summary = {
        "plan": plan,
        "steps_completed": steps_completed,
        "total_wall_seconds": round(time.monotonic() - t_start, 1),
        "hot_reload_used": hot_reload_works,
        "final_adapters": {k: str(v) for k, v in final_dirs.items()},
        "super_adapter": super_report,
        "step_tail": step_summaries[-5:],
    }
    (out_root / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[grpo] Final summary:\n" + json.dumps({"steps_completed": steps_completed, "total_wall_seconds": summary["total_wall_seconds"], "orthogonality": ortho, "step_tail": step_summaries[-3:]}, indent=2), flush=True)

    api.upload_folder(
        folder_path=str(out_root),
        path_in_repo="grpo_run",
        repo_id=plan["artifacts_repo"],
        repo_type="dataset",
        commit_message=f"Upload final Stage 2 Multi-LoRA GRPO adapters and Super-Adapter ({steps_completed} steps)",
    )
    print(f"[grpo] Uploaded full Stage 2 outputs to hf://datasets/{plan['artifacts_repo']}/grpo_run/", flush=True)
    return summary


def run_dry_run(plan: dict[str, Any]) -> dict[str, Any]:
    from cando_harness.capture import compute_grpo_advantages
    from cando_harness.dataset import filter_decontaminated, find_shared_sites, load_split

    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    clean_train, dropped = filter_decontaminated(train, val + test)
    assert not find_shared_sites(clean_train, val + test), "Contamination detected!"
    pool = [t for t in clean_train if t.num_elements <= plan["max_elements"]]
    advs, is_degen = compute_grpo_advantages([0.12, 0.35, 0.78, 0.22, 0.45, 0.19])
    assert not is_degen and abs(sum(advs)) < 1e-4
    return {
        "mode": "dry_run_grpo_plan_verified",
        "plan": plan,
        "clean_train_total": len(clean_train),
        "pool_size": len(pool),
        "dropped_contamination": dropped,
        "sample_advantages": advs,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HF Jobs Stage 2 3-Harness Multi-LoRA GRPO (Qwen/Qwen3.5-9B).")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    plan = build_grpo_plan()
    if args.dry_run:
        print(json.dumps(run_dry_run(plan), indent=2))
        return 0
    run_grpo(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
