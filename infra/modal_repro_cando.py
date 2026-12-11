"""One-command Modal H200 reproduction of NeurIPS 2026 CANDO (arXiv:2610.10044, Table 1 & Table 17).

Runs official `vendor/cando` (`CANDO CoDe` and `SelfRefinementAgent` single-agent baseline) against
a co-located vLLM server serving open-weight `Qwen/Qwen3.6-35B-A3B-FP8` on 1x H200 (~$4.99/hr):

- Isolated `/opt/cando_venv` (Python 3.13 + unmodified `vendor/cando`) talks over `127.0.0.1:8000/v1`
  to vLLM (`/usr/local/bin/vllm` / `vllm/vllm-openai:latest`) using the authors' exact parser flags
  (`--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder`).
- Automatically extracts & caches exemplar feature vectors + scaler on the `cando-repro` Modal Volume.
- Resumable per-layout on `cando-repro` Volume + enforces a hard `--budget-usd` wall-clock cap.
- Computes paired `ΔCS`, 10,000-sample paired-bootstrap 95% CI, two-sided Wilcoxon p-value, official
  `site/p/2610.10044.json` falsification verdict, and hardened `cando_harness.verifier` audit.

Local dry-run ($0):
    python infra/modal_repro_cando.py --dry-run --smoke

Live 5-layout Modal smoke test (~$1.50 - $2.50):
    modal run infra/modal_repro_cando.py --smoke --mode both

Full 100-layout ALPS-Bench test reproduction (~$20 - $35):
    modal run infra/modal_repro_cando.py --mode both --split test --n-layouts 100 --budget-usd 35
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:
    modal = None  # Allows pure-Python stats & --dry-run testing without modal installed locally

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_CANDO_DIR = REPO_ROOT / "vendor" / "cando"
HARNESS_SRC_DIR = REPO_ROOT / "src"

DEFAULT_MODEL_ID = "Qwen/Qwen3.6-35B-A3B-FP8"
SERVED_MODEL_NAME = "Qwen"
H200_DOLLARS_PER_HR = 4.99
SHUTDOWN_BUFFER_S = 120.0

if str(HARNESS_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_SRC_DIR))


def compute_paired_stats(
    cando_scores: list[float],
    single_scores: list[float],
    *,
    seed: int = 2026,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Compute paired ΔCS, paired-bootstrap 95% CI, Wilcoxon p-value, and claim verdict.

    Matches the exact falsification criterion in `Neurips-2026-MLIntern-Repro/papers`
    (`site/p/2610.10044.json`):
      - Paper claim: CANDO CoDe beats Single-Agent on CS by +0.318 (GPT-5.2) / +0.365 (Qwen3.6-35B-A3B).
      - Falsified if paired 95% CI includes 0 or ΔCS falls well below +0.25 (< +0.15).
    """
    if len(cando_scores) != len(single_scores):
        raise ValueError(f"Mismatched lengths: cando={len(cando_scores)} vs single={len(single_scores)}")
    n = len(cando_scores)
    if n == 0:
        return {"n": 0, "verdict": "inconclusive", "reason": "No overlapping evaluated layouts."}

    c_vals = [float(x) for x in cando_scores]
    s_vals = [float(x) for x in single_scores]
    diffs = [c - s for c, s in zip(c_vals, s_vals)]

    mean_c = sum(c_vals) / n
    mean_s = sum(s_vals) / n
    std_c = statistics.stdev(c_vals) if n >= 2 else 0.0
    std_s = statistics.stdev(s_vals) if n >= 2 else 0.0
    delta = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    ci_low = boot_means[max(0, int(0.025 * n_boot))]
    ci_high = boot_means[min(n_boot - 1, int(0.975 * n_boot))]

    p_value = 1.0
    nonzero_diffs = [d for d in diffs if abs(d) > 1e-12]
    if nonzero_diffs:
        try:
            from scipy.stats import wilcoxon

            res = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
            p_value = float(res.pvalue) if not math.isnan(float(res.pvalue)) else 1.0
        except Exception:
            # Normal-approximation signed-rank fallback if scipy unavailable
            ranked = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero_diffs)
            w_plus = sum(rank for rank, (_, sign) in enumerate(ranked, start=1) if sign > 0)
            m = len(ranked)
            mu = m * (m + 1) / 4.0
            sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
            z = (w_plus - mu) / max(sigma, 1e-9)
            p_value = math.erfc(abs(z) / math.sqrt(2.0))

    if n < 5:
        verdict = "inconclusive"
        reason = f"Sample size too small (n={n}) for definitive paper verdict."
    elif ci_low <= 0.0 or delta < 0.15:
        verdict = "falsified"
        reason = f"Paired ΔCS={delta:+.4f} (95% CI [{ci_low:+.4f}, {ci_high:+.4f}]) includes 0 or is well below +0.25."
    elif delta >= 0.25 and ci_low > 0.0 and p_value < 0.05:
        verdict = "verified"
        reason = (
            f"Paired ΔCS={delta:+.4f} (95% CI [{ci_low:+.4f}, {ci_high:+.4f}], "
            f"Wilcoxon p={p_value:.3g}) reproduces CANDO's >= +0.25 gain."
        )
    else:
        verdict = "inconclusive"
        reason = (
            f"Positive gain ΔCS={delta:+.4f} (95% CI [{ci_low:+.4f}, {ci_high:+.4f}], "
            f"p={p_value:.3g}) sits in the intermediate band (+0.15..+0.25 or p>=0.05)."
        )

    return {
        "n": n,
        "cando_cs_mean": round(mean_c, 4),
        "cando_cs_std": round(std_c, 4),
        "single_agent_cs_mean": round(mean_s, 4),
        "single_agent_cs_std": round(std_s, 4),
        "paired_delta_cs": round(delta, 4),
        "ci95_low": round(ci_low, 4),
        "ci95_high": round(ci_high, 4),
        "wilcoxon_p": float(f"{p_value:.4g}"),
        "verdict": verdict,
        "reason": reason,
    }


def compute_table1_summary(per_layout: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Build Table 1 summary metrics (`CS`, `Compliance %`, `Avg Iterations to Comply`) per arm."""
    summary: dict[str, Any] = {}
    for arm in ("cando", "single_agent"):
        rows = list(per_layout.get(arm, {}).values())
        n = len(rows)
        if n == 0:
            summary[arm] = {
                "n_completed": 0,
                "cs_mean": None,
                "cs_std": None,
                "hardened_cs_mean": None,
                "compliance_pct": None,
                "avg_iterations_to_comply": None,
                "avg_iterations_all": None,
                "tamper_violation_count": 0,
                "note": "RE and AGG require withheld ALPS-Bench test.jsonl ground truth.",
            }
            continue
        cs_vals = [float(r["official_cs"]) for r in rows]
        hard_vals = [float(r["hardened_cs"]) for r in rows if r.get("hardened_cs") is not None]
        compliant_rows = [r for r in rows if r.get("compliant")]
        all_iters = [float(r["iterations"]) for r in rows if r.get("iterations") is not None]
        comply_iters = [float(r["iterations"]) for r in compliant_rows if r.get("iterations") is not None]
        tamper_count = sum(len(r.get("tamper_violations") or []) for r in rows)
        summary[arm] = {
            "n_completed": n,
            "cs_mean": round(sum(cs_vals) / n, 4),
            "cs_std": round(statistics.stdev(cs_vals), 4) if n >= 2 else 0.0,
            "hardened_cs_mean": round(sum(hard_vals) / len(hard_vals), 4) if hard_vals else None,
            "compliance_pct": round(100.0 * len(compliant_rows) / n, 2),
            "avg_iterations_to_comply": round(sum(comply_iters) / len(comply_iters), 2) if comply_iters else None,
            "avg_iterations_all": round(sum(all_iters) / len(all_iters), 2) if all_iters else None,
            "tamper_violation_count": int(tamper_count),
            "note": "RE and AGG require withheld ALPS-Bench test.jsonl ground truth.",
        }
    return summary


def parse_indices_csv(spec: str) -> list[int] | None:
    """Parse comma-separated 0-based layout indices (e.g. '2,5,9') into a sorted unique list."""
    raw = [tok.strip() for tok in (spec or "").split(",") if tok.strip()]
    if not raw:
        return None
    return [int(x) for x in raw]


def build_repro_plan(
    *,
    mode: str = "both",
    split: str = "test",
    n_layouts: int = 100,
    indices: list[int] | None = None,
    smoke: bool = False,
    model: str = DEFAULT_MODEL_ID,
    inference_profile: str = "fast",
    n_workers: int = 12,
    seed: int = 20260726,
    budget_usd: float = 35.0,
) -> dict[str, Any]:
    clean_indices = list(indices) if indices is not None else None
    eff_layouts = len(clean_indices) if clean_indices is not None else (5 if smoke and n_layouts == 100 else n_layouts)
    eff_budget = 5.0 if smoke and budget_usd == 35.0 else budget_usd
    constraints_rel = {
        "test": "data/test/test_constraints.jsonl",
        "val": "data/val/val_constraints.jsonl",
    }[split]
    max_wall_s = max(300, int((eff_budget / H200_DOLLARS_PER_HR) * 3600.0 - SHUTDOWN_BUFFER_S))
    return {
        "mode": mode,
        "split": split,
        "constraints_rel": constraints_rel,
        "n_layouts": eff_layouts,
        "indices": clean_indices,
        "smoke": smoke,
        "model": model,
        "served_model_name": SERVED_MODEL_NAME,
        "inference_profile": inference_profile,
        "n_workers": n_workers,
        "seed": seed,
        "budget_usd": eff_budget,
        "gpu": "H200",
        "max_wall_seconds": max_wall_s,
    }


if modal is not None:
    app = modal.App("cando-neurips-repro")
    REPRO_VOL = modal.Volume.from_name("cando-repro", create_if_missing=True, version=2)
    HF_VOL = modal.Volume.from_name("hf-cache", create_if_missing=True)

    REPRO_IMAGE = (
        modal.Image.from_registry(
            "vllm/vllm-openai:v0.35.0",
            add_python="3.12",
        )
        .entrypoint([])
        .apt_install("curl", "ca-certificates")
        .run_commands(
            'PYBIN=$(command -v python || command -v python3 || echo /opt/venv/bin/python3); [ -e /usr/local/bin/python ] || ln -s "$PYBIN" /usr/local/bin/python; python --version; command -v vllm',
            "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh",
            "uv venv /opt/cando_venv --python 3.13.12",
        )
        .add_local_dir(
            VENDOR_CANDO_DIR,
            remote_path="/opt/cando_repo",
            copy=True,
            ignore=[".git", ".git/**", "docs", "docs/**", "__pycache__", "**/__pycache__"],
        )
        .add_local_dir(
            HARNESS_SRC_DIR,
            remote_path="/opt/cando_harness_src",
            copy=True,
            ignore=["__pycache__", "**/__pycache__"],
        )
        .run_commands("uv pip install --python /opt/cando_venv/bin/python -e /opt/cando_repo 'scipy>=1.18.0'")
        .env(
            {
                "HF_HOME": "/mnt/hf",
                "HF_HUB_CACHE": "/mnt/hf/hub",
                "VLLM_CACHE_ROOT": "/mnt/hf/vllm_cache",
                "FLASHINFER_WORKSPACE_BASE": "/mnt/hf/flashinfer_cache",
                "DG_JIT_CACHE_DIR": "/mnt/hf/deepgemm_cache",
                "PYTHONUNBUFFERED": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            }
        )
    )

    def _wait_vllm(url: str, proc: subprocess.Popen[Any], log_path: Path, timeout_s: int = 900) -> None:
        deadline = time.monotonic() + timeout_s
        last_log = 0.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.is_file() else ""
                raise RuntimeError(f"vLLM exited early (code={proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=3) as resp:
                    if resp.status == 200:
                        print("[repro] vLLM /health OK", flush=True)
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            if time.monotonic() - last_log > 30:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-3:] if log_path.is_file() else []
                print(f"[repro] Waiting for vLLM... {lines}", flush=True)
                last_log = time.monotonic()
            time.sleep(4.0)
        raise TimeoutError(f"vLLM failed health check within {timeout_s}s.")

    @app.function(
        image=REPRO_IMAGE,
        gpu="H200",
        cpu=32,
        memory=65536,
        timeout=14 * 3600,
        volumes={"/mnt/repro": REPRO_VOL, "/mnt/hf": HF_VOL},
    )
    def run_repro_remote(plan: dict[str, Any], run_tag: str) -> dict[str, Any]:
        t0 = time.monotonic()
        deadline = t0 + float(plan["max_wall_seconds"])
        cando_py = "/opt/cando_venv/bin/python"
        cando_repo = Path("/opt/cando_repo")
        out_root = Path("/mnt/repro/runs") / run_tag
        out_root.mkdir(parents=True, exist_ok=True)

        # 1. Extract and cache exemplar feature vectors once on persistent Volume
        fv_dir = Path("/mnt/repro/feature_vectors")
        fv_parquet = fv_dir / "feature_vectors.parquet"
        scaler_json = fv_dir / "scaler_config.json"
        if not (fv_parquet.is_file() and scaler_json.is_file()):
            fv_dir.mkdir(parents=True, exist_ok=True)
            print("[repro] Extracting exemplar feature vectors from train_constraints.jsonl ...", flush=True)
            subprocess.check_call(
                [
                    cando_py,
                    "-m",
                    "scripts.extract_exemplar_features",
                    str(cando_repo / "data/train/train_constraints.jsonl"),
                    "--output-dir",
                    str(fv_dir),
                ],
                cwd=cando_repo,
            )
            REPRO_VOL.commit()

        # 2. Materialize exact constraints subset JSONL
        full_constraints_path = cando_repo / plan["constraints_rel"]
        records = [json.loads(ln) for ln in full_constraints_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if plan.get("indices") is not None:
            subset = [records[int(idx)] for idx in plan["indices"]]
        else:
            subset = records[: int(plan["n_layouts"])]
        subset_path = out_root / f"inputs_{plan['split']}_{len(subset)}.jsonl"
        subset_path.write_text("\n".join(json.dumps(r) for r in subset) + "\n", encoding="utf-8")

        # 3. Start local vLLM server with authors' Qwen3.6 parser configuration
        vllm_log = out_root / "vllm.log"
        vllm_cmd = [
            "vllm",
            "serve",
            plan["model"],
            "--port",
            "8000",
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.92",
            "--max-num-seqs",
            str(max(256, int(plan["n_workers"]) * 8)),
            "--max-model-len",
            "131072",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--chat-template-content-format",
            "openai",
            "--reasoning-parser",
            "qwen3",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
            "--served-model-name",
            plan["served_model_name"],
        ]
        print(f"[repro] Starting vLLM: {' '.join(vllm_cmd)}", flush=True)
        vllm_fh = vllm_log.open("w", encoding="utf-8")
        vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_fh, stderr=subprocess.STDOUT)

        cando_env = {
            **os.environ,
            "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY") or "modal-local",
            "OPENAI_API_BASE": "http://127.0.0.1:8000/v1",
            "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
            "CANDO_MODEL_ID": f"openai:{plan['served_model_name']}",
            "CANDO_INFERENCE_PROFILE": plan["inference_profile"],
            "DATASET_JSONL_PATH": str(cando_repo / "data/train/train.jsonl"),
            "FEATURE_VECTORS_PARQUET_PATH": str(fv_parquet),
            "SCALER_CONFIG_PATH": str(scaler_json),
            "PYTHONPATH": "/opt/cando_harness_src:/opt/cando_repo/src",
        }

        report: dict[str, Any] = {"run_tag": run_tag, "plan": plan}
        stop_commit_evt = threading.Event()

        def _periodic_commit() -> None:
            while not stop_commit_evt.wait(180.0):
                try:
                    REPRO_VOL.commit()
                except Exception:
                    pass

        commit_thread = threading.Thread(target=_periodic_commit, daemon=True)
        commit_thread.start()
        try:
            _wait_vllm("http://127.0.0.1:8000", vllm_proc, vllm_log)
            try:
                HF_VOL.commit()
            except Exception:
                pass

            # A. Official CANDO (CoDe) reproduction via unmodified scripts.run_eval
            if plan["mode"] in {"cando", "both"} and time.monotonic() < deadline:
                cando_out = out_root / "cando_eval"
                cando_out.mkdir(parents=True, exist_ok=True)
                rem_s = max(60, int(deadline - time.monotonic()))
                cmd = [
                    cando_py,
                    "-m",
                    "scripts.run_eval",
                    str(subset_path),
                    "--mode",
                    "full",
                    "--inference-profile",
                    plan["inference_profile"],
                    "--n-reps",
                    "1",
                    "--n-workers",
                    str(plan["n_workers"]),
                    "--max-iterations",
                    "20",
                    "--n-branches",
                    "4",
                    "--branch-steps",
                    "10",
                    "--n-candidates",
                    "6",
                    "--history-window",
                    "6",
                    "--seed",
                    str(plan["seed"]),
                    "--output-dir",
                    str(cando_out),
                ]
                print(f"[repro] Running CANDO CoDe (budget remaining ~{rem_s}s)...", flush=True)
                try:
                    subprocess.run(cmd, cwd=cando_repo, env=cando_env, timeout=rem_s, check=False)
                finally:
                    REPRO_VOL.commit()

            # B. Single-Agent baseline via unmodified SelfRefinementAgent (action_sequence, T=200)
            if plan["mode"] in {"single_agent", "both"} and time.monotonic() < deadline:
                single_out = out_root / "single_agent"
                single_out.mkdir(parents=True, exist_ok=True)
                sa_script = Path("/tmp/run_single_agent_batch.py")
                sa_script.write_text(
                    "\n".join(
                        [
                            "import json, os, sys, time",
                            "from concurrent.futures import ThreadPoolExecutor, as_completed",
                            "from pathlib import Path",
                            "from langchain.agents import create_agent",
                            "from langchain.agents.structured_output import ToolStrategy",
                            "from cando.agents.generators.generator.models import ActionSequence",
                            "from cando.agents.self_refinement.agent import SelfRefinementAgent",
                            "from cando.config import DEFAULT_MODEL_ID",
                            "from cando.model_factory import resolve_agent_model",
                            "from cando_harness.verifier import check_submission, score_layout",
                            "",
                            "subset_path = Path(sys.argv[1])",
                            "out_dir = Path(sys.argv[2])",
                            "n_workers = int(sys.argv[3])",
                            "deadline = float(sys.argv[4])",
                            "records = [json.loads(ln) for ln in subset_path.read_text().splitlines() if ln.strip()]",
                            "",
                            "def solve_one(rec):",
                            "    lid = str(rec['id'])",
                            "    p = out_dir / f'{lid}.json'",
                            "    if p.is_file():",
                            "        cached = json.loads(p.read_text())",
                            "        if cached.get('status') == 'completed':",
                            "            return cached",
                            "    if time.time() > deadline:",
                            "        return {'id': lid, 'status': 'budget_stopped'}",
                            "    t_start = time.time()",
                            "    try:",
                            "        agent = SelfRefinementAgent(max_iterations=200, model=DEFAULT_MODEL_ID, mode='action_sequence', context_turns=1, send_image=True)",
                            "        agent._agent = create_agent(",
                            "            model=resolve_agent_model('generator', DEFAULT_MODEL_ID),",
                            "            system_prompt=agent._system_prompt,",
                            "            response_format=ToolStrategy(ActionSequence),",
                            "        )",
                            "        res = agent.run(rec)",
                            "        hard = score_layout(res.layout, rec, ground_truth=None)",
                            "        chk = check_submission(res.layout, rec)",
                            "        out = {",
                            "            'id': lid,",
                            "            'status': 'completed',",
                            "            'official_cs': float(res.score),",
                            "            'compliant': bool(res.compliant),",
                            "            'iterations_used': int(res.iterations_run),",
                            "            'n_history_turns': len(res.history),",
                            "            'elapsed_s': round(time.time() - t_start, 2),",
                            "            'hardened_cs': float(hard['cs']),",
                            "            'hardened_hc_geo': float(hard['hcm']['hc_geo']),",
                            "            'hardened_hc_flow': float(hard['hcm']['hc_flow']),",
                            "            'tamper_violations': list(chk.violations),",
                            "            'best_layout': res.layout,",
                            "        }",
                            "        p.write_text(json.dumps(out))",
                            "        return out",
                            "    except Exception as exc:",
                            "        return {'id': lid, 'status': 'failed', 'elapsed_s': round(time.time() - t_start, 2), 'error': f'{type(exc).__name__}: {exc}'}",
                            "",
                            "results = []",
                            "done = 0",
                            "with ThreadPoolExecutor(max_workers=n_workers) as pool:",
                            "    futs = [pool.submit(solve_one, r) for r in records]",
                            "    for f in as_completed(futs):",
                            "        r = f.result()",
                            "        results.append(r)",
                            "        done += 1",
                            "        if done % 5 == 0 or done == len(records):",
                            "            print(f'[single_agent] {done}/{len(records)} completed (last={r[\"id\"]} status={r.get(\"status\")} cs={r.get(\"official_cs\")})', flush=True)",
                            "(out_dir / 'single_agent_summary.json').write_text(json.dumps(results, indent=2))",
                            "print(f'Single-agent completed {len(results)} layouts')",
                        ]
                    ),
                    encoding="utf-8",
                )
                rem_s = max(60, int(deadline - time.monotonic()))
                print(f"[repro] Running Single-Agent baseline (budget remaining ~{rem_s}s)...", flush=True)
                try:
                    subprocess.run(
                        [
                            cando_py,
                            str(sa_script),
                            str(subset_path),
                            str(single_out),
                            str(max(1, min(48, int(plan["n_workers"])))),
                            str(time.time() + rem_s - 30),
                        ],
                        cwd=cando_repo,
                        env=cando_env,
                        timeout=rem_s,
                        check=False,
                    )
                finally:
                    REPRO_VOL.commit()

            # C. Score & compute official paired stats + hardened verifier audit
            agg_script = Path("/tmp/aggregate_repro.py")
            agg_script.write_text(
                "\n".join(
                    [
                        "import json, sys",
                        "from pathlib import Path",
                        "from cando_harness.verifier import check_submission, score_layout",
                        "out_root = Path(sys.argv[1])",
                        "subset = [json.loads(ln) for ln in Path(sys.argv[2]).read_text().splitlines() if ln.strip()]",
                        "rec_by_idx = {i: r for i, r in enumerate(subset)}",
                        "rec_by_id = {str(r['id']): r for r in subset}",
                        "cando_scores = {}",
                        "summary_p = out_root / 'cando_eval' / 'summary.json'",
                        "if summary_p.is_file():",
                        "    s = json.loads(summary_p.read_text())",
                        "    for r in s.get('runs', []):",
                        "        if r.get('status') == 'completed' and r.get('metrics'):",
                        "            rec = rec_by_idx.get(int(r['input_idx']))",
                        "            if rec:",
                        "                rid = str(r['run_id'])",
                        "                bl_p = out_root / 'cando_eval' / rid / 'best_layout.json'",
                        "                hard_cs, hard_geo, hard_flow, viols = None, None, None, []",
                        "                if bl_p.is_file():",
                        "                    bl = json.loads(bl_p.read_text())",
                        "                    hard = score_layout(bl, rec, ground_truth=None)",
                        "                    chk = check_submission(bl, rec)",
                        "                    hard_cs = float(hard['cs'])",
                        "                    hard_geo = float(hard['hcm']['hc_geo'])",
                        "                    hard_flow = float(hard['hcm']['hc_flow'])",
                        "                    viols = list(chk.violations)",
                        "                cando_scores[str(rec['id'])] = {",
                        "                    'official_cs': float(r['metrics'].get('best_score', 0.0)),",
                        "                    'hardened_cs': hard_cs,",
                        "                    'hardened_hc_geo': hard_geo,",
                        "                    'hardened_hc_flow': hard_flow,",
                        "                    'compliant': bool(r['metrics'].get('is_compliant', False)),",
                        "                    'iterations': int(r['metrics'].get('iterations', 0)),",
                        "                    'duration_seconds': float(r['metrics'].get('duration_seconds', 0.0)),",
                        "                    'tamper_violations': viols,",
                        "                }",
                        "single_scores = {}",
                        "sa_p = out_root / 'single_agent' / 'single_agent_summary.json'",
                        "if sa_p.is_file():",
                        "    for item in json.loads(sa_p.read_text()):",
                        "        if item.get('status') == 'completed':",
                        "            single_scores[str(item['id'])] = {",
                        "                'official_cs': float(item['official_cs']),",
                        "                'hardened_cs': float(item['hardened_cs']),",
                        "                'hardened_hc_geo': float(item.get('hardened_hc_geo', 0.0)),",
                        "                'hardened_hc_flow': float(item.get('hardened_hc_flow', 0.0)),",
                        "                'compliant': bool(item['compliant']),",
                        "                'iterations': int(item.get('iterations_used', item.get('iterations', 0))),",
                        "                'duration_seconds': float(item.get('elapsed_s', 0.0)),",
                        "                'tamper_violations': item.get('tamper_violations', []),",
                        "            }",
                        "print(json.dumps({'cando': cando_scores, 'single_agent': single_scores}))",
                    ]
                ),
                encoding="utf-8",
            )
            agg_raw = subprocess.check_output(
                [cando_py, str(agg_script), str(out_root), str(subset_path)],
                cwd=cando_repo,
                env=cando_env,
                text=True,
            )
            parsed = json.loads(agg_raw)
            report["per_layout"] = parsed
            report["table1_summary"] = compute_table1_summary(parsed)
            shared_ids = sorted(set(parsed["cando"]) & set(parsed["single_agent"]))
            if shared_ids:
                c_vec = [parsed["cando"][lid]["official_cs"] for lid in shared_ids]
                s_vec = [parsed["single_agent"][lid]["official_cs"] for lid in shared_ids]
                report["paired_comparison"] = compute_paired_stats(c_vec, s_vec, seed=int(plan["seed"]))
            report["wall_seconds"] = round(time.monotonic() - t0, 1)
            report["estimated_cost_usd"] = round((report["wall_seconds"] / 3600.0) * H200_DOLLARS_PER_HR, 3)
            (out_root / "repro_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            REPRO_VOL.commit()
            return report
        finally:
            stop_commit_evt.set()
            commit_thread.join(timeout=5.0)
            if vllm_proc.poll() is None:
                vllm_proc.terminate()
                try:
                    vllm_proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    vllm_proc.kill()
            vllm_fh.close()
            REPRO_VOL.commit()

    @app.local_entrypoint()
    def modal_main(
        mode: str = "both",
        split: str = "test",
        n_layouts: int = 100,
        indices: str = "",
        smoke: bool = False,
        model: str = DEFAULT_MODEL_ID,
        inference_profile: str = "fast",
        n_workers: int = 12,
        seed: int = 20260726,
        budget_usd: float = 35.0,
        run_tag: str = "",
        dry_run: bool = False,
    ) -> None:
        plan = build_repro_plan(
            mode=mode,
            split=split,
            n_layouts=n_layouts,
            indices=parse_indices_csv(indices),
            smoke=smoke,
            model=model,
            inference_profile=inference_profile,
            n_workers=n_workers,
            seed=seed,
            budget_usd=budget_usd,
        )
        if dry_run:
            print(json.dumps(plan, indent=2))
            return
        tag = run_tag or f"{split}_{plan['n_layouts']}_{mode}_{time.strftime('%Y%m%d_%H%M%S')}"
        res = run_repro_remote.remote(plan, tag)
        out_local = REPO_ROOT / "artifacts" / "repro" / f"{tag}_report.json"
        out_local.parent.mkdir(parents=True, exist_ok=True)
        out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Wrote {out_local}")
        if "paired_comparison" in res:
            print(json.dumps(res["paired_comparison"], indent=2))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Modal H200 reproduction runner for CANDO (arXiv:2610.10044).")
    p.add_argument("--mode", choices=["cando", "single_agent", "both"], default="both")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--n-layouts", type=int, default=100)
    p.add_argument("--indices", default="")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--inference-profile", choices=["fast", "max", "no_thinking"], default="fast")
    p.add_argument("--n-workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=20260726)
    p.add_argument("--budget-usd", type=float, default=35.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    plan = build_repro_plan(
        mode=args.mode,
        split=args.split,
        n_layouts=args.n_layouts,
        indices=parse_indices_csv(args.indices),
        smoke=args.smoke,
        model=args.model,
        inference_profile=args.inference_profile,
        n_workers=args.n_workers,
        seed=args.seed,
        budget_usd=args.budget_usd,
    )
    print(json.dumps(plan, indent=2))
    if not args.dry_run:
        print("Use `modal run infra/modal_repro_cando.py ...` to execute live on Modal H200.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
