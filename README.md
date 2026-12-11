# OpenEnv + Harbor + CANDO (`ALPS-Bench`) Multi-Harness Adapter

Wraps NeurIPS 2026 **CANDO / ALPS-Bench** ([arXiv:2610.10044](https://arxiv.org/abs/2610.10044)) as
**Harbor** tasks and an **OpenEnv** environment with a hardened two-tier verifier, collects
GRPO-ready rollouts for the `hermes`, `pi` and `opencode` harnesses, trains one LoRA per harness on
**Modal Spindle** (Tinker API), and merges them with PEFT `combination_type="cat"`.

> **Status:** everything below that runs without a GPU or paid service has been run and tested
> locally (and the Harbor task in a real container). **No live GPU training has been run yet**, so
> no learned-policy gains are claimed. See [What is verified](#what-is-verified).

## Quickstart (local, no credits)

Requires Python `>=3.13.6,<3.14` (CANDO's requirement).

```powershell
$py = 'C:\Users\soumy\AppData\Roaming\uv\python\cpython-3.13.12-windows-x86_64-none\python.exe'
$env:PYTHONPATH = 'C:\Users\soumy\Desktop\openenv-cando-harness\src;C:\Users\soumy\Desktop\openenv-cando-harness\.deps;C:\Users\soumy\Desktop\openenv-cando-harness\vendor\cando\src'

# 1. Inspect a task with the agent toolkit
& $py -m cando_harness.tools_cli inspect harbor_tasks\alps_bench\val\val-0011-2b26e8a6\environment\instance.json

# 2. Export + validate Harbor tasks (set HARBOR_SRC_DIR to a harbor checkout's src/ to validate against Harbor's TaskConfig)
& $py -m cando_harness.export_harbor --n-train 10 --n-val 10 --max-elements 24

# 3. Benchmark the verifier tiers and the deterministic baselines
& $py train\run_pipeline.py benchmark

# 4. Local smoke test of GRPO datum packing + merge algebra (no GPU, no learning claimed)
& $py train\spindle_multilora_grpo.py --dry-run --steps 2 --k-group 2

# 5. Tests (set OPENENV_SRC_DIR / HARBOR_SRC_DIR to also run the upstream contract tests)
& $py -m pytest tests -q
```

## Live run (spends Modal credits — run these yourself)

Needs the `openenv` CLI (with Harbor), the `tinker` client, and for the merge
`pip install -e .[train]`.

1. **Deploy Spindle** (1x B200 trainer + scale-to-zero B200 sampler). The script header lists the
   env vars it needs; it runs Spindle from its own pinned Python 3.12 uv environment:
   ```powershell
   .\infra\deploy_spindle.ps1
   $env:TINKER_BASE_URL = "<server URL printed by the deploy>"
   ```
2. **Start the OpenAI relay** in its own terminal. Spindle's OpenAI API (`/oai/api/v1`) drops
   `chat_template_kwargs`, so the relay turns OpenEnv's thinking-off flag into Spindle's
   `reasoning_effort` and adds `TINKER_API_KEY` as the bearer token:
   ```powershell
   & $py -m cando_harness.spindle_relay --port 8901
   ```
3. **Collect GRPO-ready rollouts**: every task gets `--k-repeats` rollouts per harness
   (`artifacts/harbor_rollouts/<harness>/rep<k>.json`). Preview first with `--dry-run`:
   ```powershell
   & $py infra\harbor_modal_runner.py --llm-url http://127.0.0.1:8901/v1 --model Qwen/Qwen3.5-4B -n 10 --k-repeats 4
   ```
4. **Check the traces before paying for training** (fails if no task group has reward variance, or if
   the endpoint returned no token ids, which makes every rollout eval-only):
   ```powershell
   & $py train\spindle_multilora_grpo.py --check-traces
   ```
5. **Train** — offline replay of the collected traces (re-collect every few steps), or online
   (fresh K rollouts every step; the model id is `<base>;<tinker:// sampler path>`):
   ```powershell
   & $py train\spindle_multilora_grpo.py --base-model Qwen/Qwen3.5-4B --rank 16 --steps 40
   & $py train\spindle_multilora_grpo.py --online --llm-url http://127.0.0.1:8901/v1 --task-indices 0-9 --k-repeats 4 --steps 40
   ```
   Smallest end-to-end smoke test (a few dollars): steps 3–5 with `-n 1 --harness pi` and `--steps 1`.
6. **Merge**: download each harness's sampler checkpoint (listed in
   `artifacts/live_spindle_summary.json`) as a PEFT adapter folder, then:
   ```powershell
   & $py train\merge_super_adapter.py --base-model Qwen/Qwen3.5-4B --adapter hermes=ckpt\hermes --adapter opencode=ckpt\opencode --adapter pi=ckpt\pi
   ```
7. **Single-agent Dojo alternative**: `train\build_dojo_dataset.py` writes the JSONL dataset;
   upload it to a Hugging Face dataset repo yourself, then `train\dojo_single_rl.py --dataset <repo>`.

## What is verified

| Area | How it was checked |
|---|---|
| Reward integrity (boundary inflation, extra/edited fixed elements, class swaps, malformed JSON, NaN/bowtie polygons, forged `rotation_deg`/`bbox` keys) | Unit tests; 0 of 900 train/val reference layouts falsely rejected |
| Harbor isolation (non-root agent, scorer in `tests/`, `python3 -I`, canonical instance, forged log files) | 15/15 checks in a real `python:3.13-slim` container built from an exported task: oracle scores 1.0, every tamper attempt is blocked, an empty solution with a planted fake scorer scores 0.0 |
| Harbor schema | All 20 exported tasks validate with Harbor's own `TaskConfig` |
| OpenEnv CLI contract | Every flag we pass exists on `openenv harbor rollout` (parsed from OpenEnv source); results parsed by OpenEnv's own training rules |
| GRPO plumbing (offline + online) | Fake OpenEnv tests: grouping by task, loss-mask handling, preflight failure before GPU allocation, per-step sampler model ids |
| Tinker client contract | `run_live_spindle` against the real `tinker` 0.42.0 types (Datum/TensorData, AdamParams, response `.path`) with every call bound to the real method signatures; deprecation warnings are errors |
| Spindle configs + deploy | Both `infra/spindle_config_*.py` compile with Spindle's own `DeploymentConfig.create` (managed-option and `tp_size` checks) at commit `2fa51e2`; the deploy script's exact uv environment resolves and every `modal`/`spindle` subcommand it calls exists |
| Spindle OpenAI path | From Spindle's source: `/oai/api/v1`, `<base>;<tinker:// path>` model ids, a field whitelist that drops `chat_template_kwargs`; the relay's rewrite, auth, streaming and errors are tested against a fake Spindle |
| Shared-site decontamination | Tolerant geometric match finds exactly train-0367 and its 8 augmented copies of val-0035, nothing else |
| PEFT merge | Real PEFT 0.22 `cat` merge matches the NumPy merge (bf16 rounding), run in a torch container |
| Token capture through Spindle | From source: OpenEnv sends `return_token_ids`/logprobs with `stream=False`; Spindle keeps those fields and forwards to SGLang 0.5.23, whose chat route returns token ids (non-streaming); OpenEnv hoists SGLang's per-choice prompt ids |
| Harbor on Modal | Harbor's Modal backend runs agent commands as `su agent -s /bin/bash -c …`; checked in the built image: `su` present, uid 1000 in `/workspace`, toolkit works, `/app` and site-packages stay read-only |
| Modal Dojo | `train/dojo_single_rl.py` matches the official quickstart call for call (`Qwen3_5_4B`, recipe, reward signature, `HuggingFaceDataset` arguments, `launch()`); `Qwen3_5_9B` is the one name not confirmed |

**Only the live run itself can show:** the deployed services answering with your credentials, the
harness agents solving tasks in Modal sandboxes, and whether training improves the policy. If the
endpoint unexpectedly returns no token ids, `--check-traces` stops before any training is paid for.

## Documentation
- [Research & Engineering Report](docs/RESEARCH_REPORT.md)
- [System Architecture](docs/ARCHITECTURE.md)
