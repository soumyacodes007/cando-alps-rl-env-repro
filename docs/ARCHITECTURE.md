# Architecture — OpenEnv + Harbor + CANDO Multi-Harness Adapter

## 1. End-to-End Flow

```
ALPS-Bench (train 800 base / 6400 augmented, val 100, test 100)
   │  verify_zero_overlap() + filter_decontaminated()
   ▼  drops tasks sharing a held-out site: exact coordinate hash OR tolerant geometric match
   │  (sorted edge lengths ±0.3 m, area ±max(2 m², 0.05%)) → 799 clean base train, 6392 augmented
Harbor task exporter (src/cando_harness/export_harbor.py)
   │  environment/  instance.json (no GT placements) + agent toolkit; image: python:3.13-slim,
   │                pinned deps, non-root `agent` user (uid 1000) working in /workspace
   │  tests/        verify.py + lib/ (its own scoring code) + canonical instance.json + GT;
   │                uploaded only at verification; run as root with `python3 -I`
   │  solution/     solve.sh + ground_truth.json (Harbor uploads only this for the oracle)
   ▼
Two-tier verifier (src/cando_harness/verifier.py), both tiers behind check_submission():
   ├─ compute_fast_cs  (~60 ms): integrity, counts, dimensions, OOB, overlaps + corrections, PR/CO/OR
   └─ score_layout     (~2.3 s reference-free CS; ~7.4 s with RE): adds Voronoi vehicle flow
   │
   ├──► OpenEnv `harbor rollout` (infra/harbor_modal_runner.py → cando_harness/openenv_rollouts.py)
   │       K repeats per task per harness → artifacts/harbor_rollouts/<harness>/rep<k>.json
   │       parsed by OpenEnv's training contract (drop failed/eval/FATAL, agent turns, loss_mask)
   │       LLM traffic: OpenEnv proxy → cando_harness/spindle_relay (127.0.0.1:8901/v1:
   │       enable_thinking → reasoning_effort, bearer auth) → Spindle $TINKER_BASE_URL/oai/api/v1
   │
   ├──► OpenEnv TaskProvider (src/cando_harness/openenv_server.py) — seeded reset, bad actions
   │       become observations, single-session HTTP server with a lock and 400 errors
   │
   └──► Modal Spindle Multi-LoRA GRPO (train/spindle_multilora_grpo.py, Tinker API)
           ├─ preflight: refuse traces with no reward variance before allocating GPUs
           ├─ offline replay of traces, or --online fresh K-rollout groups with current sampler
           ├─ group_to_tinker_batch(): group-relative advantages, prompt + loss_mask masking,
           │   degenerate / all-pass skip; sends only target_tokens, logprobs, advantages
           ├─ per-harness training checkpoint + final sampler checkpoint
           └─ train/merge_super_adapter.py: PEFT `cat` merge of downloaded adapters (1/k default)
```

## 2. Submission integrity (`check_submission`)

| Submitted | Result |
|---|---|
| Fixed element (`Layout Polygon`, `Entrance`, `Exit`) identical, slightly different (≤ max(1 m², 5% of its area)), or omitted | Canonical element from the instance is used; warning only |
| Fixed element differing by more than that, or an extra fixed element | `fixed_element_tampered` → score 0 |
| Movable class counts differ from the instance | `class_count_mismatch` → score 0 |
| Not an object, `elements` not a list, element not an object, missing/non-string class, polygon not ≥3 finite numeric points, self-intersecting or zero-area polygon | `malformed_*` → score 0 (never an exception) |
| Extra keys on movable elements (`rotation_deg`, `bbox`, `width`, …) | Dropped; only `id`, `class`, `polygon` reach CANDO |
| Exception inside CANDO | `scoring_error` → score 0 |

## 3. Module Map

| Path | Responsibility |
|---|---|
| `src/cando_harness/dataset.py` | Load splits; tolerant shared-site matching (`sites_match`, `find_shared_sites`); decontamination |
| `src/cando_harness/verifier.py` | `check_submission`, fast check (`cs_geom_upper_bound`), full CANDO scorer, PNG renderer |
| `src/cando_harness/tools_cli.py` | Agent toolkit (`inspect`, `init-grid`, `place`, `move`, `rotate` in 90° steps, `verify`, `render`, `repair_step`) |
| `src/cando_harness/export_harbor.py` | Harbor exporter + validator (Harbor `TaskConfig` when available, isolation rules) |
| `src/cando_harness/openenv_server.py` | OpenEnv `TaskProvider` + stdlib HTTP server; unified CS reward with HCM-gated efficiency bonus |
| `src/cando_harness/openenv_rollouts.py` | `openenv harbor rollout` command plans (K repeats), result parsing, online rollout function |
| `src/cando_harness/capture.py` | GRPO advantages, Tinker datums with prompt and `loss_mask` masking |
| `src/cando_harness/screening.py` | K-rollout difficulty screening |
| `src/cando_harness/super_adapter.py` | NumPy `cat` merge with `alpha/r` scaling, PEFT `cat`/`linear` merges |
| `src/cando_harness/eval_suite.py` | Mean ± 95% CI, CDF plot, paired bootstrap comparison, before/after panels |
| `src/cando_harness/spindle_relay.py` | Local OpenEnv → Spindle OpenAI relay (thinking flag → `reasoning_effort`, auth, streaming) |
| `infra/harbor_modal_runner.py` | GRPO-ready rollout collection across `hermes`, `pi`, `opencode` |
| `infra/spindle_config_qwen35_*_1gpu.py`, `infra/deploy_spindle.ps1` | Budget 1-GPU Spindle configs and deploy script |
| `train/spindle_multilora_grpo.py` | `--dry-run` smoke test, `--check-traces`, offline and `--online` GRPO on Spindle |
| `train/merge_super_adapter.py` | CLI for the PEFT `cat` merge of per-harness adapters |
| `train/dojo_single_rl.py`, `train/build_dojo_dataset.py` | Single-shot Modal Dojo recipe and its dataset |
| `train/teacher_sft_warmstart.py` | OpenEnv SFT trace cleaner (`tool_calls[].function.arguments` as dicts) |
| `train/run_pipeline.py` | Benchmark, export, and dry-run stages |
