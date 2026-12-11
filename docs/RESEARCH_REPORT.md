# Research & Engineering Report: OpenEnv + Harbor + CANDO (`ALPS-Bench`) Multi-Harness Adapter

## 1. Summary
This repository packages NeurIPS 2026 **CANDO / ALPS-Bench**
([arXiv:2610.10044](https://arxiv.org/abs/2610.10044)) as Harbor tasks and an OpenEnv environment
with a hardened verifier, and provides a Modal Spindle (Tinker API) Multi-LoRA GRPO pipeline for
the `hermes`, `pi` and `opencode` harnesses with a PEFT `cat` Super-Adapter merge.

> [!IMPORTANT]
> **Status of claims.** Everything in §2 was measured or tested locally on real `ALPS-Bench` data
> (CANDO commit `37e456086737d77b2d055d5ea71cb8494454885f`), the Harbor task in a real container, and
> the PEFT merge with real PEFT. **No live GPU RL run has been executed**, so no learned-policy gains,
> post-RL curves, cost savings, or adapter-orthogonality results are claimed.

## 2. Findings and contributions

### 2.1 Reward exploits in the scoring path, and the fix
- **Boundary inflation (reproduced).** CANDO's `HardConstraintsEvaluator` checks containment against
  the `Layout Polygon` *in the submitted layout*, and its count check compares only the total number
  of elements. Throwing an element 500 m outside the site lowers `hc_geo` (0.8993 → 0.6993 on val-42);
  inflating the submitted `Layout Polygon` 40× restores it (0.8993, no out-of-bounds errors).
- **Agent-writable scorer in Harbor (reproduced).** With the scoring code under `/app` and
  `PYTHONPATH=/app` in `test.sh`, an agent that plants a fake `score_layout` gets reward 1.0 for an
  empty solution. `/app/instance.json` was also agent-writable and trusted by the verifier.
- **Fix.** `check_submission()` rebuilds every submission from trusted parts: fixed elements always
  come from the instance (small edits are restored, gross edits or extra fixed elements score 0),
  per-class movable counts must match, only `id`/`class`/`polygon` are kept (CANDO helpers read an
  element's own `rotation_deg`/`bbox` when present; we saw no score change from forging them on 40 val
  layouts, so this is defence in depth), malformed input scores 0 instead of raising. In Harbor, the
  agent runs as non-root `agent` in `/workspace`; the scorer and a canonical instance ship in `tests/`
  and run under `python3 -I`; `verify.py` refuses to score if its imports resolve outside `tests/lib`.
- **Verified:** 0 of 900 train/val reference layouts are falsely rejected; in a real container, the
  oracle scores 1.0 while every tamper attempt (editing `/app`, the instance, CANDO, shapely, a
  site-packages `sitecustomize`, pre-creating `/tests`, planting a fake scorer, forging log files) is
  blocked and an empty solution scores 0.0 (15/15 checks).

### 2.2 Shared-site audit (`ALPS-Bench`)
- Layout IDs: no overlap across splits.
- One site boundary is shared between `train-0367-81c4a513` and `val-0035-d15bb106` (same boundary and
  portals, a different set of 24 movable assets): a shared site, not a duplicated task.
- `train_augmented` holds **8 copies of that site** (1 unrotated, 7 rotated/flipped). Rounded hashes
  miss the rotated ones because of ~0.01 m coordinate noise; a tolerant geometric match (sorted edge
  lengths within 0.3 m, area within max(2 m², 0.05%)) finds exactly these 9 tasks and no others.
- `filter_decontaminated()` drops them: 799 clean base train tasks, 6,392 clean augmented tasks.

### 2.3 Verifier tiers (15 stratified `val` layouts, 11–23 elements; timings vary by machine/run)

| Mode | What it evaluates | Mean time |
|---|---|---:|
| `compute_fast_cs` (partial) | Integrity, counts, dimensions, out-of-bounds, overlaps with corrections, PR/CO/OR; `cs_geom_upper_bound` assumes `hc_flow = 1` | 61.7 ms |
| `score_layout(gt=None)` | Adds Voronoi vehicle flow (`hc_flow`) — the RL and Harbor reward (CS) | 2,346 ms |
| `score_layout(gt=ref)` | Adds routing efficiency vs the reference (RE, AGG) — diagnostics only | 7,448 ms |

The fast tier skips the flow check, which is the expensive part; it is a different, partial check,
used for intermediate turns, not a faster version of the full one.

### 2.4 Deterministic baselines (same 15 val layouts, reference-free CS)

| Method | Mean CS ± 95% CI | Mean `hc_geo` | Mean `hc_flow` | Strict pass (HCM = 1, CS ≥ 0.7) |
|---|---:|---:|---:|---:|
| `init-grid` heuristic | 0.1176 ± 0.0568 | 0.9798 | 0.2659 | 0 / 15 |
| Scripted geometry repair (flow-blind) | 0.0879 ± 0.0355 | 0.9294 | 0.1743 | 0 / 15 |
| Reference layout (oracle) | 0.9860 ± 0.0236 | 1.0000 | 1.0000 | 15 / 15 |

Geometry-only repair *lowers* CS: nudging elements apart without regard to vehicle flow breaks
routes. The headroom for a learned policy is between ~0.12 and ~0.99. (The init-grid number is a
heuristic baseline; it is not comparable to the paper's LLM single-shot results.)

### 2.5 Rotation
CANDO measures element dimensions on the polygon's **minimum rotated rectangle**, so any rotation is
dimensionally valid (a 45°-rotated reference element passes the dimension check). The agent toolkit
restricts rotations to multiples of 90° as a simplification; this is a design choice, not a CANDO rule.

### 2.6 Training and merge pipeline (plumbing verified, learning not yet run)
- **Rollouts:** `openenv harbor rollout` is run `k` times per task and harness (default 4), so GRPO
  groups have more than one member; every CLI flag used is checked against OpenEnv's source. Thinking
  is forced off by OpenEnv only for model ids containing `qwen3.5`.
- **Trace parsing** follows OpenEnv's training contract: failed or unverified results (`reward is None`)
  are dropped rather than scored 0; eval-only and `[FATAL`-finding results are dropped; only agent,
  non-discarded, trainable turns are used; `loss_mask` is honoured.
- **GRPO:** group-relative advantages with prompt and loss-mask positions set to advantage 0; only
  `target_tokens`, `logprobs`, `advantages` are sent to Tinker's `importance_sampling` loss. A preflight
  refuses traces with no reward variance before any GPU client is created. Offline mode replays traces
  (off-policy after the first step); `--online` collects fresh groups with the current sampler weights.
- **Super-Adapter:** `merge_peft_directories_if_available` was run with real PEFT 0.22.0 (torch 2.15,
  transformers 5.27) on three adapters with different `alpha/r`; the merged adapter (r = 24,
  alpha = 24) matches the NumPy `cat` merge to 0.33% relative difference (bf16 rounding). Default
  weights are `1/k`; with `k = 3`, weight 0.5 scales the summed update by 1.5×.

### 2.7 Spindle integration (checked against Spindle's source, commit `2fa51e2`)
- **Configs:** both `infra/spindle_config_qwen35_*_1gpu.py` compile with `DeploymentConfig.create`
  (which rejects Spindle-managed SGLang options and checks `tp_size`): 1×B200 trainer, 1×B200
  sampler scaling to zero. They now set `reasoning_parser = qwen3` and `tool_call_parser =
  qwen3_coder`; per Spindle's README, without them the OpenAI endpoint returns tool calls as text, so
  the harnesses would never see a tool call.
- **Deploy:** Spindle requires Python 3.12 and the project 3.13, so `deploy_spindle.ps1` runs Spindle
  and the Modal CLI from a pinned uv environment; every subcommand it uses was checked to exist.
- **OpenAI path:** Spindle serves `/oai/api/v1`, accepts `<base model>;<tinker:// sampler path>` as
  the model id (used by online mode, which also lets OpenEnv recognise Qwen3.5), and passes
  `return_token_ids`/`logprobs`. It drops `chat_template_kwargs`, so OpenEnv's thinking-off flag would
  be lost; `cando_harness.spindle_relay` rewrites it to Spindle's boolean `reasoning_effort` and adds
  the API key.
- **Tinker client:** checked against `tinker` 0.42.0, which now returns training clients as futures
  (direct use is deprecated); the trainer resolves them.

- **Token capture:** OpenEnv sends `return_token_ids`, logprobs and `stream=False` upstream; Spindle's
  whitelist keeps them and its sidecar forwards to SGLang 0.5.23, whose chat route supports
  `return_token_ids` for non-streaming requests; OpenEnv's normaliser hoists SGLang's per-choice prompt
  ids, so the endpoint should grade as `tokens`.
- **Harbor on Modal:** agent commands run as `su agent -s /bin/bash -c …`; verified in the built image.
- **Modal Dojo:** the launcher matches the official quickstart's API usage.

### 2.8 Not yet verified (only the live run can show)
- The deployed services answering with real credentials; the harness agents in Modal sandboxes.
- Any learned improvement, cost comparison, or orthogonality of real trained adapters.

## 3. Budgeted live plan (`$100` target)
1. Deploy Spindle 1×B200 (`infra/spindle_config_qwen35_4b_1gpu.py`, `min_replicas = 0`).
2. Collect `k = 4` rollouts per task for 10 train tasks per harness; run `--check-traces`.
3. Train each harness (offline replay with periodic re-collection, or `--online`); evaluate single
   adapters and `cat` merges (`1/3` and `1/2`) against the init-grid and scripted-repair baselines on
   held-out val, with paired bootstrap CIs (`eval_suite.compare_paired_runs`).
