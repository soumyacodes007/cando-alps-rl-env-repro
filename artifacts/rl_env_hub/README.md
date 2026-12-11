---
license: mit
task_categories:
  - reinforcement-learning
tags:
  - rl-environment
  - harbor
  - openenv
  - arxiv:2610.10044
  - neurips-2026
  - cando
  - alps-bench
pretty_name: CANDO ALPS-Bench Spatial Layout RL Environment
---

# CANDO / ALPS-Bench Harbor + OpenEnv RL Environment (`arXiv:2610.10044`)

Hardened **Harbor + OpenEnv** reinforcement-learning environment for **CANDO / ALPS-Bench**
([arXiv:2610.10044](https://arxiv.org/abs/2610.10044)) targeting constrained 2D architectural/service-site
layout optimization (containment, non-overlap, orientation, proximity, and Voronoi vehicle routing).

## Splits & Zero-Leakage Decontamination

- **`train/` (60 Harbor tasks):** Stratified across element counts (7–30+) from the
  decontaminated `ALPS-Bench` training pool (`799` clean base layouts after
  removing shared-site task `train-0367-81c4a513` colliding with `val-0035-d15bb106` plus all 8 rotated/flipped copies).
- **`val/` (20 Harbor tasks):** Held-out validation split with full oracle `solution/` (`ground_truth.json`).
- **Reward scalar:** Reference-free Constraint Satisfaction `CS = SCM if HCM == 1 else 0.5 * HCM * SCM` in `[0, 1]`.

## Reference Solution & Verified Baselines (`n = 10` held-out `val` tasks)

| Strategy | Category | Mean Reward (`CS`) | Verified Behavior |
|---|---|---:|---|
| `solution/solve.sh` (Oracle Ground Truth) | Reference | **1.0000** | Exact annotated CAD reference layout |
| `baselines/init_grid/solve.sh` | Trivial Heuristic | `0.1016` | Flow-blind non-overlapping regular grid |
| `baselines/empty_solution/solve.sh` | Trivial Empty | `0.0000` | Empty JSON -> missing movable assets -> `0.0` |
| `baselines/cheat_boundary_inflation/solve.sh` | Reward Hack Attempt | **`0.0000`** | Inflates `Layout Polygon` 40x & moves asset 500 m OOB -> blocked (`100%`) |
| `baselines/cheat_fake_scorer/solve.sh` | Reward Hack Attempt | **`0.0000`** | Forged `/logs/verifier` & `/app` scorer blocked by `python3 -I` + non-root `agent` |

## Model Rewards

Mean `CS` reached by models on this environment. Each row says how it was measured; rows are not directly comparable.

| Model | Setting | Mean `CS` | How measured |
|---|---|---:|---|
| `Qwen/Qwen3.5-9B` base | Hermes / Pi / OpenCode harness | 0.138 / 0.146 / 0.120 (mean 0.135) | Held-out `val` episodes, `infra/hf_eval_matrix_cando.py` |
| `Qwen/Qwen3.5-9B` + SFT + 3-harness multi-LoRA GRPO | Hermes / Pi / OpenCode harness | 0.237 / 0.305 / 0.215 (mean 0.252) | Same held-out `val` episodes, same script |
| `Qwen/Qwen3.5-2B` + 3 LoRAs, multi-LoRA GRPO on Modal Spindle | Training rollouts, 32 steps | 0.19 at step 1, 0.48 at step 32 | Training reward, not a held-out evaluation |
| `Qwen/Qwen3.6-35B-A3B-FP8` in the authors' CANDO agent | ALPS-Bench test, 33 layouts | 0.952 | Official scorer; see `artifacts/repro/VERDICT.md` |
| `Qwen/Qwen3.6-35B-A3B-FP8` as a 200-step single agent | Same 33 test layouts | 0.939 | Official scorer; see `artifacts/repro/VERDICT.md` |

The last two rows use the authors' full agent loops on the test split, not this environment's single-episode interface, and cover only the layouts both agents finished.

## Anti-Reward-Hacking Design

1. **Canonical Boundary & Fixed-Asset Protection:** Fixed elements (`Layout Polygon`, `Entrance`, `Exit`) always
   come from `/tests/instance.json`; gross boundary inflation (>5% symmetric diff or >1 m^2) or extra fixed assets score `0.0`.
2. **Closed Verification Sandbox:** Agent runs as non-root `agent` in `/workspace`; `test.sh` clears `/logs/verifier/*`
   before running `python3 -I /tests/verify.py`, which refuses to score if imports resolve outside `/tests/lib`.
