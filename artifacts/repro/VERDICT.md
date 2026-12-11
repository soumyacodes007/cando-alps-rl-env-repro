# CANDO (arXiv:2610.10044) reproduction verdict

**Verdict: not reproduced** on the test layouts both systems completed. The hardest layouts were not completed within budget, so the claim is untested on them.

## Claim

From the hackathon claim card (Table 1, page 8; paired tests in Table 17, page 28): on the 100 held-out ALPS-Bench test layouts, CANDO (CoDe, GPT-5.2) reaches CS 0.78 against 0.47 for a tool-equipped single agent on the same backbone, a paired difference of **+0.318** (95% CI [0.246, 0.392]). With Qwen3.6-35B-A3B, CANDO reaches 0.83 (paired +0.365).

The card's falsification condition: the paired CS difference between CANDO and an equally tooled single agent **on the same backbone** has a 95% CI that includes zero or falls well below +0.25.

## What was run

- Both systems from the authors' code (`vendor/cando`): CANDO CoDe (N=4 branches, B=10, T=20) and the `SelfRefinementAgent` single agent with a 200-step budget, the paper's T for the baseline.
- Same backbone for both: `Qwen/Qwen3.6-35B-A3B-FP8` served by vLLM 0.35.0 with the authors' parser flags, on one Modal H200.
- Official CS from the authors' scorer. A stricter in-house verifier (`cando_harness.verifier`) re-scores every layout as a robustness check.
- Runner: `infra/modal_repro_cando.py`. CANDO runs on 9 Dec 2026; single-agent runs on 9 and 11 Dec 2026. Per-layout results: `paired_final.json`.

## Result

33 test layouts were completed by both systems.

| | CANDO | Single agent | Paired difference | 95% bootstrap CI | Wilcoxon p |
|---|---|---|---|---|---|
| Official CS | 0.952 | 0.939 | **+0.012** | [0.000, +0.037] | 0.32 |
| Stricter verifier CS | 0.904 | 0.879 | +0.025 | [0.000, +0.075] | |
| Claimed (Qwen3.6 / GPT-5.2) | 0.83 / 0.78 | 0.47 | +0.365 / +0.318 | [0.246, 0.392] | < 0.001 |

- 32 of the 33 pairs score the same. CANDO is better on one layout (0.91 vs 0.50) and worse on none.
- Both reach full compliance on 29 of 33 layouts.
- CANDO used 6.3 refinement steps on average, the single agent 48.2.
- The upper end of the CI (+0.037, or +0.075 with the stricter verifier) is far below the claimed +0.318 and the card's +0.25 threshold, so the result meets the falsification condition.

## Limitations

- **Coverage:** CANDO finished 56 of 100 test layouts and the single agent 34. The 33 paired layouts are those both finished, which are likely the easier ones: both systems score 0.94–0.95 here, against 0.47–0.83 in the paper. The gain may be concentrated on the hard layouts that did not finish.
- **CANDO failures:** 41 CANDO attempts failed with connection errors when CANDO's parallel branches pushed vLLM past 256 concurrent requests and generation stalled. Those layouts are missing from CANDO's results.
- **Backbone:** the paper's single-agent row uses GPT-5.2. This run uses Qwen3.6 for both systems, which is the same-backbone comparison the falsification condition asks for.
- **Four empty layouts:** on four layouts the single agent returned no elements. The official scorer gives these 0.5 and the stricter verifier 0. CANDO also scored 0.5 on three of them. Both scorings are reported above.

## Cost

Modal billing for the `cando-neurips-repro` app: $85.25 on 9 Dec 2026 (CANDO plus the first 13 single-agent layouts) and $16.72 on 11 Dec 2026 (21 more single-agent layouts), about **$102** in total.

## Takeaway

To be written by the participant.
