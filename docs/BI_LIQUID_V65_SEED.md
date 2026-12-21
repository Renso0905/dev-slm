# Bi-Liquid BACA v6.5 — 6M (Seed 6302 investigation)

[Original diagnostics](BI_LIQUID_V65.md) · [Seed comparisons](../reports/bi_liquid_v65_seed.json) · [Routing and sign tests](../reports/bi_liquid_v65_routing.json) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60)

**6302 makes the demonstrated direction available in one scalar, and the rest of the model usually interprets that scalar consistently.** Its own attention puts only 10.3% of its mass on the three matching outcomes, the lowest of the six remapping runs. Once those positions are supplied, the signal is remarkably consistent across unfamiliar cues. The model still solves 0/300 groups unaided.

We traced 24 frozen 3M ancestors and 24 frozen 6M continuations. This study uses the same four passes and 0.625 input gain as v6.5. Each panel has 2,400 questions, 1,200 pairs of opposite plays and 300 groups requiring all eight greedy answers. "Corrected" means replacing only the final attention row with equal weights on the three outcomes whose visible cues match the question. It never supplies target words. All 24 continuations replayed the archived familiar, held-out and corrected scores.

## Why correct routing helps this seed

Every demonstration makes a forward or backward move on a three-word wheel. The model writes a scalar at each position. It combines the writes by attention, scales the result by the square root of prompt length and applies tanh. That scalar enters all four Core updates. We tested what changes when we restrict the final read in the remapping run for 6302.

| Final read | Correct words / 2,400 | Complete groups / 300 |
|---|---:|---:|
| Unmodified | 1,149 | 0 |
| Equalize the three matching weights, keep their total mass and all other attention | 1,144 | 0 |
| Remove everything outside the matches, keep their original weights | 1,299 | 24 |
| Remove everything outside the matches, normalize the remaining weights to sum to one | 1,829 | 142 |
| Give each match one third of the total | 1,830 | 142 |
| Negate the corrected scalar, holding the question and prefix fixed | 231 | 0 |

The relative weighting of the three matches matters little on this panel. Discarding other contributions helps, and restoring the magnitude of the selected evidence helps further. The two interventions together explain the jump. Simply multiplying all attention contributions would also amplify the unwanted contributions.

The sign of the corrected scalar corresponds to the demonstrated direction on **2,398/2,400** questions under 6302's dominant convention, with negative representing forward. With its own attention the corresponding count is 1,343. A fixed unit signal carrying that direction reaches 146 groups. This last test explicitly computes direction from the visible moves and serves only as a diagnostic. Even a clean direction signal leaves substantial room for errors in applying the move to the new wheel.

## How the other seeds fail

We held the question features and earlier hidden states fixed. We ran the final Core position twice, once with scalar +1 and once with −1. The preferred sign is whichever gives a larger logit margin for the correct word over its opposite. This preference uses labels only for scoring. It measures response to the two endpoints, with no assumption that the response is linear in between.

- **Sign flips** counts pairs where reversing the demonstrated directions changes the sign of the corrected read.
- **Agreement** counts questions where the corrected scalar has the sign preferred by the endpoint test. Agreement can be high even when another token wins the full vocabulary comparison.
- **Rearranged** uses 2,400 different prompts with shuffled demonstration orders and fresh assignments of the same 100 reserved words. It reuses the latent questions and targets. It checks sensitivity to arrangement and cue identity within this pool.

| Remapping seed | Reader | Sign flips | Agreement | Corrected groups | Rearranged corrected groups |
|---|---:|---:|---:|---:|---:|
| 6301 | 1701 | 85.6% | 22.4% | 1 | 3 |
| **6302** | **1701** | **99.8%** | **93.3%** | **142** | **155** |
| 6303 | 1702 | 19.6% | 51.8% | 0 | 1 |
| 6304 | 1702 | 38.2% | 44.1% | 0 | 0 |
| 6305 | 1703 | 2.6% | 50.2% | 0 | 0 |
| 6306 | 1703 | 40.5% | 46.1% | 0 | 1 |

**6301 shares the frozen reader with 6302.** Its familiar prompts reveal a cue-dependent convention. For forward moves the scalar is positive on both up combinations and negative on both down combinations. Its response agrees on every familiar question. On unfamiliar cues its corrected read usually has the opposite sign from the one its downstream computation favors. Directly negating this scalar raises its score from 1 to 56 groups. The earlier v6.5 swap of writes from the opposite play reached 66. Swapping and negating differ because the two plays need not have exactly opposite magnitudes.

**6305 provides a different control.** Its corrected scalar barely ever flips sign between opposite plays. Giving it 6302's corrected scalar raises it from 0 to 170 groups, and from 0 to 175 in the rearranged panel. Supplying 6305's scalar to 6302 produces zero groups. The recipient keeps its own prefix, query and output path. The signal is transferable even though the original 6305 run rarely produces one that distinguishes opposite plays by sign.

For these transfers we aligned each model by the sign of the mean product of its familiar natural read and the demonstrated step. This global convention can be weak when signs depend on cues. We also checked conventions separately on each source wheel and tried the opposite orientation. For 6305 the per-wheel transfer scores are 170 and 59. For 6301 they are 22 and 94. The sign-flip and agreement columns above avoid fitting any convention.

## Which part of 6302 still limits performance?

With the corrected scalar fixed, replacing earlier Core outputs with their familiar counterparts gives 152 groups. Replacing only the final local query features gives 164, and replacing both gives 176. Using the familiar natural scalar together with the familiar query while keeping the held-out prefix gives 238. Fully familiar prompts solve 259. These are interacting interventions, so the differences should not be added together.

## When the difference appears

Each row uses the matching saved endpoint. The 3M checkpoints run through a function-preserving expansion with zero initial contribution from added capacity. The four 6M rows are separate continuations of the balanced 3M endpoint. The unit test supplies the demonstrated direction at magnitude one under 6302's negative-forward convention.

| Stage or continuation | 6302 corrected groups | Best other seed, corrected | 6302 unit signal groups |
|---|---:|---:|---:|
| 3M rehearsal | 18 | 6 | 66 |
| 3M agreement | 43 | 3 | 86 |
| 3M formats | 66 | 26 | 95 |
| 3M balanced | 23 | 5 | 72 |
| 6M control | 9 | 4 | 13 |
| 6M copy | 6 | 5 | 9 |
| 6M remapping | 142 | 1 | 146 |
| 6M remapping and copy | 83 | 3 | 80 |

The advantage is visible at rehearsal, the earliest saved trained stage. The control continuation has the correct direction sign on 90.5% of 6302's corrected questions yet reaches only 13 groups with the unit signal. Remapping improves both the scalar and the model's ability to use it for new cues. The combined curriculum gives 100% direction signs but only 83 groups. A signal diagnostic alone is insufficient for promotion.

## Decision and limits

Keep the default unchanged. Prioritize testing whether corrected evidence flips the signal between opposite plays and whether the recipient interprets it consistently before investing in a matcher change. For a 6302-like checkpoint, increasing the share of attention on the right evidence is promising. For a 6305-like checkpoint, even perfectly selected positions leave a value problem.

These frozen interventions localize the behavior. The original seed changes matcher initialization and game streams together. To isolate their contributions, the next controlled experiment would cross the 6301 and 6302 matcher starts with both rehearsal streams on reader 1701 and replicate on the other readers. The two crossed runs would require training. None was launched. The rearranged questions reuse vocabulary and the selected seed was identified on the original panel. Independent seeds and new vocabulary would be needed to estimate generalization.

## Reproduction

Use the v6.4 tokenizer, filtered story cache, v6.3 expansion directory, completed v6.4 directory and v6.3 rescue directory. Choose unused output paths.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
python -u -m dev_slm_liquid.v65_seed $tokenizer $cache $control $out $rescue checkpoints/seed-repeat.json
python -u -m dev_slm_liquid.v65_routing $tokenizer $cache $control $out checkpoints/routing-repeat.json
python -m pytest -q tests/test_liquid_v65_seed.py tests/test_liquid_v65.py tests/test_liquid_v64.py
```

[Seed evaluator](../dev_slm_liquid/v65_seed.py) · [Routing evaluator](../dev_slm_liquid/v65_routing.py) · [CPU checks](../tests/test_liquid_v65_seed.py)

The seed file uses `archive` and `reordered` for the two panels. The routing file uses the original panel. In its scores, `familiar` transplants the familiar natural scalar into the held-out recipient. In its sign measurements, `codes.familiar` uses the fully familiar computation. Both evaluators verify checkpoint identities and compare model fingerprints before and after scoring.
