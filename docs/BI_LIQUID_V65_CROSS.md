# Bi-Liquid BACA v6.5 — 3M and 6M (Matcher and stream cross)

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Seed 6302 investigation](BI_LIQUID_V65_SEED.md) · [Trainer](../dev_slm_liquid/v65_cross.py) · [Evaluator](../dev_slm_liquid/v65_cross_eval.py) · [Scorecard](../reports/bi_liquid_v65_cross.json)

## Experiment

Does the [6302 result](BI_LIQUID_V65_SEED.md) follow its initial matcher weights, the training stream, or their combination? Both runs share reader 1701 and its trained wheel Core. We used the archived 6301/6301 and 6302/6302 pairings as controls and trained the two missing pairings. The primary endpoint is complete held-out groups after 6M remapping with corrected evidence. We also report unaided scores, performance on familiar cues and the earlier 3M stages.

- **Matcher seed** selects the initial 192-to-32 projection. The starting model fingerprints match the corresponding v6.3 controls. A unit test checks that only the matcher weight differs.
- **Stream seed** selects the original game examples through rehearsal, agreement, formats and balanced practice. At 6M we kept each stream's own v6.4 remapping assignments and order of two-, four- and six-pass updates. Story batches are shared. Comparisons *within* one stream isolate matcher initialization. Comparisons *between* streams at 6M include both the data and the depth schedule.
- **Training budget** is 2,304 rehearsal updates followed by three stages of 768 updates and 1,536 remapping updates. Each full pairing sees 11,599,872 next-token targets. We ran the two crossed fits and replayed both original rehearsal stages from scratch as a determinism check, totaling 31,899,648 new training targets. The later original checkpoints were rescored from disk.

## What carried over

**The 6302 matcher helped on both streams. The large gain depended on pairing it with its original stream.** With the 6301 stream, changing only the matcher start increased the corrected score from 1 to 21. With the 6302 stream the increase was from 0 to 142. The difference between those effects is 122 groups. These are descriptive contrasts for four fits on one reader.

| Matcher | Stream | Familiar | Held-out unaided | Held-out corrected | Rearranged corrected | Sign flips | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| 6301 | 6301 | 250 | 0 | 1 | 3 | 85.6% | 22.4% |
| 6301 | 6302 | 0 | 0 | 0 | 0 | 100% | 0% |
| 6302 | 6301 | 187 | 0 | 21 | 21 | 70.8% | 66.3% |
| 6302 | 6302 | 259 | 0 | 142 | 155 | 99.8% | 93.3% |

The two original rehearsal replays reproduced their model fingerprints exactly. Every original milestone reproduced its archived individual, pair and group counts. Neither new pairing matched the original 6302 advantage at any saved stage. The same reader and the same initial matcher can lead to very different outcomes depending on the game examples.

| Corrected groups / 300 | 6301 × 6301 | 6301 × 6302 | 6302 × 6301 | 6302 × 6302 |
|---|---:|---:|---:|---:|
| Rehearsal | 6 | 0 | 0 | 18 |
| Agreement | 3 | 0 | 2 | 43 |
| Formats | 26 | 0 | 16 | 66 |
| Balanced 3M | 5 | 0 | 3 | 23 |
| Remapping 6M | 1 | 0 | 21 | 142 |

The 6302 × 6301 run reached 82.0% matching attention on the familiar monitor at balanced 3M, well above the original 6302 run's 55.0%. Its corrected held-out score was still 3 versus 23. A familiar attention threshold alone would have ranked these two runs in the wrong order.

## The zero that concealed a reversed signal

The 6301 matcher on the 6302 stream flipped the sign of its corrected read on every pair of opposite plays. Its downstream response favored the opposite sign on **all 2,400 questions**. It predicted the opposite word 2,061 times and the correct word only 37 times. This prompted a second, exploratory evaluation. We negated only the final post-tanh scalar, keeping the prefix, local query, attention selection and weights unchanged. All scores shared with the first evaluation reproduced exactly.

| Matcher × stream | Corrected | Corrected and negated | Rearranged, corrected and negated | Natural read negated |
|---|---:|---:|---:|---:|
| 6301 × 6301 | 1 | 56 | 66 | 1 |
| 6301 × 6302 | 0 | **204** | **202** | 0 |
| 6302 × 6301 | 21 | 0 | 0 | 0 |
| 6302 × 6302 | 142 | 0 | 0 | 0 |

The 6301 × 6302 run reached 2,040 correct words out of 2,400 after both interventions. The reverse sign helped as early as the agreement checkpoint, where corrected groups rose from 0 to 12. The corrected scalar at 6M had mean absolute magnitude 0.99999. In this run, a strong and consistent signal still failed because the model interpreted it in the wrong direction.

**Decision.** Keep the default unchanged. The two runs using stream 6302 are useful contrasting examples for studying why retrieval and interpretation diverge. A blanket sign flip would destroy the original 6302 result. All four models scored zero complete held-out groups unaided. The 204-group result uses two interventions chosen for diagnosis and cannot be counted as an unassisted gain. Test any proposed repair with natural routing on additional readers and new cues. To isolate the role of rehearsal itself, keep later training examples and the depth schedule fixed across the four rehearsal endpoints.

The [read alignment follow-up](BI_LIQUID_V65_ALIGNMENT.md) tests learned gains, routing adjustments and an explicit sequence lookup on the frozen checkpoints.

## Reading the tests

We used four inference passes and 0.625 input gain. Each of the 300 groups requires eight correct greedy answers across four cue combinations and two opposite plays. An error on any answer fails that group. The 100 reserved words occur in stories and never serve as training cues. The rearranged panel uses the same vocabulary and latent questions with new assignments and demonstration orders.

The corrected read gives equal weight to three matching outcomes using only the visible cues. It bypasses natural retrieval at the final question. The sign-flip rate measures whether opposite demonstrations change the sign of this scalar. Agreement measures whether the scalar has the sign that favors the correct word over its opposite when the final read is forced to +1 or −1. This is a post-training analysis. Answer labels never enter training or determine the corrected routing.

The training monitor uses a separate set of familiar questions with multiple forms and a stricter 12-group score. Its attention mass and accuracy describe familiar retrieval. They cannot establish transfer to unfamiliar words.

## Reproduction

Use the original tokenizer, filtered cache, reader root, wheel checkpoints, v6.3 rescue folder and completed v6.4 folder. Use a fresh output directory and an unused scorecard path. The replay command creates two additional folders inside the cross directory. Existing checkpoints stay untouched.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$cross = 'checkpoints/cross-repeat'
python -u -m dev_slm_liquid.v65_cross $tokenizer $cache $root $wheels $rescue $v64 $cross
python -u -m dev_slm_liquid.v65_cross $tokenizer $cache $root $wheels $rescue $v64 $cross --replay-only
python -u -m dev_slm_liquid.v65_cross_eval $tokenizer $cache $root $wheels $rescue $v64 $cross "$cross/results.json"
python -m pytest -q tests/test_liquid_v65_cross.py tests/test_liquid_v65_seed.py tests/test_liquid_v65.py
```

The scorecard names each cell `m{matcher}.s{stream}`. Conditional differences always subtract 6301 from 6302 while holding the other factor fixed. The interaction is the matcher difference on stream 6302 minus the matcher difference on stream 6301. The trainer verifies pinned starts, stream hashes and protected memory behavior. The evaluator verifies checkpoint identity before and after scoring and compares the original word, pair and group counts to the archived v6.5 results.
