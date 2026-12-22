# Bi-Liquid BACA v6.9C — Starting early worked consistently on lineage 1703

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen design](https://github.com/Renso0905/dev-slm/blob/8b439b2c7fe86b89fe0292d9fc168c3b40c528a1/docs/BI_LIQUID_V69C_PLAN.md) · [Manifest](../reports/bi_liquid_v69c_plan.json) · [Training checks](../reports/bi_liquid_v69c_replay.json) · [Scores and decisions](../reports/bi_liquid_v69c.json)

**All 12 early-start runs on lineage 1703 passed at every sampled age and on reassigned cues.** Delayed support produced three sustained passes on that lineage. On 1701 the schedules tied at three each. The predicted reversal from [v6.9B](BI_LIQUID_V69B.md) therefore **did not replicate**. The start date had a much larger observed effect on 1703 than on 1701.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** The 3M research result depends on the inherited model and on supplying evidence locations during scoring. On 1703 with early training, ordinary attention solved an average of 6.25 complete groups at the endpoint, compared with 85.58 when given the locations.

![All 72 trajectories grouped by shared seed and stream, with the two late group counts and the reversal contrast](BI_LIQUID_V69C.svg)

## Primary decision

Each block used the same fresh matcher weights, training random states and batch sequence across all six runs. Both schedules started from the same full model within each lineage. This controls a confound in B, where each lineage received different seeds and streams. The unit of replication is the **block**, giving 12 independent comparisons conditional on the three existing reader and pooled wheel lineages.

| Lineage | Delayed sustained | Early sustained | Delayed only | Early only | Both | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1701 | 3/12 (8.9–53.2%) | 3/12 (8.9–53.2%) | 1 | 1 | 2 | 8 |
| 1702 | 1/12 (1.5–35.4%) | 4/12 (13.8–60.9%) | 1 | 4 | 0 | 7 |
| 1703 | 3/12 (8.9–53.2%) | 12/12 (75.8–100%) | 0 | 9 | 3 | 0 |

Parentheses give descriptive 95% Wilson intervals per schedule and lineage. They indicate uncertainty across fresh blocks with that lineage held fixed.

For each lineage in a block, d is early success minus delayed success, with each success coded as one. The contrast I = d(1703) − d(1701) measures how much more early support helped on 1703. The frozen primary rule required all three tests below.

| Test | Required | Observed | Decision |
| --- | ---: | ---: | --- |
| Net delayed wins on 1701 | ≥4 | 0 | Failed |
| Net early wins on 1703 | ≥4 | 9 | Passed |
| One-sided exact sign test for positive I | p ≤ 0.05 | p = 0.001953125 | Passed |

Nine blocks had I = +1 and three tied. None had the complete predicted reversal (+2), the opposite reversal (−2) or a negative contrast. Among nine nonzero blocks, all nine signs favored the predicted direction. Only one of 512 equally likely sign assignments under the conditional fair-sign null is at least this extreme. This tests a difference in schedule effects. The predicted reversal additionally required a meaningful advantage for delaying support on 1701, which was absent.

In block 692103, 1701 passed only with delayed support, while 1703 passed with either schedule. In 692102, both lineages passed only with early support. These cases illustrate why the contrast and the two separate margins answer different questions.

## Acquisition and persistence

A checkpoint passes when at least 35 of 300 groups of eight are entirely correct under full-vocabulary greedy decoding with the three matching evidence locations supplied, write–response alignment is at least 80%, and own D is positive. D measures half the change in the correct-minus-opposite logit margin when the model's own corrected scalar replaces its negation, averaged across 2,400 questions. The temporary training lookup was absent at every evaluation.

Acquired means a pass at one or more of updates 672, 1,152, 1,536 and 1,920. Retained counts those acquisitions that passed both late checks. Late onset counts first observed passes after 1,920. Sustained requires passes at 2,208 and 2,304. Three checks also requires a pass at 2,112. Reassigned is a separate endpoint test with alternate cue assignments. Each row contains 12 trajectories.

| Lineage | Start | Acquired | Retained | Late onset | Sustained | Three checks | Reassigned |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1701 | Delayed | 7 | 2 | 2 | 3 | 2 | 2 |
| 1701 | Early | 9 | 3 | 0 | 3 | 2 | 2 |
| 1702 | Delayed | 1 | 1 | 0 | 1 | 1 | 0 |
| 1702 | Early | 8 | 4 | 0 | 4 | 4 | 1 |
| 1703 | Delayed | 3 | 3 | 0 | 3 | 3 | 3 |
| 1703 | Early | 12 | 12 | 0 | 12 | 12 | 12 |

- **1701.** Eight early runs already passed at 672, but only one passed at withdrawal. Three eventually sustained. Six of the nine acquisitions missed the sustained criterion.
- **1702.** Early exposure increased observed acquisitions from one to eight. Four sustained, and just one passed at the reassigned endpoint.
- **1703.** Early exposure produced 84 passes in 84 observations across the seven ages. Every run solved at least 53 groups at every sampled age. Endpoint scores ranged from 53 to 115 groups with locations supplied and from 47 to 115 with reassigned cues. These are repeated observations of the same 12 trajectories.

### Endpoint means

All group counts are out of 300 at 2,304. Reversed negates the corrected scalar. Native uses ordinary attention. None of the 72 endpoints reached 35 native groups. The maximum was 16.

| Lineage | Start | Corrected | Alignment | Own D | Reversed | Native |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1701 | Delayed | 25.67 | 80.2% | 2.95 | 0.00 | 0.33 |
| 1701 | Early | 14.75 | 84.4% | 3.00 | 0.00 | 0.08 |
| 1702 | Delayed | 5.50 | 67.9% | 1.48 | 0.25 | 1.00 |
| 1702 | Early | 28.92 | 89.5% | 3.72 | 0.00 | 3.75 |
| 1703 | Delayed | 24.08 | 71.9% | 2.06 | 0.08 | 0.92 |
| 1703 | Early | 85.58 | 94.2% | 5.01 | 0.00 | 6.25 |

## Does choosing the schedule by lineage help?

The frozen rule from B delayed support on 1701 and started early on 1702 and 1703. The empirical reliability screen required at least 27/36 sustained outcomes overall and at least 6/12 per lineage. The totals below reuse the same 12 blocks.

| Rule | 1701 | 1702 | 1703 | Sustained | Reliable |
| --- | ---: | ---: | ---: | ---: | --- |
| Always delayed | 3 | 1 | 3 | 7/36 | No |
| Always early | 3 | 4 | 12 | 19/36 | No |
| Chosen by lineage | 3 | 4 | 12 | 19/36 | No |

The lineage rule beat always delayed in ten blocks and tied twice. It beat always early once, tied ten times and lost once. There is no observed aggregate gain from the added rule. The per-block totals and first observed passes are available in the scorecard. These prespecified secondary comparisons do not change the primary decision.

## Research implication

Use early-start 1703 as a controlled research setting for the next retrieval experiment. Its consistent response when shown relevant locations lets us ask whether a causal retrieval method can recover that behavior using only visible tokens. Compare ordinary attention, a fixed causal lookup and the corrected-location diagnostic on the same frozen models, then verify any gain on fresh cue assignments. Keep those three outcomes separate. Even perfect corrected pass rates would leave the native retrieval problem open.

Lineage includes both the frozen reader and its associated pooled wheel. This design cannot separate their contributions. Early support also lasts longer. The findings apply to the tested training distribution and fixed evaluation grammar. They do not establish performance on new lineages or the external benchmark.

## Verification and reproduction

The [runner](../dev_slm_liquid/v69c_train.py) used fresh seeds 692101–692112 paired in order with streams 692301–692312. Early began at update 1 and delayed at 673. The extra causal read averaged visible writes following previous occurrences of the most recent two tokens. Its weight was 0.75 while active through 1,536, then declined linearly to zero at 1,920. Both schedules trained for another 384 updates with ordinary attention. The two schedules used the same Core-only AdamW, clipping, depth, causal next-token loss and review cadence. Extra lookup arithmetic did not change the token budget.

Each trajectory used 2,304 × 32 × 59 = 4,349,952 prediction targets. Across 72 full trajectories the experiment used 165,888 updates and 313,196,544 targets. No trained prefix was shared and no trajectory was replaced. Training and evaluation ran separately on one RTX 3080 with three processes handling independent blocks or lineages.

The [evaluator](../dev_slm_liquid/v69c_eval.py) used four passes and gain 0.625. Each process reproduced the reference response of 3.7678862. A separate audit verified 1,728 snapshot records, 504 scored observations, 72 reassigned endpoints, the [decision rules](../dev_slm_liquid/v69c_rules.py) and the sign enumeration. Weights and data stay local. Use v6.9B's project inputs and a fresh output directory.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69c-repeat'
python -u -m dev_slm_liquid.v69c_train $tokenizer $root $wheels $out --workers 3
python -u -m dev_slm_liquid.v69c_eval $tokenizer $root $rescue $cache $probe $out "$out/results.json" --workers 3
python -m pytest -q tests/test_liquid_v69c_train.py tests/test_liquid_v69c.py tests/test_liquid_v69c_archive.py
```
