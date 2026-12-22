# Bi-Liquid BACA v6.9B — Earlier support helped acquisition, with uneven persistence

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen design](https://github.com/Renso0905/dev-slm/blob/68316848b869eecafe04ce2638074d40714eb118/docs/BI_LIQUID_V69B_PLAN.md) · [Manifest](../reports/bi_liquid_v69b_plan.json) · [Training checks](../reports/bi_liquid_v69b_replay.json) · [Results](../reports/bi_liquid_v69b.json)

**Starting at update 1 doubled the number of trajectories that passed at least once by withdrawal, from 5/12 to 10/12. Only 5/12 sustained the behavior, versus 3/12 with the delayed start.** The early schedule missed the frozen reliability and improvement criteria. The strongest sustained results came from different lineages under the two schedules. Keep **Bi-Liquid BACA v6.0 — 6M (Balanced)** as default.

![Every sampled checkpoint by lineage and lookup start, with the sustained decision for each trajectory](BI_LIQUID_V69B.svg)

## Primary result

The two schedules used the same 12 fresh starts and streams, four per reader and pooled wheel lineage. Delayed repeated the [v6.9 intervention](BI_LIQUID_V69.md) from update 673. Early added the same temporary read for the first 672 updates. Starting earlier also increased exposure. Both schedules ended support at update 1,920 and completed another 384 updates with ordinary attention.

| Frozen test | Required | Delayed | Early |
| --- | --- | ---: | ---: |
| Sustained success | ≥9/12 | 3/12 | 5/12 |
| Success by lineage, 1701 / 1702 / 1703 | ≥2/4 in each | 3 / 0 / 0 | 0 / 1 / 4 |
| Descriptive 95% Wilson interval | — | 8.9–53.2% | 19.3–68.0% |

Early won five pairs and lost three. Four pairs failed under both schedules. No pair succeeded under both. The net gain was **two** against a minimum of four. Under the prespecified fair-sign null, 93 of 256 possible assignments of the eight discordant signs give at least five early wins. The one-sided exact **p = 0.3633** exceeds 0.05. Neither schedule was reliable. Earlier exposure did not demonstrate a reliable improvement.

The inference treats the signs as independent conditional on these three fixed lineages. The intervals describe arm totals under a simple binomial model and ignore reader clustering. Each lineage contributed only four different initializations and streams. The experiment cannot estimate performance across new reader lineages.

## Acquisition and retention

A model passes a checkpoint when it solves at least 35 of 300 complete corrected groups, has at least 80% agreement between the sign of the evidence written and the sign preferred by its receiver, and has positive own D. Each group requires eight correct full-vocabulary greedy answers. D averages half the change in correct-minus-opposite logit margin when the model's corrected scalar replaces its negation. The primary outcome requires passes at both 2,208 and 2,304.

| Secondary outcome | Delayed | Early |
| --- | ---: | ---: |
| Passed at least once by 1,920 | 5/12 | 10/12 |
| Of those, passed both late checkpoints | 2/5 | 5/10 |
| First observed pass after withdrawal | 1/12 | 1/12 |
| Passed at 2,112, 2,208 and 2,304 | 2/12 | 5/12 |
| Passed at 2,304 with reassigned cues | 2/12 | 4/12 |

All five pairs that acquired by withdrawal under delayed support also did so under early support. Five more acquired only with early support. Of the ten early acquisitions, five failed the sustained screen. Acquisition here means the first **observed** pass. It does not date the exact learning event or imply uninterrupted retention. These descriptive outcomes cannot replace the frozen late decision.

### The lineage split

- **1701.** Three early models passed at 672. Two still passed at withdrawal and none passed at 2,112 or later. The delayed schedule sustained three, including one first observed at 2,112. Two of those three also passed on reassignment.
- **1702.** All four early models passed at 2,112. Only one passed at 2,208, and that one also passed at 2,304. None passed on reassignment. No delayed model passed at any sampled age.
- **1703.** All four early models passed at every sampled age from 672 onward. The same four passed on reassignment, solving 76, 105, 88 and 71 groups. No delayed model sustained the behavior. Two had passed before or at withdrawal.

These differences are exploratory. The same seed and stream were paired across schedules within each lineage, but different lineages used different seeds and streams. The results cannot isolate a reader or pooled wheel effect from the particular trajectories assigned to it.

## Trajectories

First pass is the earliest sampled update satisfying all three criteria. Arrows show corrected groups at 2,208 → 2,304. Native counts use ordinary attention at 2,304 in delayed / early order. A dash means no observed pass.

| Lineage | Seed | Delayed first | Early first | Delayed groups | Early groups | Native |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1701 | 691101 | 1152 | 672 | 1 → 20 | 1 → 1 | 0 / 0 |
| 1701 | 691104 | 1920 | 672 | 88 → 86 | 9 → 5 | 1 / 0 |
| 1701 | 691107 | 2112 | — | 53 → 42 | 5 → 3 | 1 / 0 |
| 1701 | 691110 | 1536 | 672 | 117 → 84 | 8 → 8 | 0 / 0 |
| 1702 | 691102 | — | 1152 | 1 → 0 | 77 → 40 | 1 / 1 |
| 1702 | 691105 | — | 1152 | 0 → 0 | 22 → 33 | 0 / 4 |
| 1702 | 691108 | — | 2112 | 0 → 1 | 8 → 12 | 0 / 0 |
| 1702 | 691111 | — | 672 | 2 → 3 | 19 → 43 | 0 / 3 |
| 1703 | 691103 | 1152 | 672 | 18 → 13 | 93 → 89 | 0 / 6 |
| 1703 | 691106 | — | 672 | 1 → 2 | 132 → 131 | 0 / 11 |
| 1703 | 691109 | 1920 | 672 | 7 → 4 | 78 → 80 | 0 / 7 |
| 1703 | 691112 | — | 672 | 2 → 1 | 88 → 93 | 0 / 2 |

### Response and retrieval

Means across 12 paired trajectories appear in delayed / early order. All evaluations omitted the temporary training read. Corrected scoring separately supplied the three matching demonstration locations. Reversed scoring negated the resulting scalar.

| Update | Passing counts | Corrected groups | Alignment | Own D | Reversed groups | Native groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 672 | 0 / 8 | 0.08 / 49.42 | 48.7% / 92.3% | −0.04 / 4.26 | 6.58 / 0 | 0.17 / 2.00 |
| 1,152 | 2 / 10 | 20.83 / 65.50 | 77.5% / 93.7% | 2.64 / 5.02 | 0.08 / 0 | 0.17 / 1.67 |
| 1,536 | 3 / 7 | 22.58 / 56.58 | 75.8% / 92.5% | 2.59 / 4.88 | 0 / 0 | 0.17 / 2.17 |
| 1,920 | 2 / 8 | 16.33 / 52.33 | 76.8% / 94.4% | 2.26 / 4.55 | 0.25 / 0 | 0.33 / 2.83 |
| 2,112 | 2 / 8 | 15.33 / 52.83 | 75.2% / 93.1% | 2.16 / 4.48 | 0.25 / 0 | 0.17 / 3.33 |
| 2,208 | 3 / 5 | 24.17 / 45.00 | 76.2% / 91.4% | 2.51 / 4.21 | 0.08 / 0 | 0.83 / 2.67 |
| 2,304 | 3 / 6 | 21.33 / 44.83 | 76.6% / 90.7% | 2.51 / 4.14 | 0.08 / 0 | 0.25 / 2.83 |

At 2,304 all 12 early models had positive D and 11 met the alignment threshold, yet only six solved enough groups. Median corrected groups were 36.5 for early and 3.5 for delayed. Ordinary attention solved at most 11 of 300 groups in any endpoint. The evidence response remains much stronger when the matching locations are supplied.

## Next test

Repeat the schedule comparison with fresh matcher seeds and play streams crossed across all three lineages. Use the same seed and stream within each block of six runs (three lineages × two schedules). Freeze the predicted reversal between 1701 and 1703 before training, keep 1702 in the analysis and count independent blocks when assessing replication. This would test whether the best start date depends on the inherited model or whether the reversal came from the small set of assigned trajectories. Keep the current default unchanged.

## Verification and reproduction

The [runner](../dev_slm_liquid/v69b_train.py) pinned all starts and streams before training. The temporary read averages visible writes following previous occurrences of the last two tokens. Its 0.75 weight stays fixed through 1,536 where a match exists and declines linearly to zero at 1,920. Both arms used the same standard Core-only AdamW, depth, clipping, causal next-token loss, batches and review cadence. Each received 2,304 × 32 × 59 = 4,349,952 targets. The earlier schedule adds arithmetic. Across 24 complete runs the experiment used 55,296 updates and 104,398,848 targets. No trajectories were replaced.

The [evaluator](../dev_slm_liquid/v69b_eval.py) used the v6.9 held panel of 2,400 questions, four passes and gain 0.625. It recovered the archived reference response of 3.7678862. A separate audit verified 576 snapshot records, 168 scored observations and 24 reassigned endpoints, and recomputed the exact test by enumerating sign assignments. Model checkpoints remain local.

Use v6.9's inputs and a fresh output directory.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69b-repeat'
python -u -m dev_slm_liquid.v69b_train $tokenizer $root $wheels $out
python -u -m dev_slm_liquid.v69b_eval $tokenizer $root $rescue $cache $probe $out "$out/results.json"
python -m pytest -q tests/test_liquid_v69b_train.py tests/test_liquid_v69b.py tests/test_liquid_v69b_archive.py
```
