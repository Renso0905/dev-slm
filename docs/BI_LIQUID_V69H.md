# Bi-Liquid BACA v6.9H — Equal weighting raised the worst score across five orders

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen protocol](https://github.com/Renso0905/dev-slm/blob/e1a7801a86e7ebecdeb28cb0483568bdbde94ce3/docs/BI_LIQUID_V69H_PLAN.md) · [Manifest](../reports/bi_liquid_v69h_plan.json) · [Scorecard](../reports/bi_liquid_v69h.json) · [v6.9G](BI_LIQUID_V69G.md)

**The primary test passed at the threshold of 9/12 trajectories.** In automatic retrieval, equal weighting per starting symbol raised the mean worst score from 69.29 to 83.75 complete groups out of 300. All 12 trajectories gained at least five groups on their overall minimum and preserved balanced performance within tolerance. Nine also cleared the five-group margin **in every order**, at both ages and in both views.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** H uses the same selected early-start 1703 research trajectories as G. No weights changed and no training targets were consumed.

![Per-order minimum automatic scores and the smallest improvement per trajectory across ages and views](BI_LIQUID_V69H.svg)

## What was tested

Each prompt contained six relevant demonstrations and six competitors that shared one cue and indicated the opposite direction. One source symbol occurred four times and each other symbol once. We rotated the frequent symbol through the three positions on each wheel. A fourth assignment showed each symbol twice. We shuffled the demonstrations five times per underlying question, using the same order across assignments and opposite plays. Each complete group required all eight answers correct.

The [evaluator](../dev_slm_liquid/v69h_eval.py) compared equal weight per matching example with equal total weight per distinct start, using every matching write. Both use the visible two-token key. Automatic retrieval applies the rule at every position. The final-only diagnostic holds the native prefix fixed and changes just the final read.

For each checkpoint and view, we computed **each method's own minimum** across the 15 skewed panels. The two minima can occur on different panels. The per-order test repeats that comparison over just the three repeated symbols in each order. We never chose a panel because one method did poorly on it and then measured only the other method's gain on that panel.

## Frozen decision

| Requirement at both ages | Automatic | Final only | Same trajectories in both |
| --- | ---: | ---: | ---: |
| Overall minimum gains at least 5 groups | 12/12 | 12/12 | 12/12 |
| Every order's minimum gains at least 5 | 9/12 | 10/12 | 9/12 |
| Every balanced panel loses at most 2 | 12/12 | 12/12 | 12/12 |
| All three requirements | 9/12 | 10/12 | **9/12** |

All shortfalls occurred at update 2,304. Seed 692101 gained four groups in order 5 under automatic retrieval. Seed 692109 gained four in order 1 in both views. Seed 692111 gained four in order 3 under automatic retrieval and three in order 4 in both views. All other per-order comparisons met the margin.

| Order | Per-example minimum | Per-start minimum | Paired gain | Checkpoints gaining at least 5 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 71.54 | 86.04 | +14.50 | 23/24 |
| 2 | 71.96 | 86.12 | +14.17 | 24/24 |
| 3 | 71.21 | 85.62 | +14.42 | 23/24 |
| 4 | 71.29 | 85.17 | +13.88 | 23/24 |
| 5 | 71.33 | 85.79 | +14.46 | 23/24 |

Each row averages the automatic minima over the three symbols at each of 24 checkpoints. Gains are computed before rounding. All 120 order-level minima increased and 116 met the five-group margin. These repeated observations represent 12 trajectories.

| Summary over the 15 skewed panels | Per example | Per start | Difference |
| --- | ---: | ---: | ---: |
| Automatic minimum | 69.29 | 83.75 | +14.46 |
| Final-only minimum | 69.29 | 83.88 | +14.58 |
| Same groups solved on every panel, automatic | 48.67 | 75.54 | +26.88 |
| Same groups solved on every panel, final only | 48.67 | 75.54 | +26.88 |

The intersection counts only group identities solved across every order and assignment. A method can have a high minimum score while solving different groups on different panels. Here the improvement also carried over to the intersection. On the balanced control, automatic retrieval averaged 87.81 groups per example and 87.79 per start. Two of 120 comparisons lost one group each. The rest tied. The final-only logits on balanced evidence were identical.

## Symbol identity and order

| Frequent wheel symbol | Per example | Per start | Mean gain | Improved / tied / declined |
| --- | ---: | ---: | ---: | ---: |
| First | 81.36 | 86.83 | +5.47 | 103 / 3 / 14 |
| Second | 83.54 | 88.44 | +4.90 | 90 / 6 / 24 |
| Third | 71.97 | 86.97 | +14.99 | 120 / 0 / 0 |

These are matched automatic comparisons on identical panels. Equal weighting raised the minimum even though scores fell on 38 of 360 individual skewed comparisons. The average gain was largest when the third wheel symbol repeated. With per-example weighting that assignment was uniquely worst in 91/120 order-level comparisons and tied for worst in another nine. Its mean score ranged from 71.54 to 72.38 across orders, below the first symbol's 81.00–81.62 and the second's 83.12–83.83.

**The secondary identity test failed.** Only 4/12 trajectories placed the third symbol at least five groups below both alternatives in every order, age and view with per-example weighting. Zero did with per-start weighting. The pattern in the means does not identify a universal weakest symbol. Ordinary attention averaged 9.88 groups across the skewed panels.

## Scope and next test

G required gains on average in both 3:1:1 and 4:1:1. That test failed. H prospectively tested a different claim on new prompts with six matches, using minima under 4:1:1 and a balanced control. The result applies to the sampled layouts, visible-key grammar and frozen cohort. It does not establish generalization to new trajectories or learned retrieval.

**Recommended v6.9I** — Replicate the worst-case test on fresh independent 1703 trajectories trained with the same early schedule and token budget. Include every completed trajectory without selecting for corrected performance. Lock the same thresholds and fresh questions before training. This would test whether the protection extends beyond the 12 trajectories used to develop the read rule.

## Verification and reproduction

The [generator](../dev_slm_liquid/v69h_panels.py) locked five order streams and 48,000 distinct prompts with no overlaps against the cue-stripped D–G questions. Independent checks verified 9,600 matched question and assignment combinations across orders, including all targets, move multisets and final weights. The runner checked 24 frozen snapshots, replay, model fingerprints, balanced identities and finite logits. A second calculation reconstructed all 2,400 group masks, 48 checkpoint-view comparisons and [decisions](../dev_slm_liquid/v69h_rules.py). The scorecard retains group identities. The least significant bit is group zero.

Use G's local tokenizer, v4.9 model directory, rescue directory, filtered cache and v6.9C 1703 checkpoint directory. Four passes and gain 0.625. No model weights or data are committed.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69h-repeat'
New-Item -ItemType Directory -Path $out
python -u -m dev_slm_liquid.v69h_eval $tokenizer $root $rescue $cache $origin "$out/results.json"
python -m pytest -q tests/test_liquid_v69h.py tests/test_liquid_v69h_archive.py
```
