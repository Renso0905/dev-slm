# Bi-Liquid BACA v6.9I — Worst-case protection replicated on fresh trajectories

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen protocol](https://github.com/Renso0905/dev-slm/blob/ca9e2b6752ed3e62fade79ed05bff10e229ec387/docs/BI_LIQUID_V69I_PLAN.md) · [Manifest](../reports/bi_liquid_v69i_plan.json) · [Training records](../reports/bi_liquid_v69i_replay.json) · [Results](../reports/bi_liquid_v69i.json) · [Original study](BI_LIQUID_V69H.md)

**The replication passed at the required 9/12.** All 12 fresh trajectories counted. Equal weighting per distinct starting symbol raised the mean worst-case automatic score from 78.88 to 89.96 complete groups out of 300. Ten trajectories cleared the overall five-group margin at both ages in both views. Nine sustained that margin in every randomized order. All 12 stayed within the two-group tolerance on balanced evidence.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** This experiment trained independent matchers on fresh streams using the same inherited 1703 reader and pooled wheel. The result supports a retrieval improvement on that lineage. It leaves substantial variation in absolute performance, including one trajectory that solved almost no complete groups.

![Fresh trajectories, automatic minimum scores for each order and the smallest gains across both ages and views](BI_LIQUID_V69I.svg)

## What replicated

| Requirement at both ages | Automatic | Final only | Joint | H joint |
| --- | ---: | ---: | ---: | ---: |
| Overall minimum gains at least five groups | 10/12 | 10/12 | 10/12 | 12/12 |
| Every order's minimum gains at least five | 10/12 | 9/12 | 9/12 | 9/12 |
| No balanced panel loses more than two | 12/12 | 12/12 | 12/12 | 12/12 |
| All requirements | **10/12** | **9/12** | **9/12** | **9/12** |

For each checkpoint and method we took its own minimum score over three choices of frequent symbol and five randomized orders. The minimum can occur on different panels for each method. We also compared the two minima over the three symbols separately for each order. Automatic retrieval applies the rule throughout the sequence. The final-only diagnostic changes the last read with the ordinary attention prefix frozen.

| Mean over 24 fresh checkpoints | Equal per example | Equal per start | Gain |
| --- | ---: | ---: | ---: |
| Automatic minimum over 15 skewed panels | 78.88 | 89.96 | +11.08 |
| Final-only minimum over 15 skewed panels | 78.75 | 90.12 | +11.38 |
| Groups solved on all 15 panels, automatic | 57.96 | 82.46 | +24.50 |
| Groups solved on all 15 panels, final only | 58.04 | 82.50 | +24.46 |

The last two rows intersect the identities of the groups solved across all skewed conditions. The score improved on this stricter measure too. H's automatic minimum gain was +14.46. Both the models and the question set changed, so the difference between studies cannot be assigned to either factor alone.

## Where the criterion failed

- **698101** solved only 0–2 complete groups per skewed panel at update 2,304 with automatic per-start weighting. Its worst score was zero under both weighting methods. Final-only per-start weighting also solved just 1–2 groups per panel. Its final 96-update mean training loss was 3.0325, compared with 2.7941–2.8249 for the other 11. This is descriptive and did not affect inclusion.
- **698104** achieved a high automatic minimum of 117 groups at 2,304, up from 110. Its final-only gain in order five was four groups, one short of the required margin.
- **698110** had a final automatic minimum of 94 groups, up from 91. The gain in order two was zero. Other orders also missed the five-group threshold.

These outcomes distinguish protection against skew from overall ability. The primary decision uses the same 12 trajectories throughout, with no readiness screen. Passing requires improvement, so a high absolute score alone cannot qualify a trajectory.

## Presentation order and repeated symbols

| Order | Per-example minimum | Per-start minimum | Mean gain | Checkpoints gaining at least five |
| --- | ---: | ---: | ---: | ---: |
| 1 | 79.96 | 91.00 | +11.04 | 22/24 |
| 2 | 80.50 | 92.04 | +11.54 | 21/24 |
| 3 | 80.92 | 91.71 | +10.79 | 21/24 |
| 4 | 80.33 | 91.71 | +11.38 | 21/24 |
| 5 | 80.67 | 91.79 | +11.12 | 21/24 |

Across 120 automatic order-level comparisons, 116 minima improved, four tied and none fell. Of those 120, 106 gained at least five groups. The final-only counts were 118 improvements, two ties and 104 gains of at least five. These are repeated measurements on 12 trajectories. Means and differences are rounded separately.

| Assignment | Per example | Per start | Mean gain | Improved / tied / declined |
| --- | ---: | ---: | ---: | ---: |
| Frequent first symbol | 86.73 | 92.41 | +5.67 | 99 / 8 / 13 |
| Frequent second symbol | 89.13 | 94.17 | +5.03 | 97 / 4 / 19 |
| Frequent third symbol | 81.26 | 92.83 | +11.57 | 116 / 4 / 0 |
| Balanced | 93.47 | 93.45 | −0.02 | 1 / 116 / 3 |

The table compares identical panels under automatic retrieval. Although order-level minima never declined, 32 of 360 individual skewed comparisons declined. Ordinary learned attention averaged 11.12 groups on skewed panels. On balanced evidence the final-only logits agreed exactly.

**The secondary identity test failed.** The third symbol was uniquely worst under per-example automatic retrieval 72 times out of 120, with 19 additional ties for worst. Only 1/12 trajectories put it at least five groups below both alternatives throughout both ages and views. With per-start weighting, zero did. The scorecard records all worst symbols including ties.

## Training and verification

The [input builder](../dev_slm_liquid/v69i_inputs.py) pinned seeds 698101–698112 paired in order with streams 698301–698312. All 12 used the [same training function as C](../dev_slm_liquid/v69b_train.py) with independent fresh matchers and empty optimizers. The 0.75 temporary lookup began on the first update, stayed at full weight through 1,536, and declined linearly to zero at 1,920. Core-only AdamW, learning rate schedule, clipping, review cadence and causal next-token loss matched C. The budget was 2,304 × 32 × 59 = 4,349,952 targets per trajectory. Across all 12 this was **27,648 updates and 52,199,424 targets**. No trajectories were replaced or retried.

The [runner](../dev_slm_liquid/v69i_train.py) completed the full cohort before evaluation. The [evaluator](../dev_slm_liquid/v69i_eval.py) reloaded and fingerprinted all 288 snapshots. Only the 24 prescribed snapshots at updates 2,208 and 2,304 entered scoring. It used H's four passes, gain 0.625, reads and [decision rules](../dev_slm_liquid/v69h_rules.py).

Each panel has 300 groups of eight greedy full-vocabulary answers. The test used 48,000 distinct prompts with no cue-stripped display overlap with D–H. The question generator redrew 17 candidate layouts before training. Independent checks verified the matched moves, weights and targets, all 480 checkpoint-panel evaluations, 2,400 group masks and all 48 checkpoint-view comparisons. Training data and weights remain local.

## Recommended v6.9J

Investigate why 698101 performed poorly. Freeze a comparison of the saved learning histories across all 12 seeds. Locate when its training loss and supplied-location response diverged, and test whether the deficit preceded or followed lookup withdrawal. A later matched swap of matcher initialization and training stream could then test which factor contributes to the failure. Do not omit the weak trajectory from replication results.

## Reproduction

Use C's tokenizer, v4.9 model directory, pooled wheels, rescue directory and filtered cache. The checked-in manifest is the frozen input. Use a fresh local output directory.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69i-repeat'
python -u -m dev_slm_liquid.v69i_train $tokenizer $root $wheels $out --workers 3
python -u -m dev_slm_liquid.v69i_eval $tokenizer $root $rescue $cache $out "$out/results.json"
python -m pytest -q tests/test_liquid_v69i_train.py tests/test_liquid_v69i_eval.py tests/test_liquid_v69i_archive.py
```
