# Bi-Liquid BACA v6.8F — Does the 672 history transfer to other continuations?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.8E](BI_LIQUID_V68E.md) · [Training](../dev_slm_liquid/v68f_train.py) · [Evaluation](../dev_slm_liquid/v68f_eval.py) · [Scorecard](../reports/bi_liquid_v68f.json)

**The 672 history produced a late response in all four additional runs. None reproduced the sustained strength of the discovery run.** The four runs averaged 22.61 corrected groups out of 300 across seven checkpoints, compared with 96.57 at discovery. Three reached 83–87% agreement and 50–52 corrected groups at the endpoint. The fourth reached 68.2% and 24 groups. Ordinary attention solved just two or three groups per run.

![Three rehearsal histories by five continuations and all seven late observations for the 672 history](BI_LIQUID_V68F.svg)

## What stayed fixed

All 15 trajectories start with seed 6301 and frozen reader 1701. Each row of the comparison fixes the training history through update 1,152, including model weights and AdamW state. Each column supplies the identical ordered batches at updates 1,153–2,304 across the three histories.

| History | Through 672 | 673–960 | 961–1,152 | Discovery continuation |
|---|---|---|---|---|
| Historical | 6301 | 6301 | 6301 | 680502 |
| 960 | 6301 | 6301 | 680201 | 680201 |
| 672 | 6301 | 680503 | 680503 | 680503 |

The 960 row uses the v6.8E **Block** condition. The 672 row also fixes one specific sequence after its switch. Testing different sequences beginning at 673 would change the history. The four additions use continuation streams already evaluated with other histories. They are new combinations within one reader and initialization.

## Matched results

Each number is the mean corrected group count over updates 1,728, 1,824, 1,920, 2,016, 2,112, 2,208 and 2,304. A complete group needs all eight full-vocabulary greedy answers correct. The corrected diagnostic supplies the three matching demonstration locations for the final evidence read. Bold marks the discovery that led us to select each history.

| History | 680201 | 680501 | 680502 | 680503 | 680504 | Mean excluding own discovery |
|---|---:|---:|---:|---:|---:|---:|
| Historical | 0.00 | 0.00 | **53.57** | 0.14 | 0.00 | 0.04 |
| 960 | **69.00** | 1.86 | 1.71 | 0.29 | 2.00 | 1.46 |
| 672 | 19.29 | 29.00 | 16.86 | **96.57** | 25.29 | 22.61 |
| 672 minus historical | +19.29 | +29.00 | −36.71 | +96.43 | +25.29 | — |
| 672 minus 960 | −49.71 | +27.14 | +15.14 | +96.29 | +23.29 | — |

The final column omits a different stream in each row. Use the paired differences above for direct comparisons. On 680501 and 680504, the two continuations outside all three discovery runs, the 672 history led both alternatives. Its mean on these two was 27.14 against 1.93 for 960 and zero for the historical prefix. On 680201 and 680502 the original winning histories kept their advantage. No single history was best across all columns.

We retained the [v6.8E strength screen](BI_LIQUID_V68E_PLAN.md) of at least 34.5 mean corrected groups, at least 80% final write–response agreement and positive final D. The threshold of 34.5 was set from the original v6.8D mean of 69. **All four new means fell below 34.5.** Each of the three histories passed only with its own discovery continuation. The repeated checkpoints within a trajectory are correlated and do not add independent trials.

## A later rise in evidence use

The following four runs share the exact 672 history through update 1,152. Agreement measures how often the mean matching evidence write has the sign preferred under forced unit reads. D averages (M(c) − M(−c)) / 2, where M is the correct-minus-opposite logit margin and c is the corrected scalar read. Reversed flips its sign. Reassigned uses the existing v6.8A cue reassignment with corrected locations. Native uses ordinary attention.

| Continuation | First late sample ≥35 groups | End agreement | D | Corrected | Reversed | Reassigned | Native |
|---|---:|---:|---:|---:|---:|---:|---:|
| 680201 | 2,112 | 68.2% | 2.163 | 24 | 3 | 11 | 3 |
| 680501 | 2,112 | 82.8% | 3.877 | 52 | 0 | 41 | 3 |
| 680502 | 2,208 | 86.9% | 3.712 | 50 | 0 | 42 | 3 |
| 680504 | 2,112 | 85.4% | 4.105 | 51 | 0 | 39 | 2 |

All four had zero corrected groups at 1,728 and 1,824. The average rose to 46.75 at 2,112 and 55 at 2,208, then fell to 44.25 at 2,304. The discovery run already had 117 at 1,728. The four new runs first reached 35 groups at sampled ages 384–480 updates later. This crossing is a descriptive timing measure selected after seeing results. It cannot replace the seven-checkpoint criterion.

The three higher-agreement endpoints ordered both directions correctly in 100% of opposite pairs, with opposite evidence signs on 83.7–85.8% of pairs. Agreement was also above 80% on reassigned cues. The reassignment shares the underlying grammar, questions and targets. It checks cue dependence within this task. The narrow native scores show how little of this capability is available unaided.

## Does recurrence account for the late rise?

We [swapped the recurrent block](../dev_slm_liquid/v68f_swaps.py) from the first late sample reaching 35 groups into the previous 96-update checkpoint, then ran the reverse swap. For each evidence source we held the read fixed. Recovery divides the gain from the later block alone by the full receiver gain. Removal divides the loss from restoring the earlier block by the same gain. The entire receiver includes the prefix outputs, question features, recurrent block and output projection. [Swap scorecard](../reports/bi_liquid_v68f_swaps.json)

| Continuation | Interval | Corrected groups | Recovery with early / late read | Removal with early / late read |
|---|---|---:|---:|---:|
| 680201 | 2,016–2,112 | 27 → 41 | 29% / 30% | 27% / 28% |
| 680501 | 2,016–2,112 | 2 → 84 | 52% / 49% | 77% / 75% |
| 680502 | 2,112–2,208 | 11 → 57 | 63% / 62% | 82% / 80% |
| 680504 | 2,016–2,112 | 13 → 51 | 71% / 74% | 88% / 88% |

Only 680504 cleared the [v6.8A](BI_LIQUID_V68.md) 70% recurrence criterion in both directions with both reads. This is exploratory because we chose the intervals from the observed group counts. In particular, the 680201 receiver already had substantial evidence sensitivity at the start of its interval. These swaps measure the change during that interval only.

## Verification and decision

The [v6.8D](../reports/bi_liquid_v68d.json) and [v6.8E](../reports/bi_liquid_v68e.json) scorecards supplied 11 cells. We verified their prefix and suffix hashes against regenerated batches and checked that each history had one checkpoint fingerprint at 1,152. We rebuilt the 672 history once, reproducing each recorded 96-update loss and fingerprint through 1,152. Each continuation restored identical first and second moments, counters, weights and random states. The schedule retained the absolute step. The four trajectories each saw 4,349,952 targets. With one shared replay the new work used 5,760 updates and 10,874,880 actual training targets. Training used causal next-token loss only. Labels and location masks entered frozen evaluation only.

Keep **Bi-Liquid BACA v6.0 — 6M (Balanced)** as the default. Treat the 672 history as a candidate for producing a delayed response. Four selected continuations cannot establish its reliability on unseen streams or other readers.

**Proposed v6.8G.** Compare these same three histories under four previously unused continuations, with the same budget. Retain the seven-sample screen. Before training, specify a separate delayed-response measure requiring at least 35 corrected groups, 80% agreement and positive D at both 2,208 and 2,304. Keep the 1,632 baseline, all late checkpoints, reassignment and native controls. This would test the observed late pattern prospectively.

## Reproduction

Use a fresh output directory and the tokenizer, v4.9 reader root, wheel directory, v6.3 rescue controls, v6.5 rehearsal archive and filtered story cache from v6.8E. The training command updates weights. The other two commands use frozen models at four passes and input gain 0.625.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v68f-repeat'
python -u -m dev_slm_liquid.v68f_train $tokenizer $root $wheels $rescue $replay $out
$score = @($tokenizer, $root, $rescue, $cache, $out, "$out/results.json")
python -u -m dev_slm_liquid.v68f_eval @score
python -u -m dev_slm_liquid.v68f_swaps @score "$out/swaps.json"
python -m pytest -q tests/test_liquid_v68f.py
```

In the scorecard, `matrix` contains all 15 cells, `records` contains the four additional traces and `stats` contains the paired differences and means excluding discovery. The historical row is keyed by `1152`. In the swap scorecard, 0 is the earlier checkpoint and 1 the later one. The five indices specify evidence, prefix, question, recurrence and projection.
