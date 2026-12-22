# Bi-Liquid BACA v6.8E — Does switching at 960 reproduce the evidence response?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Prospective plan](BI_LIQUID_V68E_PLAN.md) · [Discovery](BI_LIQUID_V68D.md) · [Training](../dev_slm_liquid/v68e_train.py) · [Scoring](../dev_slm_liquid/v68e_eval.py) · [Scorecard](../reports/bi_liquid_v68e.json)

**Switching at 960 produced zero strong 6301 evidence responses in four fresh trials.** It averaged 1.25 corrected groups out of 300, down from 69 on the discovery stream. Even preserving the exact successful training sequence through update 1,152 gave just 1.46 groups on average. Strong evidence responses emerged twice elsewhere, at different switch times on different streams.

![Late corrected group means and endpoint agreement for all sixteen continuations](BI_LIQUID_V68E.svg)

## The four paired tests

The unit of replication is a new training stream. All 16 runs use the same seed 6301 initialization, reader 1701 and original rehearsal history up to their respective switches. We fixed the plan in [commit 1f93d4f](https://github.com/Renso0905/dev-slm/commit/1f93d4fe182506dcd5116d5337754433ac45f7fd) before training. For each fresh stream, we compared four histories.

| Arm | 673–960 | 961–1,152 | 1,153–2,304 |
|---|---|---|---|
| 672 | Fresh | Fresh | Fresh |
| 960 | Historical | Fresh | Fresh |
| 1,152 | Historical | Historical | Fresh |
| Block | Historical | Original 680201 | Fresh |

All runs use historical batches through 672. Each batch takes its original absolute position. The 960 versus 672 contrast changes only updates 673–960. The 960 versus 1,152 and Block versus 960 contrasts each change only updates 961–1,152. Comparing Block with the discovery trajectory holds the entire fit through 1,152 fixed and varies only subsequent training.

### Primary result

Every entry is a mean count of complete corrected groups out of 300 over the same seven samples, every 96 updates from 1,728 to 2,304 inclusive. Each group requires eight correct full-vocabulary greedy answers on the reserved panel. The corrected diagnostic supplies the three matching demonstration locations for the final read. Differences use unrounded means. A timing win requires 960 to strictly beat both neighbors on the same stream.

| Fresh stream | 672 | 960 | 1,152 | Block | 960 − 672 | 960 − 1,152 | Block − 960 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680501 | 0.00 | 0.00 | 0.00 | 1.86 | +0.00 | +0.00 | +1.86 |
| 680502 | 1.86 | 4.00 | 53.57 | 1.71 | +2.14 | -49.57 | -2.29 |
| 680503 | 96.57 | 0.71 | 0.14 | 0.29 | -95.86 | +0.57 | -0.43 |
| 680504 | 0.00 | 0.29 | 0.00 | 2.00 | +0.29 | +0.29 | +1.71 |
| **Mean** | 24.61 | 1.25 | 13.43 | 1.46 | -23.36 | -12.18 | +0.21 |

The 960 arm tied both neighbors on 680501, lost to 1,152 on 680502 and lost to 672 on 680503. Its only win was on 680504, where the seven corrected counts were 0, 0, 0, 0, 0, 1 and 1. This is a win by 0.29 groups against two zero means. Each large advantage for a neighboring switch came from a single stream.

Preserving the original 192 batches changed the mean by +0.21 groups relative to 960. It helped twice and hurt twice. Every Block arm shared the original state through 1,152, yet the best of the four means was 2.00. This isolates a dependence on subsequent batches in the discovery trajectory. The result does not identify a particular example or a universally successful switch time.

We also set a descriptive screen for a strong reproduction before scoring. It requires a mean of at least 34.5 corrected groups (half the discovery mean of 69), endpoint agreement of at least 80% and a positive signed response D. These thresholds describe this experiment. The four streams are too few to establish a population success rate. The seven measurements per fit are correlated.

## What the models learned

Agreement measures whether the mean evidence write has the sign preferred by the receiver under forced +1 and −1 reads. D is the average of (M(c) − M(−c)) / 2 for corrected read c and correct-minus-opposite logit margin M. Positive D indicates support for the right direction. Another word can still win. Native uses the model's own attention. Reversed flips the sign of the corrected read. Reassigned uses the v6.8A cue reassignment with corrected locations. Every group count below is out of 300 at update 2,304.

| Stream | Arm | Agreement | D | Corrected | Reversed | Reassigned | Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680501 | 672 | 46.1% | -0.135 | 0 | 0 | 0 | 0 |
| 680501 | 960 | 51.0% | 0.019 | 0 | 0 | 0 | 0 |
| 680501 | 1,152 | 48.5% | -0.064 | 0 | 1 | 0 | 0 |
| 680501 | Block | 54.8% | 0.480 | 9 | 0 | 7 | 0 |
| 680502 | 672 | 64.5% | 1.407 | 9 | 0 | 3 | 0 |
| 680502 | 960 | 60.3% | 0.780 | 3 | 0 | 2 | 0 |
| 680502 | 1,152 | 90.9% | 4.675 | 70 | 0 | 43 | 3 |
| 680502 | Block | 58.3% | 1.078 | 4 | 0 | 2 | 0 |
| 680503 | 672 | 92.4% | 4.926 | 71 | 0 | 46 | 5 |
| 680503 | 960 | 60.3% | 0.425 | 4 | 0 | 2 | 0 |
| 680503 | 1,152 | 53.4% | 0.112 | 1 | 0 | 0 | 0 |
| 680503 | Block | 50.5% | 0.077 | 1 | 0 | 0 | 0 |
| 680504 | 672 | 49.6% | -0.125 | 0 | 0 | 4 | 0 |
| 680504 | 960 | 51.8% | 0.133 | 1 | 3 | 0 | 0 |
| 680504 | 1,152 | 46.5% | -0.096 | 0 | 0 | 0 | 0 |
| 680504 | Block | 54.9% | 0.391 | 5 | 1 | 6 | 0 |

Only two arms passed the strength screen. Both gave 100% correct ordering of opposite evidence pairs, opposite signs on about 90% of pairs, agreement above 90% and zero complete groups when the evidence sign was reversed. Their high corrected scores persisted in part on reassigned cues. Native retrieval solved just three and five groups, respectively.

- On **680502**, keeping the historical batches for updates 961–1,152 raised the late mean from 4.00 to 53.57. The successful fit scored 0, 10, 82, 73, 98, 42 and 70 groups.
- On **680503**, taking fresh batches at updates 673–960 raised the late mean from 0.71 to 96.57. The successful fit scored 117, 134, 68, 83, 141, 62 and 71. Its 960 counterpart still ordered 99.8% of opposite pairs correctly at the endpoint, yet only 51.9% had opposite signs and agreement was 60.3%. Ordering alone was insufficient.

### Exploratory check of recurrence

After observing a strong response outside the 960 arm, we [swapped the recurrent block](../dev_slm_liquid/v68e_swaps.py) between checkpoints. For every fit passing the strength screen we used its first late sample with at least 35 corrected groups and the immediately preceding 96-update checkpoint. We also took its stream's 960 arm at the same ages. The selected intervals make this an exploratory check. [All reciprocal swaps](../reports/bi_liquid_v68e_swaps.json) used frozen models.

Recovery is the fraction of the receiver's D increase obtained by moving the late recurrence alone into the early receiver. Removal is the fraction lost by putting the early recurrence back into the late receiver. For each fraction, both models take the same evidence, first early and then late. Full D uses each model's own read. We omit fractions for weak controls because their receiver changes can be small or negative.

| Stream | Arm | Interval | Corrected | Full D | Recovery, early / late read | Removal, early / late read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 680502 | 1,152 | 1,824–1,920 | 10 → 82 | 1.060 → 4.315 | 54% / 55% | 78% / 75% |
| 680502 | 960 | 1,824–1,920 | 1 → 4 | 0.606 → 0.456 | — | — |
| 680503 | 672 | 1,632–1,728 | 0 → 117 | 0.120 → 5.011 | 43% / 43% | 82% / 80% |
| 680503 | 960 | 1,632–1,728 | 0 → 0 | 0.021 → 0.005 | — | — |

With the earlier read fixed, transferring the late recurrence increased D by 1.161 and 1.153 in the two strong fits. The same intervention at the same ages in the matched 960 fits increased D by only 0.020 and 0.009. Restoring the earlier recurrence removed 75–82% of the receiver improvement in the strong fits. The reverse transfer recovered 43–55%. Both cases resemble the partial recovery in the [6301 discovery](BI_LIQUID_V68D.md). Neither meets the [original 6302 criterion](BI_LIQUID_V68.md) requiring at least 70% in both directions with both reads. The recurrent block contributed substantially and depended on other changes in the model.

### Checks and limits

We regenerated the historical prefix once through 1,344 and matched every archived 96-update checkpoint and loss block. Each branch restored its own weights and full AdamW state, retained the original absolute learning-rate schedule and trained to 2,304. The four Block branches reproduced the original checkpoint fingerprints and loss blocks at 1,056 and 1,152, plus the evaluation at 1,152. The scorecard includes fingerprints of each batch interval and training snapshot. Every generated stream passed the coherent-game checks.

We separately ran the frozen evaluator on the v6.8D switch-960 checkpoints. All eight reserved evaluations, the reassigned endpoint and the 1,728 transition measurements matched the originals on the checked metrics. That positive control recovered 69 mean corrected groups, 92.4% final agreement and 58 corrected groups at the endpoint. The discovery run contributes no observations to the fresh means.

Training used causal next-token loss only. Each complete trajectory saw 4,349,952 targets. The actual compute comprised 1,344 historical updates plus 21,888 continuation updates, or 43,862,016 training targets. No new reader, model initialization, remapping stage or task grammar was tested. The reassignment reuses questions and targets. All evaluation labels and matching locations stayed out of training.

## Decision

Keep **Bi-Liquid BACA v6.0 — 6M (Balanced)** as the default.

**Proposed v6.8F.** Test whether each successful history depends on the later batches it encountered. Cross three states at update 1,152 with the five remaining streams. The states are the original historical prefix, the v6.8D 960 prefix with the 680201 block, and the 680503 switch-672 prefix. The five continuations are 680201 and 680501–680504. The first two rows already exist across v6.8D and v6.8E. The third has only its 680503 continuation. Four new matched continuations would complete the comparison. Since the three histories were selected for success, use additional unseen streams for any subsequent estimate of reliability.

## Reproduction

Use the original CUDA environment and fresh output paths. The inputs are the tokenizer, v4.9 reader root, wheel directory, v6.3 rescue controls, v6.5 rehearsal archive and filtered story cache used in v6.8D. The training module updates the weights. Evaluation uses four passes and input gain 0.625 with frozen checkpoints.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v68e-repeat'
python -u -m dev_slm_liquid.v68e_train $tokenizer $root $wheels $rescue $replay $out
python -u -m dev_slm_liquid.v68e_eval $tokenizer $root $rescue $cache $out "$out/results.json"
python -u -m dev_slm_liquid.v68e_swaps $tokenizer $root $rescue $cache $out "$out/results.json" "$out/swaps.json"
python -m pytest -q tests/test_liquid_v68e.py
```

In the JSON, `paired` holds the prespecified contrasts and `records` holds the traces. Update 1,632 is a diagnostic baseline excluded from the primary statistic. The `first` and `recurrence` swaps use that branch's own 1,632 background. At 1,728 and 2,304, `receiver` holds just the earlier read fixed. These are exploratory diagnostics.
