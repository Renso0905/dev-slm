# Bi-Liquid BACA v6.9E — One example leaves a large gap even with the right location

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen design](https://github.com/Renso0905/dev-slm/blob/8f6ee27c4da43c66df78d77f92e180bb68462f2f/docs/BI_LIQUID_V69E_PLAN.md) · [Manifest](../reports/bi_liquid_v69e_plan.json) · [Scorecard](../reports/bi_liquid_v69e.json) · [v6.9D](BI_LIQUID_V69D.md)

**Robust transfer failed.** The frozen rule required the same nine of 12 trajectories to pass both tests at both ages in all nine conditions. Nine passed the retrieval test throughout. Zero passed the evidence-use test throughout. The failure was confined to one relevant demonstration. With three or five, all 12 passed both tests at every level of competition.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** This is a frozen 3M research cohort selected for strong corrected performance in v6.9C. No training targets were consumed.

![Group scores and joint passes for the nine conditions](BI_LIQUID_V69E.svg)

## What changed

The [generator](../dev_slm_liquid/v69e_panels.py) created 300 new groups using seed 694101. Each group combined four queries with two opposite plays. Source-to-target wheel pairings differ from D even after stripping cues. The new questions also use randomized move orders and a checkerboard rule. The game, cue vocabulary and wheel symbols are familiar. Adjacent wheels have appeared in training observations.

Each 63-token prompt shows 12 demonstrations and a query. In each condition exactly one, three or five demonstrations match both cues. Zero, three or six other demonstrations share just one cue and indicate the opposite direction. The rest share neither. Changing the condition changes only demonstration cues. Source and outcome tokens, positions, queries and labels stay fixed. Paired prompts have identical token histograms and exclude both possible targets.

The three-match, six-competitor reference shares a single demonstration table across the four queries for a given sign. In other conditions, the substitutions depend on the query. Direct comparisons use matched conditions within this experiment. D's questions have different rules and wheel pairings.

## Results

Entries are mean complete groups out of 300 over 12 trajectories and two checkpoints. A group requires eight correct full-vocabulary answers. Pass counts require both ages separately. A column average cannot rescue a failed trajectory.

| Matches | Competitors | Native | Two-token | Corrected | One-token | Recovery | Evidence use | Both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 3.38 | 61.00 | 61.08 | 61.38 | 10/12 | 0/12 | 0/12 |
| 1 | 3 | 0.21 | 61.54 | 61.46 | 0.00 | 9/12 | 0/12 | 0/12 |
| 1 | 6 | 0.04 | 61.25 | 61.21 | 0.00 | 9/12 | 0/12 | 0/12 |
| 3 | 0 | 15.54 | 96.62 | 96.50 | 96.83 | 12/12 | 12/12 | 12/12 |
| 3 | 3 | 6.29 | 96.46 | 96.62 | 17.12 | 12/12 | 12/12 | 12/12 |
| 3 | 6 | 1.50 | 95.88 | 95.83 | 0.00 | 12/12 | 12/12 | 12/12 |
| 5 | 0 | 26.50 | 96.29 | 96.29 | 96.50 | 12/12 | 12/12 | 12/12 |
| 5 | 3 | 16.33 | 95.88 | 95.71 | 54.96 | 12/12 | 12/12 | 12/12 |
| 5 | 6 | 8.92 | 95.21 | 95.17 | 15.67 | 12/12 | 12/12 | 12/12 |

**Recovery.** The two-token read recovered 16,385 of 16,424 specific corrected successes missed by ordinary attention (99.76% across repeated observations). All 11 failed recovery observations had fewer than 35 lookup groups. The other thresholds were a corrected advantage of at least ten groups, 70% net recovery of that advantage and 70% recovery of the specific missed groups. Reversing the supplied read solved zero complete groups.

**Evidence use.** With the correct locations supplied, mean scores were 61.25, 96.32 and 95.72 groups for one, three and five matches. At one match, 62 of 72 observations missed the 70% retention requirement relative to their own reference. Twelve fell below 35 groups. Those counts can overlap. No trajectory cleared both ages at one match in any competitor condition. Individual-answer accuracy with supplied locations rose from 66.62% to 71.98% between one and three matches. The eight-answer criterion magnifies the difference.

## Prespecified paired contrasts

Each entry gives the mean difference in groups at 2,208 and 2,304, then the number of trajectories reaching a ten-group difference in the indicated direction at both ages. Within each trajectory and age we weighted the three levels of the other factor equally. The frozen threshold was nine trajectories. The 216 observations are repeated measures on 12 trajectories.

| Route | Five minus one, by age | Consistent increases | Six competitors minus zero, by age | Consistent decreases |
| --- | ---: | ---: | ---: | ---: |
| Native | +16.86 / +15.22 | 5/12 | −12.17 / −11.14 | 5/12 |
| Two-token | +34.81 / +34.25 | 12/12 | −0.22 / −0.83 | 0/12 |
| Corrected | +34.89 / +34.06 | 12/12 | −0.06 / −1.06 | 0/12 |
| One-token | +35.42 / +35.08 | 12/12 | −79.72 / −79.64 | 12/12 |
| Reversed | 0 / 0 | 0/12 | 0 / 0 | 0/12 |

Only the one-token control met the threshold for a competitor effect. Its collapse shows that the distractors can mislead a reader that ignores the first cue. The two-token and corrected means changed little. The frozen rule does not establish equivalence. Native attention showed substantial mean differences with too few consistent trajectories to resolve either effect.

## Interpretation and next experiment

In this grammar the two visible tokens always identify all relevant rows. Final-only lookup and supplied-location logits agreed exactly. Full lookup also modifies earlier positions and closely tracked the supplied-location scores. The remaining loss with just one match persists when evidence selection is correct. This narrows the problem to how evidence is represented or used under these conditions. It does not identify the internal cause or establish learned retrieval.

One match shows just one source starting symbol. Three matches cover all three. Five repeat two of them. Descriptively, the two-token score changed by −0.53 groups from three to five. This pattern is compatible with a benefit from covering the source wheel. The current experiment confounds diversity, repetition and the positions being averaged.

**Recommended v6.9F** — Hold the number of relevant demonstrations at three and vary the number of distinct source starts from one to three. Balance starts and directions with filler rows, preserve opposite-play controls and counterbalance positions. Compare real repetitions with averaging selected writes from the same frozen prompt. This separates information from different starts from the benefit of repeated observations. Freeze that design before scoring.

## Verification

The [runner](../dev_slm_liquid/v69e.py) checked the pinned inputs, original checkpoint metadata, model fingerprints, native replay, visible locations, finite logits and final-only identity. The shared evaluator also reproduced all 24 original D held results, including the six methods' group masks. A separate audit reconstructed all 216 decisions and 120 trajectory-level contrasts. The scorecard stores a 300-bit mask per observation and method, with group zero in the least significant bit. No model weights or datasets are included.

Use D's local tokenizer, v4.9 model directory, rescue directory, filtered cache and v6.9C 1703 checkpoint directory with a new output path.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69e-repeat'
New-Item -ItemType Directory -Path $out
python -u -m dev_slm_liquid.v69e $tokenizer $root $rescue $cache $origin "$out/results.json"
python -m pytest -q tests/test_liquid_v69e.py tests/test_liquid_v69e_archive.py
```
