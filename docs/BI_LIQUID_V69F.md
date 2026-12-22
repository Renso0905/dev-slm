# Bi-Liquid BACA v6.9F — Different starting symbols drive the three-example gain

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen protocol](https://github.com/Renso0905/dev-slm/blob/8e2572c63bd5c8db4f6d7b77e7db1272c4a39026/docs/BI_LIQUID_V69F_PLAN.md) · [Manifest](../reports/bi_liquid_v69f_plan.json) · [Scores and decisions](../reports/bi_liquid_v69f.json) · [v6.9E](BI_LIQUID_V69E.md)

**All 12 trajectories met the frozen criterion for diversity to dominate repetition.** With two-token lookup, three presentations of one move added 0.54 complete groups over a single example. Switching from three repeats to three different starting symbols added 33.50 groups. The result held at both ages when we kept the entire prompt fixed and changed only the evidence read.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** These are 12 selected early-start 1703 research trajectories, evaluated without training. Ordinary attention remained weak. The best of the four main presentations under automatic lookup averaged 89.71 complete groups out of 300.

![Complete groups by starting symbols and the minimum gains for each trajectory](BI_LIQUID_V69F.svg)

## Matched comparisons

A, B and C are randomized starting symbols on a three-symbol source wheel. Each example shows a move in the same requested direction from the specified start. The model predicts a move on a different wheel. Each complete group requires all eight correct answers across four queries and two opposite plays.

| Relevant starts | Ordinary attention | Two-token lookup | Supplied locations | Fixed prompt |
| --- | ---: | ---: | ---: | ---: |
| A | 0.00 | 55.67 | 55.62 | 54.88 |
| A A A | 1.29 | 56.21 | 56.17 | 55.67 |
| A A B | 1.75 | 74.25 | 74.00 | 73.33 |
| A B C | 1.83 | 89.71 | 89.67 | 88.58 |

Values are means over 12 trajectories and two checkpoints. The first three columns use actual presentations. Six competitors always share one cue and demonstrate the opposite direction. A to AAA changes only two cue pairs. AAA, AAB and ABC hold evidence positions, cue tokens and full token counts fixed. We exchanged moves with neutral fillers to vary the number of distinct starts. Each selected role appeared 200 times at each display position.

In the last column, every row uses **the same five-match prompt** containing three A moves, one B and one C. With the native prefix frozen, we changed only which of those five scalar writes contributed to the final read. The three A writes came from separate positions. The fixed-prompt contrast removes changes to filler rows, cues and earlier computation as necessary explanations for the diversity gain.

## Frozen decision

The [rules](../dev_slm_liquid/v69f_rules.py) split the total advantage (ABC minus A) into repetition (AAA minus A) and diversity (ABC minus AAA). For diversity to dominate, the total and diversity gains must each reach ten groups, and diversity must exceed repetition by at least ten. Require this at both ages across **all three** tested reads for the same nine or more trajectories. Ordinary attention and sign reversal are descriptive controls.

| Read | Update | Total | Repetition | Diversity | Second start | Third start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-token | 2,208 | +34.00 | +1.08 | +32.92 | +17.75 | +15.17 |
| Two-token | 2,304 | +34.08 | 0.00 | +34.08 | +18.33 | +15.75 |
| Supplied | 2,208 | +34.17 | +0.83 | +33.33 | +17.75 | +15.58 |
| Supplied | 2,304 | +33.92 | +0.25 | +33.67 | +17.92 | +15.75 |
| Fixed prompt | 2,208 | +34.08 | +1.08 | +33.00 | +17.58 | +15.42 |
| Fixed prompt | 2,304 | +33.33 | +0.50 | +32.83 | +17.75 | +15.08 |

Across the 72 paired measurements, the smallest total gain was 18 groups, the smallest diversity gain was 15 and the smallest margin over repetition was 12. Repetition ranged from −5 to +7. None of the 12 trajectories met the repetition threshold. The 72 measurements describe **12 replication units**.

The second start (AAB minus AAA) cleared the joint ten-group threshold in 11/12 trajectories. The third (ABC minus AAB) cleared it in 7/12. Its positive mean did not meet the joint consistency requirement. Reversing the supplied scalar solved zero complete groups.

Group identities show why repetition's small net gain deserves caution. Across 24 checkpoint comparisons with automatic lookup, repeats gained 88 groups and lost 75 relative to A. ABC gained 865 and lost 61 relative to AAA. On the identical prompt, the corresponding counts were 61 gained and 42 lost for repetition, then 848 gained and 58 lost for diversity. These are repeated observations. Lookup accuracy on individual answers was 63.73%, 63.99%, 66.93% and 68.74% respectively.

## Limits and next test

The evidence supports combining different transitions in this grammar. Changing the starting symbol also changes the outcome symbol. The experiment cannot isolate which of these identities matters or establish learned retrieval. To permit three repeats, each direction used start frequencies of three, two and one. The wheel roles were randomized, but A was always the most frequent start. Use comparisons within F because E had equal frequencies.

**Exploratory observation.** On the five-match prompt, selecting one A, one B and one C averaged 88.58 groups. Reading all five with equal weight and the same native prefix averaged 79.71. The difference favored ABC at all 24 checkpoints, by 1–16 groups. This comparison was descriptive. Selecting three rows changes both the weights and which writes contribute.

**Recommended v6.9G** — Test whether giving each distinct start equal weight recovers that difference while using every matching write. Compare uniform weighting over rows, equal weighting over starts, and one randomly selected row per start. Use new questions with balanced and skewed frequencies, including permutations of the repeated start. Freeze thresholds before scoring.

## Reproduction

The [generator](../dev_slm_liquid/v69f_panels.py) produced 12,000 distinct prompts. An independent audit compared all 9,600 selected move subsets against the actual presentations. The [evaluator](../dev_slm_liquid/v69f_eval.py) verified the frozen inputs, checkpoint identities, native replay, visible locations, finite logits and unchanged fingerprints. A separate reconstruction checked all 576 group masks, 120 effect decompositions and trajectory decisions. Bit zero of each 300-bit mask denotes the first group.

Use E's tokenizer, v4.9 model directory, rescue directory, filtered cache and 1703 checkpoint directory. Four passes, gain 0.625, zero training targets. No datasets or model weights are included.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69f-repeat'
New-Item -ItemType Directory -Path $out
python -u -m dev_slm_liquid.v69f_eval $tokenizer $root $rescue $cache $origin "$out/results.json"
python -m pytest -q tests/test_liquid_v69f.py tests/test_liquid_v69f_archive.py
```
