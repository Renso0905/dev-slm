# Bi-Liquid BACA v6.9G — Equal weighting helps most under strong skew

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen protocol](https://github.com/Renso0905/dev-slm/blob/4696e7a05f802762083132218b39e614ab8f16fd/docs/BI_LIQUID_V69G_PLAN.md) · [Manifest](../reports/bi_liquid_v69g_plan.json) · [Scorecard](../reports/bi_liquid_v69g.json) · [v6.9F](BI_LIQUID_V69F.md)

**The primary test failed.** Equal weight per starting symbol improved the average score for every uneven frequency pattern. Only 4 of 12 trajectories cleared the required five-group gain under both primary patterns at both ages and in both views. The threshold was nine. The strongest skew, 4:1:1, reached 9/12 on its own. Balanced evidence stayed within tolerance for all 12.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** These 3M research trajectories were selected for strong corrected performance. No training or model edits were made.

![Per-example, per-start and sampled performance plus minimum gains for each trajectory](BI_LIQUID_V69G.svg)

## What changed

The [generator](../dev_slm_liquid/v69g_panels.py) varied how often each of three starting symbols appeared in relevant demonstrations. For example, 3:1:1 shows one symbol three times and each other symbol once. It tested all assignments of the frequencies to the source wheel's three symbols. Each panel contained 300 groups, each requiring eight correct answers across four queries and opposite plays.

On identical prompts the [evaluator](../dev_slm_liquid/v69g_eval.py) compared three ways to combine scalar writes retrieved by a visible two-token key.

- **Per example** gives every matching demonstration the same weight.
- **Per start** averages the writes within each start, then averages the three resulting values. Every matching write contributes.
- **One per start** selects a single row at random for each start using frozen priorities shared across twins, models, ages and panels.

The automatic view applies each rule at every position using visible tokens alone. The final-only view holds the native prefix fixed, changing only the last read. All 12 trajectories were tested at updates 2,208 and 2,304. Each table entry averages complete groups out of 300 across the 24 checkpoints and the frequency permutations within its pattern.

## Automatic retrieval

| Frequencies | Permutations | Native | Per example | Per start | One per start | Gain per start | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2:2:2 | 1 | 10.50 | 85.17 | 85.12 | 84.75 | −0.04 | 12/12 |
| 3:1:1 | 3 | 6.29 | 79.17 | 84.56 | 84.50 | +5.39 | 4/12 |
| 3:2:1 | 6 | 9.69 | 82.16 | 84.95 | 84.62 | +2.79 | 0/12 |
| 4:1:1 | 3 | 8.60 | 76.21 | 84.78 | 84.57 | +8.57 | 9/12 |

Gains use unrounded paired counts. Pass counts require both ages and both views within the row. Each uneven pattern required a mean gain of at least five groups. The balanced control allowed a loss of at most two. The primary rule required the **same** trajectories to clear 3:1:1, 4:1:1 and the control. The broader rule added 3:2:1 and passed in zero trajectories.

**Why the average and the decision differ.** In 3:1:1, all 24 checkpoints gained groups on average over permutations under automatic retrieval. Only 14 gained at least five. Five trajectories reached five at both ages in the automatic view, five in the final-only view, and four in both. The joint passes were 692103, 692104, 692106 and 692108. All four also passed 4:1:1 and the balanced control.

## Final read and group identities

| Frequencies | Final per example | Final per start | Final one per start | Final gain | Automatic gained / lost | Final gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2:2:2 | 85.17 | 85.17 | 84.75 | 0.00 | 0 / 1 | 0 / 0 |
| 3:1:1 | 79.08 | 84.46 | 84.49 | +5.38 | 639 / 251 | 639 / 252 |
| 3:2:1 | 82.09 | 84.92 | 84.56 | +2.83 | 817 / 415 | 819 / 411 |
| 4:1:1 | 76.21 | 84.76 | 84.60 | +8.56 | 888 / 271 | 888 / 272 |

Gains and losses count specific groups solved by just one of the two weighting methods, summed over repeated observations. The number of permutations differs by row. The replication unit remains the trajectory. On balanced evidence the two final-only rules produced identical logits. Earlier positions can still have uneven frequencies, explaining why automatic retrieval can differ. The two views show nearly the same mean gains under skew.

**Sampling control.** Random selection cleared the primary rule in 4/12 trajectories. Equal weighting stayed within two groups of sampling or better under both primary skews, both views and both ages in 11/12, meeting the practical retention rule. Neither method had a consistent five-group advantage over the other in any trajectory. This single frozen random draw cannot establish equivalence.

## Which symbol repeats matters

The table shows the spread of mean automatic scores across assignments of each frequency pattern. Positions refer to the order of the symbols on the source wheel. The wheel symbols differ between groups.

| Frequencies | Per-example range | Per-start range | Minimum to maximum paired gain |
| --- | ---: | ---: | ---: |
| 3:1:1 | 72.88–85.08 | 84.17–84.96 | −0.12 to +11.67 |
| 3:2:1 | 77.71–86.67 | 84.25–85.33 | −1.54 to +7.17 |
| 4:1:1 | 68.33–83.04 | 84.50–85.29 | +2.25 to +16.21 |

In 3:1:1 the gain was +4.62, −0.12 and +11.67 groups when the first, second and third wheel symbols respectively were most frequent. The pattern repeated with 4:1:1 (+7.25, +2.25, +16.21). The smaller spread with per-start weighting suggests it can protect against unfavorable mixtures. This descriptive finding is separate from the frozen five-group criterion. Source identity, outcome identity, move order and the particular question sample may contribute to the variation. The five-match and six-match panels also have different numbers of neutral rows.

**Recommended v6.9H** — Test whether equal weighting reliably improves the worst assignment while preserving balanced performance. Freeze a new question set with several independently randomized display orders per underlying question. Rotate the frequent start across all three symbols within each order and keep six matches fixed. Predefine the worst-assignment comparison and analyze the same source symbols across orders. This would distinguish repeatable sensitivity to symbol identity from sensitivity to presentation order.

## Verification and reproduction

The first candidate question set had a cue-stripped overlap with earlier panels. It was rejected before scoring. Seed 696103 passed the D–F overlap checks and priority seed 696102 supplied the random draw. All 31,200 prompts were distinct. The evaluator checked the 24 frozen snapshots, native replay, balanced final identity, finite logits and unchanged model fingerprints. An independent serial check verified the final weights, random selections and competitor positions on every question. A separate reconstruction verified 2,184 group masks across 312 checkpoint-panel evaluations and all [decision rules](../dev_slm_liquid/v69g_rules.py).

Use F's local tokenizer, v4.9 model directory, rescue directory, filtered cache and 1703 checkpoints. Use a new output directory. Four passes, gain 0.625, zero training targets. No datasets or weights are included.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69g-repeat'
New-Item -ItemType Directory -Path $out
python -u -m dev_slm_liquid.v69g_eval $tokenizer $root $rescue $cache $origin "$out/results.json"
python -m pytest -q tests/test_liquid_v69g.py tests/test_liquid_v69g_archive.py
```
