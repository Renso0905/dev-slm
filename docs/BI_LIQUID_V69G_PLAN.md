# Bi-Liquid BACA v6.9G — Equal weight per distinct start

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.9F](BI_LIQUID_V69F.md) · [Manifest](../reports/bi_liquid_v69g_plan.json)

Freeze before scoring. Keep Balanced 6M as default under every outcome. Use F's 12 early 1703 trajectories at both 2,208 and 2,304 updates. Four passes, gain 0.625, no training, tuning, exclusions or checkpoint substitution.

## Questions and controls

F's exploratory five-match comparison discarded two writes from the frequent start. G asks whether all writes can contribute while each starting symbol carries one third of the final evidence weight. The replication unit is the trajectory. Use 300 groups of four queries and two opposite plays per panel. Score all eight greedy full-vocabulary answers correctly to solve a group.

The initial question seed 696101 failed a cue-stripped overlap check before scoring. Use 696103 with independent priority seed 696102. Reject overlap of ordered starts, outcomes and query symbol with D, E or F. Use the 100 held cues and new questions. Lock all 31,200 distinct prompts and all priorities. Each prompt has 63 tokens, six opposing one-cue competitors and six moves in each direction. A five-match prompt has one neutral row. Match directions' start frequencies for identical twin token histograms. Keep query, label, layout and competing cue positions fixed across the 13 panels. Start and outcome counts can change with skew. Compare routes on identical inputs within each panel.

| Frequency pattern | Assignments | Role |
| --- | ---: | --- |
| 3, 1, 1 | 3 | Primary replication of F's skew |
| 4, 1, 1 | 3 | Primary stronger skew at six matches |
| 3, 2, 1 | 6 | Secondary milder skew at six matches |
| 2, 2, 2 | 1 | Balanced control at six matches |

Evaluate every distinct permutation on the three source wheel symbols. Weight permutations equally within each family. The 3,1,1 and 4,1,1 panels differ in total matches. Do not interpret their difference as a pure frequency effect.

## Routes

Keep ordinary learned attention as a descriptive baseline. For automatic reads at position i, collect writes j ≤ i immediately following earlier matches to the two-token suffix visible through i. Group writes by the token immediately **before** their matching pair, with a separate boundary value if absent. No labels, positions supplied by the generator or future tokens enter automatic selection. Use native attention where no continuation exists. Preserve length scaling and tanh.

- **Rows** averages all matched writes equally, as in F.
- **Starts** averages within each start and then over starts. Every matching write contributes.
- **Sample** keeps the smallest independent random priority per start, then averages the selected writes equally. Use a single uniformly shuffled vector of distinct priorities per question pair, shared across twins, conditions, models and ages. This estimates one prespecified draw.

Apply all three rules throughout the sequence and separately at just the final read with an unchanged native prefix. Verify final visible selection against independently derived demonstration locations and start counts. Require identical final-only rows and starts on 2,2,2. Earlier reads can differ even there. Require model fingerprints, input hashes, native replay, finite logits and complete results. Abort on drift.

## Decisions

For each trajectory, age, family and view (automatic or final-only), compare complete group counts paired by question. Use integer sums before averaging over permutations.

1. **Primary benefit.** Starts must beat Rows by at least five groups on average separately in 3,1,1 and 4,1,1. Require no more than two groups lost on 2,2,2. Each trajectory must meet all three criteria at both ages in both views. Require at least nine of the same 12 trajectories. Otherwise the primary claim fails. Five groups is a practical threshold below the exploratory 8.875-group gain from selecting three of five in F.
2. **Broader benefit.** Require those primary criteria plus at least five groups gained on 3,2,1, jointly on at least nine trajectories. Report every family separately even on failure.
3. **Sampling control.** Apply the same primary criteria to Sample versus Rows. Separately count trajectories where Starts stays within two groups of Sample or better in both primary families, both views and both ages. Require nine for practical retention. Count a clear advantage for either method only if it wins by at least five in each primary family under the same joint rule. These comparisons cannot rescue a primary failure or establish statistical equivalence.

Report raw paired changes, gains and losses by group identity, and dispersion across assignments. Preserve word, pair and group counts and 300-bit group masks. The tests concern this frozen cohort and grammar. They cannot establish learned retrieval or improvement on an external benchmark.
