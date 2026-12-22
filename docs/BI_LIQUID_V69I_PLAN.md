# Bi-Liquid BACA v6.9I — Independent replication of worst-case protection

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Manifest](../reports/bi_liquid_v69i_plan.json) · [Training protocol](BI_LIQUID_V69C_PLAN.md) · [Original worst-case protocol](BI_LIQUID_V69H_PLAN.md)

Freeze the cohort, schedule, budget, questions and decisions before the first optimizer step. Keep Balanced 6M as default for every outcome. This study trains new 3M research trajectories from the same 1703 reader and pooled wheel as C. It tests replication conditional on that lineage.

## All 12 count

Use matcher seeds 698101–698112 paired in order with streams 698301–698312. Lock parent, wheel, initial model, matcher and ordered batch hashes. Each run starts from its own fresh matcher and empty optimizer. No shared trained prefix, reuse of C endpoints, readiness filter, tuning, substitutions or early stopping. A missing trajectory blocks the decision. A technical interruption can only be retried with the same inputs and documented. No performance-based reruns.

Use exactly C's early schedule. At update 1 begin a 0.75 visible two-token lookup blend where available. Maintain it through 1,536, fade linearly to zero at 1,920, then train through 2,304. Use the same Core-only AdamW, learning rate schedule, clipping, depth, review cadence and causal next-token loss. Each trajectory receives 2,304 × 32 × 59 = 4,349,952 prediction targets. Across the 12 runs require 27,648 updates and 52,199,424 targets. Check optimizer clocks, finite loss and snapshot identity every 96 updates. Save all 288 checkpoint fingerprints. Finish training the cohort before scoring any model.

## Replication test

Score all trajectories at updates 2,208 and 2,304 using four passes and gain 0.625. No earlier checkpoint is eligible. Use H's generator with new content seed 698501, unused priority seed 698502 and five independently randomized order streams 698511–698515. Exclude prior cue-stripped D–H displays and repeated layouts within each question before scoring. The deterministic generator redrew 17 of the candidate layouts across 6,000 question-pair shuffles. The final 48,000 distinct prompts, labels and permutations are pinned.

Each order contains four assignments of the same 300 groups. Each group requires correct greedy answers to four queries and their opposite plays. Each 63-token prompt has six matching demonstrations and six opposing one-cue competitors. Rotate the frequent symbol over 4:1:1, 1:4:1 and 1:1:4, with 2:2:2 as control. Use equal weight per matching row versus equal total weight per distinct start. Compare all-position causal retrieval and the final-only read on a native prefix. Ordinary attention is descriptive.

## Decision unchanged from H

Compute each method's own minimum complete-group score independently. The same **at least 9 of 12** trajectories must meet all of the following at both ages in both views.

1. Equal weighting per start must raise the minimum over the 15 skewed panels by at least five groups.
2. Within each of the five orders it must raise the minimum over the three skewed assignments by at least five groups.
3. On every balanced control it may lose at most two groups.

Report the same secondary identity test. Repeating the third symbol must score at least five groups below each alternative in every order at both ages and in both views for at least nine trajectories. Report separately for each method. Preserve group masks, intersections across all skewed panels, worst symbols including ties, order-specific results, failures and balanced controls. No secondary analysis, average gain or prior trajectory can rescue a failed replication. The fresh trajectories are the replication units. Changes in both questions and training seeds preclude assigning any between-study difference solely to either factor.
