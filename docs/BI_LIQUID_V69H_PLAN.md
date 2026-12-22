# Bi-Liquid BACA v6.9H — Worst performance under repeated symbols and shuffled demonstrations

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.9G](BI_LIQUID_V69G.md) · [Manifest](../reports/bi_liquid_v69h_plan.json)

Freeze before model scoring. Keep Balanced 6M as default for every result. Use G's 12 frozen early-start 1703 trajectories at both 2,208 and 2,304 updates, four passes and gain 0.625. No training, parameter changes, exclusions, outcome-based stopping or substitution.

## Matched questions

Use 300 new groups, four queries per group and two opposite plays per query. A complete group requires eight correct greedy full-vocabulary answers. Keep 12 demonstrations and 63 tokens. Six exact matches show the requested direction. Six opposing examples each share one cue. Compare 4:1:1, 1:4:1 and 1:1:4 over the three source wheel symbols. The control is 2:2:2. Opposite plays have equal token counts and neither possible answer is visible. Use seed 697101 for content. The G generator's priority seed 697102 has no role in scoring.

For every query pair independently shuffle its 12 rows using five seeded streams, 697111–697115. Within an order, use exactly the same permutation across twins and all four assignments. Between orders preserve every demonstration and query. Reject an order for that query pair only for a repeated cue-stripped display or overlap with D–G, before inference. The locked draw required zero redraws. Freeze all permutation, label and prompt hashes. Require 48,000 distinct prompts. The independent statistical unit is the trajectory. These are five sampled layouts per question, not all possible permutations.

## Reads

Use G's causal two-token retrieval. Compare uniform weight per matching example (Rows) with equal total weight per distinct start (Starts), retaining all writes. Apply both at every position using only visible tokens. Also change only the final read with the native prefix held fixed. Keep native attention as a descriptive control. Check the visible final locations, weight identities and identical final-only logits on balanced evidence. Verify native replay, model fingerprints, finite logits and complete records. Abort on drift.

## Frozen decisions

For each trajectory, age and view (all positions or final only), score every assignment and order out of 300. Compute each method's **own** minimum independently. A shifted worst case must still clear the threshold. Use integer counts and no averaging across orders for decisions.

1. **Overall floor.** The minimum Starts score over all 15 skewed panels must exceed the minimum Rows score over those panels by at least five complete groups.
2. **Order consistency.** Within each of the five orders, take each method's minimum over its three repeated symbols. Starts must improve this floor by at least five groups in every order.
3. **Balanced protection.** On each corresponding balanced panel Starts may lose at most two groups against Rows.
4. **Primary reliability.** At least nine of the same 12 trajectories must meet all three criteria at both ages in both views. Otherwise the claim fails. Report each criterion separately and the overlap. The per-order requirement implies the overall floor threshold, which is also reported to distinguish protection at the worst observed panel from reliability in every layout.

**Secondary identity test.** G suggested that repeating the third symbol was especially harmful. For Rows, require the 1:1:4 score to be at least five groups below *each* of 4:1:1 and 1:4:1 within every order. Use the same nine-trajectory rule over both ages and views. Report this test for Starts as a control. Report the worst symbol including ties, scores for each symbol across layouts, changes on identical panels, and the count of groups solved in all 15 skewed panels. The intersection of solved groups and the minimum panel score answer different questions. No secondary analysis changes the primary decision.

Store words, opposite pairs, complete groups, 300-bit masks and trajectory decisions. Interpret the result only for these selected trajectories, tested grammar, frequency patterns and layouts.
