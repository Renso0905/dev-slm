# Bi-Liquid BACA v6.8K — Where is readiness carried?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Locked manifest](../reports/bi_liquid_v68k_plan.json) · [Predecessor](BI_LIQUID_V68J.md)

Freeze before running K. The two comparisons and intact outcomes are known from J. The reciprocal hybrids are prospective. Hypothesis: learned Core weights carry most of the sustained entry advantage under subsequent learning. An alternative is that AdamW's stored moments transfer it. Balanced 6M stays the default regardless of outcome.

## Matched replay

Use exactly J's seed 6301, frozen reader 1701, history 672 through 1,152, generator, panel, fixed reference and all batch hashes. Source 0 is transient and 1 sustained. Early uses 680903 / 680907 at 1,728, ending its window at 1,920. Late uses 680902 / 680901 at 1,920, ending at 2,112. No selection, replacement or tuning.

Within each pair cross the following five binary sources exhaustively (64 complete paths overall).

- W supplies the learned model. Verify identical non-Core state.
- M supplies all AdamW first and second moment tensors in matching parameter order. Require identical clocks, parameter groups, schedule and random states. No reset or change in update rule.
- N, R and F supply J's new games, reviews and follow-up respectively. Compare all four WM states on identical downstream batches at identical absolute steps. Share a prefix or window only where identical.

Train the 3M research model with the unchanged causal next-token objective through update 2,304 (4,349,952 targets per path). Evaluation only uses held questions, answers and supplied evidence locations. Require J's reconstructed entries and all W=M branches to match J exactly, including every archived training block loss and checkpoint hash, segment-end state and scored observations. Abort on drift, missing arms or invalid measurements. No interim decisions.

## Frozen decisions

Use J's S, the signed response to the same fixed evidence through each current question representation and recurrence (fixed cell 11). Primary outcome y is mean S at 2,208 and 2,304. Secondary y is window-end S, counting each NR once. The known J late diagonal gaps range from 0.92 to 4.11. Use J's half-unit materiality floor.

For each matched setting write y in WM order. With g = y11 − y00 ≥ 0.50, compute unclipped recovery and removal.

| Proposed carrier | Recovery | Removal |
| --- | --- | --- |
| Weights | (y10 − y00) / g | (y11 − y01) / g |
| AdamW moments | (y01 − y00) / g | (y11 − y10) / g |

Both ratios must be ≥70% in the same setting. Require ≥6/8 settings **in each pair** for primary dominance. Apply ≥3/4 separately for the secondary window decision. Below-floor gaps are uninformative and stay in the denominator. Otherwise report mixed or unresolved, including pair differences. Report mean conditional effects of switching each source averaged over the other and the interaction y11 − y10 − y01 + y00. Use S at recorded precision and compare integer ticks before rounding ratios.

Independently check behavior. Require ≥35 of 300 complete corrected groups, alignment ≥0.80 and positive own D at **both** late ages. A setting supports a carrier if 00 fails, 11 passes and both hybrids follow that carrier. Require ≥6/8 in each pair. Call developmental readiness primarily carried by a source **only if primary S and late behavior agree on that source**. Otherwise separate response from behavior and withhold an overall attribution. Window-end results describe timing only. Report native, reversed and reassigned endpoints as controls.

The estimand concerns the two matched entries during continued learning. A weight result leaves open how the optimizer produced those weights. A moment result can reflect compatibility with the weights. Neither addresses other initializations, learning rules or unassisted retrieval. These branches are dependent counterfactuals. No population significance tests or model promotion.
