# Bi-Liquid BACA v6.9E — Evidence count and competing cues

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Manifest](../reports/bi_liquid_v69e_plan.json) · [Previous experiment](BI_LIQUID_V69D.md)

Freeze before scoring. Keep Balanced 6M as default in every outcome. Use exactly the 12 early 1703 trajectories and both ages (2,208 and 2,304) from D. Four passes, gain 0.625, zero training targets, no checkpoint selection or tuning.

## Matched design

Generate 300 groups using seed 694101 and the original 100 held cue tokens. Use new source-to-target wheel pairs (both adjacent offsets instead of D's opposite wheel), new move orders, and a checkerboard rule (two keys in each direction). Reject overlap with all D panels even with the cues removed. This tests fresh questions within a familiar game. Adjacent wheels occur in training observations.

Cross E = 1, 3, 5 exact matches with C = 0, 3, 6 one-cue competitors. Each competitor demonstrates the opposite direction. Split shared cues between the two slots as evenly as possible, counterbalanced across questions. Each prompt has 12 demonstrations plus one query, always 63 tokens. The six moves in each direction visit each starting symbol twice. Remaining rows share neither cue. For each query, replace only cue tokens as counts change. Preserve all move positions, source symbols, outcomes, query and target across conditions. More matches can repeat starts. Varying competitors also changes the frequencies of the neutral replacement cues.

Each group requires four query keys and both opposite plays (eight correct answers). Within each pair the prompt token histogram is identical and neither possible target appears. In the E3 C6 reference all four queries share a world. Other cells use query-specific cue substitutions so the group tests the same four questions across matched variants. Do not pool with D. Validate all 21,600 distinct prompts and hash inputs, labels, checkpoints and the design.

## Routes and controls

Run ordinary attention, D's full causal two-token lookup and one-token control using visible positions alone. Independently supply the exact E evidence locations for an equal-weight final read with a native prefix (corrected), and negate that scalar (reversed). Require exact agreement of final lookup locations with supplied positions and equality of final-only logits. This follows from the grammar. Full lookup also changes earlier positions. Require unchanged fingerprints, native replay, finite logits and complete results. Abort on drift. Use greedy full-vocabulary prediction.

## Decisions

Use the trajectory as replication unit. Score all cells separately at each age. No control can rescue a failed primary test.

1. **Recovery** uses D's unrounded four gates. Corrected minus native must be ≥10 groups, lookup ≥35 groups, lookup minus native ≥70% of the corrected advantage and lookup must solve ≥70% of the specific groups corrected solved and native missed. Small gaps stay in the denominator as failures.
2. **Evidence use** requires ≥35 corrected groups on the reference and in the cell, with the cell retaining ≥70% of that age's reference corrected count.
3. **Robust transfer** requires ≥9 of the same 12 trajectories passing both tests at both ages across all nine cells. Also report each test separately per cell and jointly with the same 9/12 rule. If evidence use falls short despite recovery, supplied locations still leave a limitation. Where evidence use holds and recovery fails, examine the full lookup versus final-only change and the native gap separately. Neither passing alone proves general transfer.
4. **Directional effects** are secondary. For each route compare five versus one match, and six versus zero competitors. Average paired group differences equally over the other factor within each age. Require ≥10 groups in the same direction at both ages for ≥9/12 trajectories to call a consistent increase or decrease. Otherwise report unresolved. Show intermediate levels and raw means. These contrasts describe the tested manipulations, not independent samples or significance tests.

Preserve word, opposite-pair and complete-group totals, group identities and per-trajectory decisions. Report failures alongside successes. This design cannot establish learned retrieval, new grammar transfer or external benchmark performance.
