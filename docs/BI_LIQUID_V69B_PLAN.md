# Bi-Liquid BACA v6.9B — Does earlier support improve acquisition and persistence?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.9](BI_LIQUID_V69.md) · [Frozen inputs](../reports/bi_liquid_v69b_plan.json)

Freeze before training. Eight of twelve v6.9 intervention trajectories never passed at a sampled age. Test whether adding the same support to the first 672 updates helps more trajectories acquire the response and sustain it. Starting earlier also lengthens exposure. The estimand is the effect of those extra supported updates. Balanced 6M stays the default for every outcome.

## Comparison

- Train 12 new 3M pairs across the same three fixed reader and pooled wheel lineages, four per lineage. Use new matcher seeds 691101–691112 and full rehearsal streams 691301–691312. The manifest pins all starts, streams, arm order, evaluation panels and thresholds. Each pair is a single independent unit conditional on its lineage.
- **Delayed** repeats v6.9's intervention starting at update 673. **Early** starts at update 1. Use the same visible two-token lookup and blend after tanh as v6.9. Use native attention wherever a matching continuation is unavailable. Both arms have lookup weight 0.75 when active through 1,536, falling linearly to zero at 1,920. The final 384 updates are entirely native. There is no shared trained prefix. The arms begin at identical weights and RNG states with new empty AdamW states. Alternate run order within each lineage.
- Identical full streams, review every third batch, 2,304 updates × 32 × 59 = 4,349,952 causal next-token targets per arm. Standard depth, Core-only AdamW, clipping and schedule. No extra losses, labels, model parameters, evaluation signals or replay. Token budgets match. Lookup arithmetic differs.
- Verify all starts, tensors, batch hashes and cue rules before training. Verify every 96-update loss block is finite, each snapshot reloads, counters and schedules agree, and reader fingerprints remain fixed. Abort on drift or missing data. No tuning, selection, replacement or early stopping. Retry technical failures only with the locked inputs.
- Score only after all fits. Use the unchanged v6.9 held panel, four passes, gain 0.625 and no temporary lookup at any evaluation. Score both arms at updates 672, 1,152, 1,536, 1,920, 2,112, 2,208 and 2,304. Repeat at 2,304 on the reassigned panel.

## Primary decision

Keep v6.9's thresholds. A checkpoint requires ≥35 of 300 complete corrected groups, ≥80% write–response alignment and strictly positive own D. Each group needs eight correct full-vocabulary greedy answers. D averages half the change in the correct-minus-opposite logit margin when the corrected scalar replaces its negation. Corrected scoring supplies matching evidence locations. The primary outcome requires passing at **both 2,208 and 2,304**. No peak substitution.

1. Classify reliability separately for each arm. Require ≥9/12 sustained successes overall and ≥2/4 in every lineage.
2. A win is early only passing, a loss delayed only passing. Require ≥4 net wins and one-sided exact paired sign p ≤ 0.05, using the fair-binomial upper tail among discordant pairs (p = 1 if all tied). Report both totals, reader counts, paired outcomes and descriptive Wilson intervals. The sign test assumes independent fair signs under the null conditional on the fixed readers.
3. Claim reliable improvement from earlier exposure only when early clears **both** screens. Report either screen separately if only one passes. If neither passes, the method fails the test. No historical arm, alternative age or secondary analysis can override this result.

## Secondary outcomes

Define acquisition by withdrawal as any sampled pass at 672, 1,152, 1,536 or 1,920. Report paired gains and losses, first sampled pass, how many of those early passers sustain the response, and any later acquisitions. A longer persistence check requires all three final ages starting at 2,112. Report corrected groups, alignment, own D, native and reversed counts and endpoint reassignment. These descriptive checks help distinguish acquisition from retention. The study cannot establish effects on new reader lineages, native retrieval from corrected success alone, or the external benchmark.
