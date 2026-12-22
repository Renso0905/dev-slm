# Bi-Liquid BACA v6.9C — Does the preferred lookup schedule depend on lineage?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.9B](BI_LIQUID_V69B.md) · [Frozen manifest](../reports/bi_liquid_v69c_plan.json)

Freeze before any v6.9C training. In B, 1701 favored the delayed schedule and 1703 favored early. Each lineage had different seeds and streams. Test that specific reversal prospectively with common inputs. Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default regardless of the result.

## Design

- Twelve independent blocks pair fresh matcher seeds 692101–692112 with fresh training streams 692301–692312 in order. In each block run both schedules on all three project-trained reader and pooled wheel lineages (1701, 1702, 1703). This yields 72 complete 3M trajectories. Match the actual matcher tensor, training RNG states and entire batch sequence across all six. Match full initial weights within lineage and hold the inherited reader fixed. Rotate lineage order and alternate schedule order. No trained prefix is reused.
- Use v6.9B training unchanged. Both schedules use the same temporary causal lookup on visible two-token continuations. Early starts on update 1, delayed on 673. While active the blend weight is 0.75 through 1,536, declining linearly to zero at 1,920. Both train for 384 more updates without support. Equal budgets of 2,304 × 32 × 59 = 4,349,952 prediction targets per trajectory. Use the same coherent stream with every third batch a review, causal next-token loss, Core-only AdamW, absolute schedule, clipping and depth. No additional parameters or labels. Starting earlier also lengthens exposure and adds arithmetic.
- Lock starts, generator, batch hashes, counts and panels before training. Verify the manifest, cue rules, reloadable snapshots, optimizer clocks and finite losses every 96 updates. Stop on drift or missing members. No seed replacement, tuning, extension or result-based stopping. Only technical retries on the same inputs. Evaluate after all fits, with the training lookup absent, on the same 2,400 held questions as B, four passes and gain 0.625. Check 672, 1,152, 1,536, 1,920, 2,112, 2,208 and 2,304 and repeat the last checkpoint with reassigned cue words.

## One primary reversal test

Use B's behavioral rule. At a checkpoint require ≥35/300 complete groups of eight full-vocabulary greedy answers with the three evidence locations supplied, ≥80% agreement between write sign and receiver preference and positive own D. D is the mean half-change of correct-minus-opposite margin when the corrected scalar replaces its negation. Sustained success requires passing **both** 2,208 and 2,304. No peak substitution.

For each block and reader let d be early sustained success minus delayed sustained success, coded −1, 0 or +1. Let I = d(1703) − d(1701). Require all three conditions for replication.

1. At least four net **delayed** wins on 1701 across the 12 blocks.
2. At least four net **early** wins on 1703 across the 12 blocks.
3. One-sided exact sign p ≤ 0.05 for positive I among blocks with nonzero I. Use the fair-binomial upper tail including the observed count. Set p = 1 if all tied. Each block counts once regardless of magnitude. This addresses directional interaction under independent fair signs conditional on nonzero contrasts and these lineages. The net margins are effect-size criteria, not two additional significance claims.

Otherwise report that the predicted reversal did not replicate. Distinguish a directional interaction without both margins from a clear reversal. Report all ties, both-win and neither-win counts, and full reversals (I = ±2). Never count the 72 runs or 36 pairs as independent replications. Lineage includes both the reader and its pooled wheel. No attribution to either component alone.

## Secondary descriptions

Report both schedules on every lineage including 1702, with sustained counts and descriptive 95% Wilson intervals per 12 independent blocks. Report first observed pass, acquisition at least once by withdrawal, retention among acquisitions, passes at all final three ages, reassigned endpoint behavior, corrected groups, alignment, D, reversed and native groups.

Compare two fixed schedules with one rule chosen from B before these fits: delayed for 1701, early for 1702 and 1703. For each rule, show the three-reader total per block, the 36 outcomes in aggregate, counts of better/equal/worse blocks versus the fixed schedules and observed reliability (≥27/36 overall and ≥6/12 per lineage, preserving the fractions from B). No fitting a policy on these results. Secondary findings cannot determine the primary decision or establish transfer to new lineages or unassisted retrieval.
