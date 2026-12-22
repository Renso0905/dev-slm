# Bi-Liquid BACA v6.8I — Prospective test of three components

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Origin of the hypothesis](BI_LIQUID_V68H.md) · [Frozen manifest](../reports/bi_liquid_v68i_plan.json)

Freeze this plan and manifest before optimizer updates or scoring. Balanced 6M remains the default. The target is the joint role of a corrected scalar read, final question features and recurrence in seed 6301, reader 1701. The experimental units are eight independent new continuation streams, conditional on these two fixed histories. This design does not test generalization to new initializations, readers or grammars.

## Training and measurement

Reconstruct the two v6.8G histories once each, including AdamW moments and counters. Both use 6301 through their switch. History 960 then uses stream 680201 for updates 961–1,152. History 672 uses 680503 for 673–1,152. For each seed 680901 through 680908, supply both states with exactly the same absolute batches [1152:2304] of the new stream. Keep all 16 trajectories. Exclude prior streams. The manifest fixes generator settings, the tokenizer, model and optimizer fingerprints, RNG states, 11 prior tail hashes, eight new stream and suffix hashes, and 16 full trajectory hashes.

Keep causal next-token loss, replay every third batch, gradient clipping at 1.0, absolute schedule, 2,304 updates and 4,349,952 targets per trajectory. Validate the archived checkpoints and losses every 96 updates through 1,152. Restore the same state within each history before branching. Stop on drift. No score-dependent training, replacement streams or early stopping. Repeat only a documented technical failure with the same inputs. Withhold decisions on incomplete data.

Use the hashed v6.8G panel of 2,400 questions, 1,200 opposite pairs and 300 groups. Each group requires all eight full-vocabulary greedy answers correct. Use the same four passes and 0.625 gain. Supply the three matching locations only for frozen corrected reads. Keep labels, reversed and forced reads confined to evaluation. Report native and reversed controls, alignment, D, group counts at 1,632 then every 96 updates through 2,304, plus reassigned endpoints. D is half the average correct-minus-opposite margin change when the corrected read replaces its negation. Alignment compares write sign with the sign preferred under forced unit reads.

Use the unchanged v6.8G late presence rule. At **both** 2,208 and 2,304 independently require ≥35 corrected groups, alignment ≥80% and D > 0. Report the first observed ≥35 and the inherited sustained screen separately. Neither selects the endpoint.

## Primary test across histories

At both late ages for **every** stream cross the two models in all 32 combinations of corrected scalar read, prefix outputs, question features, recurrent block and final projection. Code bits in that order with 0 for 960 and 1 for 672. Check unchanged weights, common non-Core parameters, panel identity, native scores, direct intervention logits and unmodified responses against the independent behavioral evaluation. Keep all signs unchanged.

An informative pair has one late passer (donor) and one history below 35 groups at both ages (recipient). Allow either direction and use the same donor at both ages. Retain streams with two passes, no passes or an intermediate counterpart as controls. Report every exclusion from the conditional denominator. Do not use the hybrids to choose informative streams.

- **Sufficiency.** At both ages all four combinations using the donor read, question features and recurrence must meet all three late criteria, regardless of prefix and projection. This includes the intact donor and the hybrid retaining both recipient prefix and projection.
- **Necessity within this factorial.** At both ages all 28 combinations missing any of the three donor components must solve fewer than 35 groups. A single crossing falsifies this part for that stream, even with low alignment.
- **Strict replication** requires both conditions on the same stream. Report the two parts separately, each leave-one-out count, the reciprocal control and the largest counterexample. A successful hybrid indicates transfer of activations and a block under intervention. It cannot establish that three separate learned modules are universally required.

Require at least three informative streams. With fewer, call the primary test inconclusive. Otherwise support the joint signature if at least 75% of informative streams pass strictly, rounding the required count up. Below this fraction report no replication under this rule. This is a small-sample research criterion motivated by v6.8H. Report raw counts and the unconditional yield out of eight. No significance claim.

## Secondary tests, reported independently

1. **Transfer to the earlier state.** For every late passer compare its own update 1,152 (0) with its 2,304 endpoint (1) using all 32 combinations. Apply the same sufficiency and necessity rules at that one endpoint if the earlier model is below 35 groups. This checks a different recipient. Report counts by stream and history, without pooling with the primary pairs.
2. **Receiver change at onset.** For every trajectory with a first observed ≥35 after 1,632, compare that age with its preceding 96-update snapshot. A baseline crossing or no crossing has no eligible interval. With each read fixed separately, calculate D gain G from the entire earlier to later receiver. If either G < 0.1, record the interval as uninformative for ratios. Otherwise require ≥90% recovery and removal of G with both reads when swapping question features and recurrence together. Recovery is the gain from adding the later components to the earlier receiver divided by G. Removal is the loss from restoring the earlier components on the later receiver divided by G. Compare with recurrence alone at the inherited 70% threshold. Report all intervals and counts, including transient crossings, without treating matched histories as independent.
3. Report the intact and reciprocal read/receiver crosses, their D interaction and exact five-component contributions to D as in v6.8H. These secondary findings cannot override the primary decision. No controlled training-window intervention, change to retrieval or scaling decision is part of this study.
