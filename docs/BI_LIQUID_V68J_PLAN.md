# Bi-Liquid BACA v6.8J — What drives and sustains question–recurrence coordination?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.8I](BI_LIQUID_V68I.md) · [Replay manifest](../reports/bi_liquid_v68j_plan.json)

Freeze before replay. Keep Balanced 6M as default. This is a controlled intervention on selected 3M rehearsal sequences. The two pairs come from known v6.8I outcomes. Decisions describe these replays only.

## Paired replay

Use initialization 6301, frozen reader 1701 and the exact 672 history through update 1,152. Take both 672 successes with an observed crossing after baseline. Match each to the transient trajectory crossing one checkpoint later, using the lower stream number to break ties. In each pair both first crossings fall inside one 192-update window.

| Pair | 0 · transient | 1 · sustained | Entry through | Window (inclusive) | Follow-up through 2,304 |
|---|---|---|---|---|---|
| Early | 680903 | 680907 | 1,728 | 1,729–1,920 | 1,921 onward |
| Late | 680902 | 680901 | 1,920 | 1,921–2,112 | 2,113 onward |

Construct all 16 combinations per pair. The four bits select the source of (P) batches from 1,153 to entry including their effect on weights and AdamW state, (N) the 128 coherent new-game batches inside the window, (R) the 64 old-game review batches at every third update inside the window, and (F) all subsequent batches. Preserve absolute indices and within-type order. This tests the identity of the experiences. All arms retain review.

Rebuild the common prefix and branch from exact states at entry and window end. Copy weights, both AdamW moments, counters and CPU/CUDA randomness at each fork. Match archived losses and fingerprints on the four intact paths every 96 updates. Require identical path hashes to the manifest and verify shared states. Retain all 32 trajectories including four intact controls. No outcome-dependent changes or replacements. Stop on drift and withhold decisions if incomplete. Use identical causal next-token loss, clipping, absolute learning rates, reader and 4,349,952 targets per trajectory. No task labels, location masks or forced reads in training.

## Measuring the receiver separately from the write

Use the same hashed 2,400 questions, 1,200 opposite pairs and 300 eight-answer groups, four passes and gain 0.625. Evaluate entry, window midpoint, window end, 2,208 and 2,304. Share identical observations before branching. At each age report native, corrected and reversed counts, alignment and signed response D. Include reassigned endpoints. D averages half the change in correct-minus-opposite margin when a scalar replaces its negation. Reproduce intact v6.8I control measurements.

**Primary receiver measure S.** Fix the read, prefix outputs and final projection for every comparison to one successful, separate v6.8G reference (672, 680704, 2,304). Use its three matching locations for the corrected read. Only the final question features and shared recurrent block come from the replay. S is D in this intervention. This tests how effectively the two work together on identical evidence, independent of changes to the replay’s own writes. Verify direct identity logits and the archived reference response. The measurement is conditional on this reference.

**Interaction J.** Compare entry (0) and current (1) question features and recurrence in the same fixed background. J = S11 − S10 − S01 + S00. Positive J means their combined change exceeds the sum of the isolated changes. Report the raw terms. A high S alone does not imply positive interaction. For P contrasts J is relative to different entry states.

## Decisions fixed before training

For each factor, subtract the outcome with source 0 from that with source 1, holding all other factors fixed. Use the 8 distinct PNR states per pair at window end (4 contrasts per factor) and 16 PNRF states per pair for the mean of 2,208 and 2,304 (8 contrasts per factor). Do not double-count pre-branch duplicates.

- **Acquisition.** Compare P, N and R on window-end S. Also report S at entry and the change from entry. P includes prior development. The within-window interventions N and R start from identical states in each matched comparison.
- **Persistence.** Compare all four factors on late mean S. For F report both directions of transfer at fixed window end, including rescues and losses in the behavioral screen. Call a P, N or R advantage retained only if it qualifies in the same direction at window end and late. F measures follow-up effects after entry and window experience have been fixed.
- **Effect criterion.** For a consistent positive effect require a mean S contrast ≥0.50 and strictly positive contrasts in at least 75% of matched settings **in each pair**. Apply the symmetric negative rule for a consistent reverse effect. Otherwise report mixed or below criterion. The half-unit margin is a study-specific materiality cutoff. Treat ties as neither direction. Report pair means, signs and all raw contrasts, including J and own D. These are dependent controlled contrasts. No claim of absence from missing the screen.
- **Behavioral check.** Independently require ≥35 corrected groups, ≥80% alignment and positive own D at both 2,208 and 2,304. Use the same conditions at window end for a single-age indicator. Report retained, lost, gained and absent by path. Distinguish an effective receiver from successful end-to-end use with supplied locations.
- **Mechanistic check.** Across each entry → window-end interval, hold the entry read and end read fixed in turn. If either full receiver D gain is below 0.1, report as uninformative. Otherwise require ≥90% recovery and removal under both reads for joint question and recurrence swaps. Compare recurrence alone at ≥70%. Recovery replaces these components in the entry receiver. Removal restores the entry components in the end receiver. Normalize both by the corresponding full receiver gain. Report counts and ratios separately. These checks cannot override the primary decisions.

Keep the evaluation panel and reference out of training. No architecture modifications or scaling decisions.
