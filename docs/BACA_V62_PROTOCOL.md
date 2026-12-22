# Bi-Liquid BACA v6.2 — 6M · Context and depth protocol

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Previous experiment](BI_LIQUID_V61.md)

## Fixed design

Retain the same verified mixed v6 streams, seed-specific #93 parents (1701, 1702, 1703), 1,536 updates of 32 × 59 tokens, four-pass evaluation, AdamW settings and live protected session checks. No external supervision, weights or external evaluation. Use a common width of 1,278 instead of 1,280 for the expanded step MLP. This saves 1,538 entries to fit a separate full key projection and an optional output gate under 6M. Count all frozen tables. Report wall time and allocation separately.

| Mode | Change relative to the width-matched control |
|---|---|
| control | One shifted-key match matrix, scalar writes and a single context read |
| split | Initialize a separate key projection by copying the query matrix, then learn them independently |
| four | Copy the scalar write into four trainable rows. Each read modulates 48 consecutive channels |
| eight | Eight trainable writes, each modulating 24 channels |
| requery | Use fixed keys and values. From pass two onward add a learned coordinate-wise multiple of the difference between projected current state and projected original features to the raw query. Start feedback at zero |
| depth | Variable Depth. Shuffle 512 each of two, four and six passes using seed + 6,200. Full backpropagation, 6,144 total passes |
| delta | Eight writes, 32-component shifted keys and a gated delta state. Linearly transition from the original eight-channel read at step one to delta only at step 384. Compare with eight to interpret the joint rule and transition change |
| selected + output | Retrain from the common parent with the v6.1 token-wise output gate and one selected non-control Core |

All expansions must preserve starting logits within v6 tolerances and exact first two greedy tokens on the first batch. Gate and delta variants share the same initial text blocks as the control. The uniform diagnostic replaces the reader by length-scaled cumulative pooling of the same writes. Delta replaces only the independent Core's context mechanism. Use an explicit triangular implementation to test the recurrence at short lengths. Make no streaming efficiency claim.

## Selection and confirmation

Rank the six non-control modes by total complete groups on the existing v6 four-wording panel, then higher strict wheel count, then lower fresh-story loss and finally the listed order. Pick one mode across seeds. Train its gated combination from scratch for the continuation, using the same parents and streams. No checkpoint or seed selection. Compare against both the new matched control and v6.0 — 3M (Continued), v6.0 — 6M (Balanced), its half-gain replay and v6.1 — 6M (Gated).

Freeze the choice before scoring the new confirmation examples. Take the sixth block of 256 windows from the same filtered cache and check 60-token prefix uniqueness across all assembled windows. Reorder exception examples using seeds 621000–621007 over the four existing splits twice. Exclude overlaps with earlier v6, v6.1 and exploratory reorders. Require all 32 answers per group. Count newline-strict results separately. These are repeated cases in known rule families. Retain the unfamiliar order, cue, free-text and depth diagnostics.

Keep the previous engineering targets (at least 44.5% story accuracy, at most 2.80 nats, at least 21/36 groups, at least 420/432 strict wheel pairs and all protected checks). Report all arms, evidence use by seed and changes on the new panels. Do not promote a default automatically.
