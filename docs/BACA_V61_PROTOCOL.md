# Bi-Liquid BACA v6.1 — 6M (Gated) · Residual gate protocol

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [6M reference](BI_LIQUID_V6_6M_FIELD_GUIDE.md)

The following comparisons were fixed after the exploratory v6 residual sweep and before scoring v6.1. The original v6 panels have already influenced the design. Treat them as development diagnostics.

## Question and training arms

Can we retain the conditional skill of the continued 3M model together with most of the story accuracy of v6.0 — 6M (Balanced)? A gate scales the whole added block's residual. If a block maps x to y, the result is x + g(x)(y − x). Each token-dependent gate has its own linear transformation of that token's 256-dimensional block input and a sigmoid. No gate sees the example type. A learned scalar uses the sigmoid of one parameter. All sigmoid parameters start at zero, giving a gain of 0.5. Blocks without a gate keep gain 1.

| Arm | Command name | Single change from A | Inference entries including lexical tables |
| --- | --- | --- | ---: |
| A | balanced | Retrain v6.0 — 6M (Balanced) | 5,994,235 |
| B | half | Fixed input gain of 0.5 throughout training and evaluation | 5,994,235 |
| C | scalar | Learned scalar input gain | 5,994,236 |
| D | input | Token-dependent input gain | 5,994,492 |
| E | output | v6.1 — 6M (Gated) uses token-dependent output gain | 5,994,492 |
| F | both | Independent token-dependent input and output gains | 5,994,749 |
| G | skip | Core(x) + γx with a learned scalar γ initialized at zero | 5,994,236 |
| H | wide | Allocate the expansion to the Core alone, width 4,302 | 5,994,441 |

H is the nearest attainable whole-unit width to A. It changes the training scope and compute. Compare with v6.0 — 3M (Continued). Separately, replay the v6.0 Balanced weights with half the input residual during inference only. This diagnostic adds no training and differs from B. Keep the published 6M scores visible even if A reproduces them exactly.

## Matching and scoring

Use all three seed-specific common starting points from #93 (1701, 1702, 1703). Match v6's mixed stream digest, tokenizer, filtered cache, 1,536 steps × 32 windows × 59 targets, optimizer, schedule, clipping, and four passes. Keep all original reader parameters frozen. Verify initial predictions, the live stable/revised and blank-bank probes, and standalone reloads. Do not choose steps or seeds using evaluation outcomes. No external evaluation or entailment labels.

The engineering targets proposed in the discussion apply together on the published v6 panels. Require at least 44.5% fresh story hits, at most 2.80 nats per token, at least 21/36 complete new groups, at least 420/432 strict wheel pairs, and preserved protected memory for every seed. Track two-token hits, paired group changes, newline completion, surface transfer, uniform pooling, query-only, phrase and evidence controls. Report fit time and peak allocation separately.

Use a fifth disjoint block of 256 story windows from the same verified cache, following the four v6 blocks. Check 60-token prefix uniqueness across the assembled training and test windows. For a second check, permute demonstrations with seeds 611000–611007, cycling through screen, confirm, audit, final twice. Exclude duplicate prompts against the v6 panels and the earlier exploratory permutations (612300–612307). Score the intersection over four wordings per group, both with and without newline. Compare these additional scores with both model baselines. These are new presentations of familiar rule families. The same prompts recur across model seeds, so the denominator does not count independent training runs.

For learned token gates, compare the mean and spread at the last position of 63-token story prefixes and 63-token conditional questions. Inspect whether the gates vary by input and whether routing is associated with better performance. A gain alone does not measure the size of the residual or establish causality.
