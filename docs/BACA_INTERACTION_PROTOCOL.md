# Bi-Liquid BACA · Cross-family transfer below 3M

Issue #60 continues #90. Fix this design before fitting. This is a development experiment with previously explored rule families. Keep the evaluation harness sealed. Use only causal next-token loss on synthetic forward observations. Keep all model and data artifacts local.

Start every arm from the coherent rehearsal checkpoint of #90 for each seed 1701–1703, without its exit head. Use the same four-pass Core, optimizer and 768-step schedule as the short continuations. Use 32 sequences of 60 tokens per step. Keep the outer stack frozen. In each consecutive triple of batches, the first practices one-cue rules, the last rehearses the original wheel game, and the middle varies as follows.

- Single repeats the one-cue distribution with fresh observations.
- Exception varies the one exceptional combination of cues. Hold out agreement.
- Agreement varies equality versus inequality of the two cue bits. Hold out exceptions.
- Shuffled exchanges outcomes independently within opposite pairs on the middle batch.

All arms receive the same multiset of moves at every position across twins. Neither interaction family is deliberately generated in the common batches. Chance coincidences in the shuffled control are possible. Both outcomes of every move are absent from test prompts on the target wheel. The scorer, cue tables, test questions and answers are isolated from optimization.

Use fresh random orders and fresh blocked orders (all three demonstrations of a combination together). Use 12 groups per family and order condition on all seeds. For each group require all four cue queries in both opposite worlds, eight free first tokens. Record newline separately. Require at least ten percentage points over each of the starting model, continued single, shuffled, both reader controls and disabling matching in the fitted model, with improvement on two or more seeds and no losing seed, in each order condition. Report each transfer direction separately. Use a third stress test with the order of the cue words reversed in both records and query. Exclude it from the primary gate.

Measure whether a whole group remains correct after editing the demonstrated direction for exactly one cue combination. Pair agreement with its nearest exception table in both polarities. Require all 16 answers across the two tables. Also test 1, 2 and 8 passes, suffix-only controls, previous single-cue performance, earlier wheel retention and held-out story loss. No model selection or promotion.
