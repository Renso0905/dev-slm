# Bi-Liquid BACA v6.5 — 6M (Relational Diagnostics)

[Model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.4 design](BI_LIQUID_V64.md) · [Evaluator](../dev_slm_liquid/v65.py) · [Panels](../dev_slm_liquid/v65_panels.py) · [Per-seed results](../reports/bi_liquid_v65.json)

**The strongest exception is seed 6302.** With remapping, selecting exactly the three matching examples raises that seed from 0 to 142 complete groups out of 300 on unfamiliar cues. The other five remapping runs together solve one group under the same intervention. A second result holds across every checkpoint. Each solves fewer complete groups with five independent rules than with one, at fixed prompt length.

This is a frozen evaluation of the six v6.3 Variable Depth controls and the 18 v6.4 continuations on an RTX 3080. Each condition has six training seeds sharing three readers. These are paired comparisons. The controls here differ from the v6.0 Balanced default, which stays unchanged. We used four passes and 0.625 input gain throughout. All 24 checkpoints replayed familiar and held-out word, pair and group counts and matching mass from v6.4. Model fingerprints and bundle metadata matched before and after evaluation.

## 1. Where is cue identity lost?

Each 63-token prompt has 12 demonstrations and a question on a different wheel. The familiar and held-out versions differ only in the names of the cues. The 100 held-out words occur in stories and were reserved from game training. Each condition has 14,400 questions across the six seeds. A group requires all four cue combinations in both opposite plays, giving 1,800 groups per condition.

For each cue, find the demonstration with the highest cosine similarity to the question at the same slot. Average across ties. The pair test uses the representation at the **second** cue and requires both cues to match. Random selection gives 50% for a single cue and 25% for a pair. At a raw single-token embedding, ties on the second cue alone yield 50% pair credit.

| Condition | Held-out single cues after input block, A / B | Held-out pairs after local features | Held-out pairs at matcher | Familiar pairs at matcher | Attention on held-out matching outcomes |
|---|---:|---:|---:|---:|---:|
| Control | 100% / 100% | 94.9% | 91.7% | 99.3% | 25.6% |
| Remap | 100% / 100% | 68.9% | 68.3% | 99.3% | 16.4% |
| Copy | 100% / 100% | 95.1% | 91.3% | 99.3% | 25.9% |
| Both | 100% / 100% | 69.0% | 69.0% | 99.3% | 15.6% |

Individual cue identity also survives in E0, E1, their combined embedding and the Prelude. The remapping arms show a large loss of pair discrimination by the local features. Even a correct nearest neighbor can receive little softmax mass. For example, the remapping arm's mean matcher cosine gap between matching and other pairs falls from 0.741 with familiar cues to 0.038 with held-out cues. This test measures accessibility by cosine, not how the decoder interprets a direction.

## 2. Does selecting the right evidence fix transfer?

Only the final Core read changes. The oracle assigns equal weight to the three outcomes with the same visible cue pair. The wrong-key comparison keeps the second cue and changes the first. The redirect comparison redistributes the model's existing mass on all 12 outcomes among the three matches, retaining every other weight. No route uses answer labels. All entries below count complete groups out of 1,800.

| Condition | Held-out natural | Wrong key | Redirect | Oracle | Familiar natural | Familiar oracle |
|---|---:|---:|---:|---:|---:|---:|
| Control | 6 | 0 | 17 | 19 | 1,562 | 539 |
| Remap | 1 | 1 | 60 | 143 | 1,505 | 475 |
| Copy | 1 | 1 | 10 | 12 | 1,307 | 385 |
| Both | 1 | 1 | 29 | 88 | 1,405 | 410 |

The oracle changes the magnitude and mix of values reaching the recurrent step. Its substantial cost on familiar questions makes it a poor upper bound. All 60 remapping groups under redirect also come from seed 6302. In the combined arm, 6302 accounts for 83 of 88 oracle groups.

## 3. Can the model use a retrieved value?

We hold the recipient's entire prefix and final query features fixed. We recompute only the final Core position for four steps with the intervened scalar, then run the original Coda and output path. A CPU check compares this shortcut with a full Core forward using the same attention intervention.

Swapping matched writes with the opposite play under oracle attention changes 71.7% of remapping predictions on familiar cues and 33.1% on held-out cues. Direction matters. Seed 6302 goes from 142 groups to zero with the swap. Seed 6301, which shares reader 1701, goes from one to 66. Opposite responses within a lineage argue for testing how the model encodes and reads direction before changing the matcher alone.

Because the oracle hurt familiar performance, we repeated the panel with a second intervention. We took the model's own attention row, all scalar writes, or both from the **same question with familiar cue names**. The recipient still sees held-out names everywhere else. This is a diagnostic that requires a paired familiar example. Both runs agreed exactly on every shared scorecard field.

| Held-out groups / 1,800 | Natural | Familiar attention only | Familiar writes only | Both together |
|---|---:|---:|---:|---:|
| Control | 6 | 35 | 6 | 21 |
| Remap | 1 | 110 | 1 | 118 |
| Copy | 1 | 18 | 5 | 17 |
| Both | 1 | 66 | 1 | 61 |

Seed 6302 contributes 100 of the 110 remapping groups with familiar attention and 107 of the 118 with the complete familiar read. Familiar attention alone even reduces individual correct words from 5,866 to 5,313 in aggregate. A better group score for one seed can coexist with worse average word accuracy. Supplying the full familiar read still leaves a large gap to the 1,505 groups solved with familiar inputs. Other differences remain in the query features and earlier hidden states.

## 4. Relational complexity at fixed length

The load panel varies how many independent binary directions determine a five-key table. Each prompt shows two demonstrations per key plus two demonstrations of a sixth, unqueried distractor. The six keys combine up, down or high with day or night. Five questions use the same demonstrations and target start. We score those questions again in the opposite play. One group always requires all ten answers.

At level k, randomly ordered query keys use direction bits 1 through k cyclically. All 2^k direction patterns occur equally often. Each level uses the same key order, display positions, source starts, distractor and target wheels as its counterparts. The 12 source-wheel and target-start combinations each have 16 pairs of opposite plays. That gives 192 groups per seed, 1,152 per condition. The target answers are absent from every prompt.

| Condition | 1 rule | 2 | 3 | 4 | 5 | Single answers, 1 → 5 |
|---|---:|---:|---:|---:|---:|---:|
| Control | 742 | 481 | 395 | 272 | 262 | 93.9% → 81.3% |
| Remap | 663 | 433 | 373 | 248 | 240 | 92.4% → 79.9% |
| Copy | 640 | 401 | 343 | 236 | 214 | 88.3% → 75.8% |
| Both | 614 | 398 | 349 | 245 | 243 | 89.2% → 77.6% |

All 24 checkpoints decline from one to five on both individual answers and groups. The control drops from 10,823 to 9,371 correct answers out of 11,520. The biggest average fall is from one to two. The one-rule condition admits a global direction shortcut. Increasing the number of independent assignments makes that shortcut less reliable. This measures interference between associations retrieved one at a time. It cannot establish a hard slot limit or the ability to compose five facts in one answer.

A separate conflict probe reverses just the earliest or latest of the three matching outcomes in the original familiar panel. Scoring the two-of-three majority, controls solve 858 and 697 groups respectively, down from 1,562. All four conditions do worse with a late contradiction. The prompt does not specify whether the last observation is an update, so interpret this as sensitivity to evidence order.

## Decision

Keep the default and the training recipe unchanged. The next low-cost test would compare 6301 and 6302 with the same retrieved scalar while varying the query features, then repeat on both other reader lineages. Check the sign of the target-versus-opposite logit margin and require improvement on multiple readers without losing familiar groups. The data do not yet support a general matcher repair, an embedding change or a particular number of memory slots.

## Reproduction

Use the tokenizer and filtered story cache from v6.4, the six v6.3 expansion bundles and the completed v6.4 directory including its local `summary.json`. Choose an unused destination.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
python -u -m dev_slm_liquid.v65 $tokenizer $cache $control $out checkpoints/v65-repeat.json
python -m pytest -q tests/test_liquid_v65.py tests/test_liquid_v64.py
```

The evaluator checks the v6.4 plan, vocabulary pools, prompt and label hashes, seed order and checkpoint identity. The scorecard stores cosine gap and nearest-neighbor credit in that order for each stage and slot. The margin is the logit for the correct word minus that of the opposite play. A pair requires both greedy predictions. The load panel has ten answers per group, all other panels have eight. No optimizer, training data updates or external benchmark runs are involved.
