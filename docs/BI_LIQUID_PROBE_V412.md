# Bi-Liquid BACA v4.1.2 follow-up

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Original experiment](BI_LIQUID_V412.md) · [Verified scorecard](../reports/bi_liquid_probe_v412.json)

## Findings

**Keep v4.1.2 as the reference.** The strongest result is a diagnosis of context selection. The strongest training candidate for retention is the 16-name hybrid with mixed facts. The product key improved device selection against the other two keys on identical data, but it did not reliably transfer across vocabularies and seeds. None of the six conditions solved predicate selection or composition.

### Device identity and generalization

Each conflict column counts histories with **both devices correct out of 576**. The last three columns use the original unseen set. Same response counts conflicts on which the model returned the same answer to both queries. Overlap is the mean absolute cosine of write keys for the same action on different devices.

| Arm | Familiar conflicts | Original unseen | Extra unseen | Matching /576 | Same response /576 | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v412 | 490 | 18 | 40 | 576 | 521 | 0.833 |
| mixed4 | 483 | 31 | 50 | 550 | 538 | 0.858 |
| wide | 109 | 6 | 2 | 576 | 557 | 0.956 |
| mixed16 | 138 | 67 | 11 | 576 | 498 | 0.921 |
| mul16 | 144 | 101 | 25 | 576 | 449 | 0.846 |
| add16 | 12 | 10 | 2 | 576 | 557 | 0.954 |

**Addressing.** On the same 16-name mixed stream the product key scored 101, hybrid 67 and normalized addition 10 on original unseen names. The same ordering held on the second set with 25, 11 and 2. For product, the three seeds contributed 85, 12 and 4 successes to the first set and 8, 16 and 1 to the second. For the original baseline they contributed 1, 9 and 8, then 0, 11 and 29. For mixed4 they contributed 11, 13 and 7, then 46, 3 and 1. The best aggregate in each column depends heavily on one initialization.

**Exposure.** With competing facts, expanding the vocabulary cut familiar successes from 490 to 109 and reduced performance on both unseen sets. Each device received fewer examples at fixed budget. Adding the mix to the expanded vocabulary improved the held-out counts from 6 to 67 and 2 to 11. Device and fact training share parameters, so this comparison cannot establish a mechanism.

| Exploratory pair test | Previously paired /2256 | New combinations /480 | Two long names /144 |
| --- | ---: | ---: | ---: |
| wide | 210 | 28 | 33 |
| mixed16 | 410 | 46 | 32 |
| mul16 | 462 | 72 | 37 |
| add16 | 42 | 6 | 7 |

Even product solved only 15% of the new combinations in the length patterns represented in training. Its modest advantage on previously paired devices (20.5%) is compatible with sensitivity to pair exposure. The smaller two-long-name condition has a distinct length distribution.

### Mixed curriculum and direct lookup

All entries are correct pairs or strict four-answer worlds out of 360. The first two columns use ordinary three-owner records. The next three test direct retrieval with competing verbs. The last two ask for colors under competing relationships.

| Arm | Owner | Item color | Fixed has, swap records | Fixed saw, swap records | Both verbs × both assignments | Composed, swap records | Composed, change query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v412 | 28 | 272 | 40 | 35 | 0 | 0 | 0 |
| mixed4 | 26 | 245 | 11 | 9 | 0 | 0 | 25 |
| wide | 39 | 217 | 36 | 27 | 0 | 1 | 1 |
| mixed16 | 15 | 269 | 1 | 5 | 0 | 0 | 0 |
| mul16 | 29 | 245 | 13 | 12 | 0 | 0 | 1 |
| add16 | 40 | 240 | 10 | 15 | 0 | 0 | 6 |

Mixing simple facts did not rescue ordinary ownership at either vocabulary size. Item color lookup improved with the mix only at 16 names. The 25 mixed4 query-only successes all came from seed 1702 and failed to extend to record swaps. Ordinary paired composition and both missing-link abstention probes scored zero in all arms. Only wide scored a single correct pair on the additional wording.

### Relationship progression

Each sequence counts paired preference on passes one through four. Color outputs count valid color words with newline on the original question, regardless of correctness. All columns use 360 cases, with the final column showing free answers after removing cross-record links.

| Arm | Requested item | Requested color | Early item then final color | Color outputs | Correct pairs after link removal |
| --- | --- | --- | ---: | ---: | ---: |
| v412 | 40, 81, 106, 123 | 0, 1, 2, 2 | 2 | 0 | 0 |
| mixed4 | 18, 28, 40, 43 | 0, 0, 0, 1 | 1 | 240 | 1 |
| wide | 66, 82, 81, 82 | 0, 7, 2, 4 | 4 | 124 | 0 |
| mixed16 | 9, 12, 14, 22 | 0, 0, 1, 1 | 0 | 127 | 0 |
| mul16 | 28, 41, 33, 42 | 0, 0, 0, 1 | 0 | 120 | 0 |
| add16 | 12, 17, 29, 31 | 0, 0, 0, 1 | 0 | 186 | 0 |

The original model improved its intermediate preference across passes, yet rarely favored the correct endpoint. Removing joins left 126 baseline paired item preferences on pass four versus 123 intact. Mixed4 produced 240 color responses but no correct record-swap pairs. Predicting the right type of answer and tracking the relation were separable. Near-zero scores with and without joins limit causal interpretation.

## Context restoration

There are **two distinct losses**. On baseline v4.1.2, 349 of 360 immediate pairs were correct. After 16 unrelated writes that dropped to 150. After a switch to inverted rules on another panel the native reader recovered just 13. All 720 pre-switch A states survived the switch bit for bit. An intact slot can contain a state that already lost the useful association.

| Baseline selector | A selected /720 | Both answers correct /360 |
| --- | ---: | ---: |
| Native soft read | 176 | 13 |
| Hard selection, same rules | 176 | 13 |
| Remove active bonus | 440 | 63 |
| Remove required lead | 664 | 122 |
| Remove both, retain cosine floor | 720 | 150 |
| Unique exact cue with native fallback | 720 | 150 |
| Force saved A | 720 | 150 |

The 0.8 similarity floor never rejected the correct baseline slot. The active bonus plus required lead meant that A needed a raw cosine advantage of 0.25. Ambiguity kept B active in 544/720 histories. Eliminating the soft mixture alone made no difference to paired correctness. Seed 1702 illustrates the limit of any selection fix. It retained 0/120 pairs after just two filler observations. Perfect access could recover none at the end. Seed 1701 retained 120/120 and the native selector recovered 13.

Removing both rules caused 252 switches in 720 absent-panel controls versus zero for native v4.1.2. A unique literal match preserved the baseline's zero switches on that control. On the observed B query, native decoding scored 178/360 versus 177/360 with an exact cue. The diagnostic's fallback inherits the native behavior when cues are missing. An exact override depends on stable labels and should be tested for drift and reuse before adoption.

### Retention and return by condition

All entries are correct pairs out of 360. The numbered columns count unrelated observations before querying A. The last two columns use the first query after switching to B.

| Arm | Immediate | 1 | 2 | 4 | 8 | 16 | Native return | Exact cue diagnostic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v412 | 349 | 315 | 222 | 177 | 160 | 150 | 13 | 150 |
| mixed4 | 329 | 248 | 234 | 228 | 228 | 221 | 77 | 221 |
| wide | 360 | 360 | 240 | 240 | 240 | 240 | 25 | 240 |
| mixed16 | 360 | 360 | 360 | 358 | 324 | 309 | 135 | 309 |
| mul16 | 360 | 355 | 311 | 261 | 247 | 238 | 69 | 238 |
| add16 | 360 | 360 | 360 | 339 | 287 | 240 | 99 | 240 |

Mixed16 retained 71, 118 and 120 pairs across seeds versus 120, 0 and 30 for v412. Native return for mixed16 remained unstable at 34, 101 and 0. The exact-cue intervention recovered the available retention score for each arm. It inherited 28 absent-panel switches for mixed16 versus 168 with both selection rules removed. These are frozen controls and the native scores remain the main comparison.

## Recommendation

1. Test a unique, previously observed context cue as a narrow read-time override. Require controls with renamed, repeated, ambiguous and missing cues and separate checks for staying on B. Keep the conservative native fallback under evaluation.
2. Keep mixed16 for retention studies and mul16 as an addressing control. Use new names and more seeds, and separate vocabulary breadth from exposure per device. A single aggregate device score is insufficient for promotion.
3. Prioritize selecting the requested predicate on direct facts and tracking the endpoint across passes. Keep composed supervision out. A stronger copy bias has little evidence to act on when the path favors neither color reliably.

## Design and controls

These are development experiments before v4.1.3. The original v4.1.2 model remains the default for this study. The code adds an optional normalized sum, data streams and frozen probes. It makes no change to the deployed context controller or the four-pass readout.

| Scorecard name | Names in structured training | Fact stream | Device and action key before projection |
| --- | ---: | --- | --- |
| v412 | 4 | Competing | Hybrid |
| mixed4 | 4 | Progressive mix | Hybrid |
| wide | 16 | Competing | Hybrid |
| mixed16 | 16 | Progressive mix | Hybrid |
| mul16 | 16 | Progressive mix | Product |
| add16 | 16 | Progressive mix | Normalized sum |

The first four rows form a 2 × 2 comparison of device vocabulary and fact curriculum. The last three share identical streams for the addressing test. Device and action features u and v are individually RMS-normalized. The three inputs to the same learned key projection are u + v + u ⊙ v, u ⊙ v and u + v. All use the v4.1.2 controlled drive, learned gate and query-conditioned record routing. The fixed CopyPath heuristic stays off.

### Budgets and isolation

- Seeds 1701, 1702 and 1703 vary initialization. They share the development cases and underlying stream per condition. These are three training replicates. Pooled denominators include repeated cases. All comparisons are descriptive.
- The original three snapshots from commit `98e8c9f` were reloaded for frozen evaluation only. The other 15 runs began from random initialization. All arms have **1,999,359 registered and inference parameters**. The optimizer covers every parameter exactly once. Initial weights within a seed agree across the variants.
- Every run has 400 updates of eight examples, alternating 200 button updates and 200 fact updates. Identical four-pass compute schedules use the [original optimizer and learning-rate schedule](BI_LIQUID_V412.md). Per arm the counts are 46,572 prompt positions including the first answer word, 189,488 evidence tokens before encoding reuse and 6,400 scored targets.
- Only the directly demonstrated continuation and newline are trained. There are no composed targets, entailment labels, intermediate steps, special copy rules or new losses. No external data, pretrained weights, sealed evaluations or external benchmark access were used. Development nouns and labels never supply a training signal.
- The report builder replays the stream digests, checks the original token budgets, validates model fingerprints across probes, compares normal answers with traced answers and checks the baseline against the archived scorecard. Checkpoints and individual probe files remain local.

### Vocabulary and curriculum

Each button block shows both devices on one panel with both actions and every assignment of winning buttons. The expanded stream randomly replaces each identity within its original token length. Within a block the mapping is one-to-one and shared across all examples. It preserves panel, target, press order and the four readings. The four original names remain in the larger pool, with fewer exposures per name.

The simple facts assign four statements to four different people. The competing facts use two people, each occurring with both verbs and both items. The mix uses 25%, 50%, 50% and 75% competing examples across four equal training quarters. Each run with the mix sees 800 simple and 800 competing fact examples. Targets, record counts and the balance of item and color completions stay fixed. Changing this curriculum also changes the number of people per example. The schedule and the mixture were evaluated together.

### Scoring

All behavioral answers are freely generated and require a correct word plus newline. For device conflicts, both questions must be correct in one history. The same four familiar names (kite, lamp, drum, wagon) are used for every arm. Two disjoint development sets test transfer. The original set has lock, bell, wheel and boatman. The extra set has chair, rope, tray and trumpet, matching the original training vocabulary's token lengths. Each set includes all ordered pairs on four panels in both press orders, giving 192 conflicts and 192 matching histories per seed.

The additional exploratory pair test uses one deterministically assigned panel per unordered pair, both device orders, both press orders and all four outcomes. Of 120 possible pairs in the larger pool, 94 appeared in training, 20 were unobserved combinations with lengths represented in training and six were unobserved pairs of two three-token names. It uses CPU FP32 batched writes checked against individual banks. Its denominators and panel coverage differ from the main device probes. Pair exposure was observational.

The fact battery repeats the [original probes](BI_LIQUID_V412.md). The strict direct predicate test requires four correct answers to cross the two verbs and both record assignments. Ordinary and competing color composition require both ownership assignments. Another 120 development worlds use a different prompt. The GPU fact decoder uses bfloat16 autocast. Device writes use CPU FP32 and their main responses use CUDA FP32.

### Following a relationship across four passes

On 120 competing worlds per seed, the frozen trace records the final register's path at each Core pass before the first answer. Only after decoding, the scorer sums mass over all occurrences of each target token. A preference requires strictly more mass for the requested item or color than its competitor in **both** versions of the world. This comparison does not require the token to be globally highest. The early-to-late count requires paired item preference on pass one or two, then paired color preference on pass four. These measurements show alignment with the requested path and cannot establish a discrete internal reasoning chain.

The record contrast swaps verbs while keeping the question fixed. The query contrast changes only the requested verb. The intervention zeroes cross-record identity links at every pass and both emissions. It preserves the learned carry coefficient, which can attenuate the remaining signal. Pass one must remain identical. Neither the trace nor the intervention feeds evaluation labels to the model.

### Returning to an earlier context

The CPU FP32 battery repeats the two button demonstrations for one device in panel A, then writes the same unrelated green-valve observation 16 times. Panel B reverses the valve feedback, triggers a split and demonstrates inverted rules for the original device. A return query asks about A with no further writes. There are 240 individual histories per seed and 120 counterfactual answer pairs. Slot routing and correct answers use different denominators.

Native selection requires raw cosine at least 0.8 and a lead of at least 0.15 after adding 0.10 to the active slot. Ambiguity keeps the active slot. The hard control removes soft mixing after selection. Subsequent controls also remove the bonus, the lead requirement or both, retaining the 0.8 floor. Forcing A is an oracle diagnostic. A separate check asks about B, and another tests switching for a panel absent from this bank. Absent-panel switches measure behavior, with no gold answer assigned to the absent panel.

A post-hoc diagnostic compares the visible panel token sequence with each slot's last recorded cue. A unique literal match reads that slot directly. Missing or duplicate matches use the native reader. It uses existing signatures and no gold slot labels. Its applicability to reworded or reused cues is untested. A separate frozen replay measures retention after 1, 2, 4 and 8 distractors as well as 0 and 16.

## Reproduction

Use a fresh output root and the three original snapshots. Training refuses to overwrite models. Each evaluation pass skips completed files. The scorecard requires a full set. GPU training can vary slightly on replay.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$baseline = 'G:/dev-slm-v412/checkpoints/v412'
$out = 'checkpoints/probe-repeat'
& $py -m dev_slm_liquid.study_v412 $tok $out --arms mixed4 wide mixed16 mul16 add16
$env:OMP_NUM_THREADS = '1'
foreach ($screen in 'decisions','paths','context','detail','pairs') {
    & $py -m dev_slm_liquid.probe_v412 $tok $out $baseline $screen
}
& $py -m dev_slm_liquid.report_probe $out reports/bi_liquid_v412.json "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_probe_v412.py tests/test_liquid_v412.py
```
