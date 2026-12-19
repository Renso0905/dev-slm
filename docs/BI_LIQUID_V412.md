# Bi-Liquid BACA v4.1.2 at 2M

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Previous frozen diagnostics](BI_LIQUID_V411.md) · [Training](../dev_slm_liquid/study_v412.py) · [Evaluation](../dev_slm_liquid/score_v412.py) · [Scorecard](../reports/bi_liquid_v412.json)

## Results and decision

**Keep v4.1 as the reference.** On the same competing stream, v4.1.2 learned to distinguish familiar device names much better across all three seeds. It still usually answered both questions alike on new names and failed the strict predicate and composition tests. These are synthetic development measurements on three initializations of the same cases. They do not estimate performance on an independent benchmark.

### What the curriculum changed

| Model and stream | Familiar conflicts /576 | Unseen conflicts /576 | Unseen matching /576 | Owner pairs /360 | Item color pairs /360 | Strict predicate /360 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1 simple | 3 | 5 | 576 | 318 | 329 | 0 |
| v4.1.2 simple | 20 | 17 | 576 | 356 | 343 | 0 |
| v4.1 competing | 116 | 6 | 563 | 7 | 295 | 0 |
| v4.1.2 competing | **490** | **18** | 576 | 28 | 272 | 0 |

On the competing stream, paired familiar successes per seed rose from 2, 102 and 12 to 149, 157 and 184 out of 192. For unseen names the counts moved from 3, 1 and 2 to 1, 9 and 8. The architecture gain on familiar names was 374 histories with competition and 17 without. The gain on unseen names was 12 in either curriculum. Each v4.1.2 run saw only four device nouns in structured training. Familiar successes can include memorized examples.

For unseen conflicts v4.1.2 gave identical answers to both questions 521/576 times, down from 564/576. It got the first device right 166 times and the second 391 times. Both models always returned valid buttons. Mean absolute cosine between keys for the same button on different devices fell from 0.970 to 0.833. The candidate saturation fraction on the first write fell from 75.4% to 21.5% and the rate clamp fraction from 82.6% to 55.7%. Saturation counts coordinates with absolute tanh above 0.99. Lower saturation did not deliver reliable device selection.

### What went wrong on facts

Introducing competition reduced ordinary paired ownership lookup from 318 to 7 for v4.1 and from 356 to 28 for v4.1.2. These questions use three owners with one verb, a different structure from training. The matched design shows a large curriculum effect. It cannot isolate the effect of the verb alone. Under competition, changing only the query verb gave 29 versus 17 correct direct pairs on the original records. Changing only the records gave 8 versus 40 for “has” and 7 versus 35 for “saw”. Neither model handled all four cases in a world.

All four main arms scored 0/360 on ordinary paired composition, on the new question form, and on each missing-link abstention probe. Competing color pairs scored 0, 1, 0 and 0 out of 360 in table order.

A **post-hoc frozen replay** of the two competing-stream models separated returning an item from choosing the wrong color. On the original “has” color question, v4.1 returned 251 items and 109 colors. **v4.1.2 returned 360 items and zero colors.** It also produced only items after switching the records or query. These counts require a word and newline. An item response can itself be wrong.

| Mean on the original competing color question | v4.1 | v4.1.2 |
| --- | ---: | ---: |
| Learned copy gate | 0.9978 | 0.9972 |
| Final path mass on requested intermediate item | 20.53% | 29.41% |
| Final path mass on requested color | 5.483% | 0.197% |
| Final path mass on competing color | 5.620% | 0.196% |
| Path favors requested color in both record assignments /360 | 0 | 2 |
| Color responses with gate bypassed /360 | 144 | 15 |

With record assignments swapped, both versions scored zero correct pairs with the learned path, bypass, fixed 0.5 and within-record shuffling. The near-open gate can amplify a poor path, and bypassing it leaves the underlying routing failure unresolved. The comparisons change the pointer at both emissions while preserving learned weights. The scorecard also contains the query-only contrasts.

### Memory after other observations

| Model and stream | Immediate | Retained | Delayed feedback | Return to A | Force A |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1 simple | 360 | 120 | 14 | 58 | 120 |
| v4.1.2 simple | 360 | 36 | 36 | 0 | 36 |
| v4.1 competing | 348 | 123 | 54 | 47 | 123 |
| v4.1.2 competing | 349 | 150 | 63 | 13 | 150 |

Each column counts correct pairs out of 360. Retention on the competing stream varied from 0, 105 and 18 to 120, 0 and 30 out of 120 per seed. The aggregate gain is unstable. Both saved the pre-switch slot unchanged in 720/720 histories. The number routed back to it fell from 256 to 176. Forcing the saved slot restored the retention score. Both retention before the switch and context selection after it need work. No main arm passed both same/opposite transfer tasks in any pair.

### Single-seed controls

These runs start from v4.1 on the competing stream, seed 1701. The final row combines hybrid keys, controlled drive and query routing. Conflict columns count histories out of 192, saturation is a percentage and the four fact columns count worlds out of 120. Cosine is the mean absolute overlap for one action across unseen devices.

| Variant | Familiar | Unseen | Cosine | Saturation | Owner | Item color | Strict predicate | Composition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1 | 2 | 3 | 0.972 | 83.8 | 4 | 82 | 0 | 0 |
| Product | 157 | 8 | 0.713 | 65.7 | 5 | 112 | 0 | 0 |
| Hybrid | 152 | 4 | 0.869 | 85.4 | 3 | 79 | 0 | 0 |
| Controlled drive | 3 | 0 | 0.976 | 19.0 | 8 | 73 | 0 | 0 |
| Query router | 1 | 0 | 0.954 | 75.8 | 7 | 74 | 0 | 0 |
| Record-only capacity | 11 | 0 | 0.959 | 85.6 | 4 | 12 | 0 | 1 |
| Fixed gate | 17 | 2 | 0.967 | 86.1 | 2 | 91 | 0 | 0 |
| Combined with penalty | 3 | 2 | 0.925 | 64.4 | 0 | 109 | 0 | 0 |
| Action with penalty | 161 | 1 | 0.978 | 87.8 | 4 | 115 | 0 | 0 |
| Full v4.1.2 | 149 | 1 | 0.763 | 29.0 | 17 | 59 | 0 | 0 |

The product and hybrid controls each reproduced the familiar-device gain on this seed. The action-only penalty run also fit familiar names despite near-collinear same-button keys on unseen devices. Contextual action features can carry earlier device information. This experiment cannot identify the source of the gain uniquely. The drive control substantially reduced saturation on its own. Neither query routing nor fixing the gate solved predicate selection.

### Next experiment

Test the product and hybrid keys with a normalized additive control across multiple seeds. Randomly reassign a larger pool of device names to roles, retain a disjoint noun set and score both device orders. Keep a fixed share of simple fact completions when adding competing ones. Cross that change with the two-device curriculum independently. Measure direct predicate selection and valid color responses before spending more capacity on the gate. Use the same token budgets and keep composition, delayed feedback and context switching evaluation-only.

## Design

The opt-in model has **1,999,359 registered and inference parameters**, up 1,025 from v4.1. Both versions use four Core passes, a 32 × 16 liquid slot, the same context bank and the learned path gate. Earlier defaults and checkpoint formats are preserved.

- **Compound keys.** For completed structured readings, RMS-normalize the causal device and action features separately to get u and v. The hybrid key projects u + v + u ⊙ v through the existing key map and normalizes the result. The product control uses u ⊙ v alone. Both change span scaling as well as the interaction. Unstructured prompts retain the original fallback.
- **Record selection.** At each Core pass, concatenate the pointer's two 16-channel query features from the current token. Compare a learned projection of that vector with a learned projection of each pooled record. Add their cosine similarity times 6 × sigmoid(strength) before normalizing start positions. The two bias-free 32 → 16 projections and one scalar account for all new weights. No verb IDs or correct record labels enter routing. The capacity control feeds the record into both projections. Its extra score is independent of the question while the existing Core can still use it.
- **Liquid dynamics.** Scale the product drive by 1 / sqrt(1 + mean(drive²)) before the candidate and clock projections. This limits drive RMS while retaining the original time constants, rate bounds and delta write. Candidate saturation can still occur.
- **Copy gate.** The main model retains the learned gate. A separate v4.1 control uses a fixed strength of 1.0 on the log path throughout training and inference, omitting 257 weights. The fixed CopyPath heuristic stays off.

## Matched curriculum

The main experiment crosses two architectures with two curricula on initialization seeds 1701, 1702 and 1703. The same development cases recur across seeds. Each seed is a training replicate. The simpler stream is a new token-matched control. Earlier v4.1 scores from different streams are historical context only.

| Arm | Architecture | Curriculum |
| --- | --- | --- |
| simple | v4.1 | One repeated device and unambiguous verbs |
| simple412 | v4.1.2 | Same simple stream |
| matched | v4.1 | Two devices and competing verbs |
| v412 | v4.1.2 | Same competing stream |

Each run starts from scratch with shared weights checked for equality. All 400 updates use batches of eight, alternating between 200 button and 200 fact updates. The hybrid Muon/AdamW schedule uses learning rate 0.001, weight decay 0.1, 20 warmup steps and 80 decay steps. Only the directly demonstrated word and newline are scored. Item names appear as direct answers. Training supplies no derived answer, inverse, selected record or intermediate step for a composed question. The geometry controls add a key-only regularizer with no outcome labels. No pretrained weights, external corpora, sealed evaluations or external benchmark access are involved.

| Per run | Prompt positions including the first answer word | Evidence tokens | Scored targets |
| --- | ---: | ---: | ---: |
| Button | 32,972 | 135,088 | 3,200 |
| Fact | 13,600 | 54,400 | 3,200 |
| Total | 46,572 | 189,488 | 6,400 |

Evidence counts reflect visible tokens per example before deduplicating identical encodings. The same device pair, panel, press order and four possible winner assignments occur in each button block. The simple control sees the queried device's two demonstrations twice. The competing stream sees both devices once each and asks both questions in separate rows. All rows have independent states and the same context code within a block. Each history contains four readings on one panel, before the bank can establish a reversal. Tests compare batched training writes with individual session writes. Evaluation uses the actual bank.

Both fact streams include “has” and “saw” equally, with two items, two colors and four person–verb–item records. The simple control assigns each statement to a different person. In the competing stream two people each occur with both verbs and both items. Half the fact batches complete a person–verb statement and half a color statement. Every scored fact continuation must appear verbatim in supplied records. Training pairs have opposite color-index parity. The development generator draws colors of the same parity. Vocabulary and individual facts may recur. The curricula also differ in distinct entities per history, so the contrast measures the curriculum as a whole.

## Reading the diagnostics

- **Conflicting devices.** Two devices on one panel require different buttons. Both responses must be the correct word followed by newline. Each run has 192 conflicting and 192 matching histories from 12 ordered device pairs, four panels and two press orders. Development nouns are lock, bell, wheel and boatman. The familiar control uses kite, lamp, drum and wagon. It measures fit on the training vocabulary.
- **Predicate selection.** Worlds 360–479 cross two record assignments with two query verbs. The strict direct test requires all four correct item answers. The query-only test keeps records fixed and asks for both verbs. The record-only tests fix one query and change the assignments.
- **Composition.** The original 120 worlds test two ownership assignments under the same color question. An unrelated edit, record reversal and paraphrase probe stability. Competing color questions are scored separately. Another 120 worlds at indices 4000–4119 use “Which color is on the item the doctor has?” with the appropriate person. Missing links and unfamiliar items are evaluation-only. All scoring uses free generation without answer options. Invalid responses count as misses.
- **Retention.** The main arms also use the previous CPU FP32 battery. After two demonstrations, 16 completed unrelated readings precede the retention question. The separate delay condition inserts 16 events between each press and its outcome. First return to A follows a switch to inverted rules on B. Forcing the saved A slot is an offline diagnostic.
- **Mechanism controls.** Eight additional runs use seed 1701 on the competing stream. The expanded geometry penalty is 0.05 times mean squared cosine over all six distinct key pairs across four device–button combinations. It is tested with combined and action-only addresses. The single-seed comparisons are exploratory.

## Reproduction

Use a fresh output root. Training refuses to overwrite a snapshot. Scoring skips completed files and checks that evaluation leaves each fingerprint unchanged. GPU training can vary slightly on replay.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$out = 'checkpoints/v412-repeat'
& $py -m dev_slm_liquid.runtime $tok "$out/initial.pt" --v412 --gain 0.125
& $py -m dev_slm_liquid.study_v412 $tok $out
& $py -m dev_slm_liquid.study_v412 $tok $out --seeds 1701 --arms product hybrid drive router capacity fixed geometry action_geometry
& $py -m dev_slm_liquid.score_v412 $tok $out
& $py -m dev_slm_liquid.score_v412 $tok $out --trace
$env:OMP_NUM_THREADS = '1'
& $py -m dev_slm_liquid.score_v412 $tok $out --retention
& $py -m dev_slm_liquid.score_v412 $tok $out --combine "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v412.py
```

To load the paired models, call `dev_slm_liquid.study_v412.restore(Path("checkpoints/v412-repeat/1701/v412.pt"))` and use the analogous `matched.pt` path. The snapshots contain model weights and run statistics, with no optimizer state.
