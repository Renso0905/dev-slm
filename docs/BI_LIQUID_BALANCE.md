# Bi-Liquid BACA v5.9 — 3M (Balanced)

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Practice protocol](BACA_BALANCE_PROTOCOL.md)

The family index uses v5.9 — 3M (Balanced) for the balanced endpoint of #93. This retrospective name distinguishes the parent from the [v6.0 — 3M (Continued)](BI_LIQUID_V6.md) model trained from it.

**Mixing 16 game windows and 16 story windows in every update gave the strongest combination of skills.** Compared with the game-specialized checkpoint from [#92](BI_LIQUID_FORMATS.md), held-out story loss fell from 13.463 to 7.117. The score across four wordings rose from 20 to 21 of 36 on fresh orders. The protected bank retained and revised its records across every fit. The harder reasoning skill remained concentrated in two seeds.

## Results

The audit column uses 49,152 next-token decisions across three seeds on the same 16,384 target positions. Accuracy counts exact greedy token hits. The two reasoning columns require 32 answers per group across four wordings. The earlier wheel score includes newline.

| Schedule | Confirmation loss | Audit loss | Audit accuracy | Repeat /36 | Fresh /36 | Wheels /432 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting checkpoint | 13.455 | 13.463 | 0.045% | 20 | 20 | 432 |
| Balanced | 6.999 | 7.117 | 22.67% | 20 | 21 | 426 |
| Stories last | 7.199 | 7.302 | 20.24% | 0 | 0 | 0 |
| Games last | 10.343 | 10.406 | 0.19% | 22 | 21 | 432 |
| Games only | 12.308 | 12.322 | 0.09% | 18 | 18 | 427 |
| Stories only | 6.740 | 6.859 | 26.40% | 0 | 0 | 0 |
| Shuffled | 6.990 | 7.102 | 22.86% | 0 | 0 | 429 |

Balanced and games-last both met the development criteria. Those criteria use lower story loss on each seed and panel, no decrease in either total reasoning score, at least 95% of the starting wheel pairs, and preserved memory. The games-last result exposes a limitation of those criteria. Even though the correct tokens received more probability on average than at the start, only 94 of 49,152 were the top prediction. Balanced training produced 11,144 correct predictions on the same panel.

The three half-and-half schedules saw the same examples. Ending with stories eliminated the tested reasoning and wheel performance. Ending with games favored game performance. Mixing the sources kept most of the story-only benefit and most of the original game performance. When evidence was shuffled, the model achieved similar story accuracy but solved no complete conditional groups.

### What was retained

| Seed | Audit loss before → balanced | Repeat before → balanced | Fresh before → balanced | Fresh starting groups retained | Wheel pairs after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1701 | 14.225 → 7.053 | 0 → 0 | 0 → 0 | 0 of 0 | 144 |
| 1702 | 11.912 → 7.083 | 11 → 11 | 12 → 11 | 11 of 12 | 144 |
| 1703 | 14.250 → 7.214 | 9 → 9 | 8 → 10 | 7 of 8 | 138 |

On both sets of orders the balanced Core kept **18 of 20** previously solved groups. It gained two on repeat and three on fresh orders. Requiring every answer to end with a newline gave 19 and 20 groups respectively. A one-group increase on these related probes is weak evidence for improvement. The stronger finding is the recovery of story prediction while retaining most earlier reasoning successes.

The frozen reader solved zero opposite pairs on the primary panels. Query-only replay also solved zero pairs. With learned matching disabled, the balanced model solved zero complete primary groups. On the wider #92 probes it still solved zero groups on either reserved arrangement (BXA and BAX) and zero with cue words absent from game practice. Presenting familiar words in reverse order throughout gave 18/36, unchanged from the start.

In the exploratory story control, matching the predictions to another story's targets reduced balanced audit accuracy from 22.67% to 6.03% and raised loss from 7.117 to 8.812. This supports use of local or broader context. The starting point had been heavily specialized on games. These scores measure recovery from that regression. They establish neither fluent generation nor general language mastery.

All 18 runs achieved 24/24 paired answers on each of the two live subjects both before and after training. With bank state withheld, each control scored 0/24. Each frozen parent reached ceiling on the 15 standard memory checks, including 256/256 capacity. The protected pathway and the neural game pathway are explicitly selected. Automatic routing remains untested.

## What was tested

This [issue #60](https://github.com/Renso0905/dev-slm/issues/60) study follows [the format experiment](BI_LIQUID_FORMATS.md). There, practice with varied wording helped transfer between familiar cue vocabularies while story prediction worsened. The [protocol](BACA_BALANCE_PROTOCOL.md) fixes the design and development criteria. Nothing here changes the default model.

All 18 continuations start from the corresponding mixed #92 checkpoint (seeds 1701–1703). The active Core, including its learned matching operation, is the only part updated by the optimizer. Frozen input and output layers are shared with the protected parent. The total is **2,883,067 entries** including the preserved parent and lexical tables. Each RTX 3080 fit uses four passes, 768 updates, 32 windows per batch and 59 causal predictions per window. All receive **1,449,984 next-token predictions**. The optimizer and learning rate schedule match #92. No external weights, task-specific entailment supervision, rule labels, answer choices or probe examples enter training. The external benchmark stayed sealed.

| Schedule | What the Core sees |
| --- | --- |
| Balanced | 16 game and 16 story windows in every batch |
| Stories last | 384 game batches followed by 384 story batches |
| Games last | The same two blocks in reverse order |
| Games only | Fresh mixed-format play throughout |
| Stories only | Filtered stories throughout |
| Shuffled | Same as balanced, with independent outcome swaps between opposite twins on the conditional game |

The three half-and-half schedules preserve exactly the same 12,288 examples per source in the same order within each source. The two single-source controls extend the corresponding stream to 24,576 windows. Shuffling keeps the starts, cues, positions, both outcomes across each pair of twins and earlier wheel rehearsal. This changes the consistency of evidence within a play.

### Language

The input is the project's hash-verified, leakage-filtered story cache. Each window is drawn from a single document. The study skips the earlier 4,096 training windows and verifies unique 60-token prefixes across training and evaluation. Each of the two evaluation panels has 256 separate 64-prediction passages per seed, 16,384 predictions in total per seed. Confirmation repeats the #92 panel. Audit uses another disjoint set. Story loss is mean negative log likelihood in nats per token, lower is better.

For an exploratory check, score the same predictions against the next tokens of a different story at the same positions by cyclically shifting targets by one row within each evaluation batch. This keeps token frequencies fixed. A difference measures the benefit of matching predictions to the right context. It cannot distinguish local phrase prediction from long-range reasoning.

### Neural reasoning

Repeat all 15 formats from #92 and add 384 new prompts over the four primary formats. Fresh problems change demonstration order and rotate the exceptional combination. The vocabulary, wheel identities and four-combination structure are familiar. Only single-cue and agreement plays appear in the coherent conditional training data. The probes use exception rules with every combination demonstrated.

A group requires eight free first words, covering all four cue combinations with each of two opposite directions. The main measure requires the **same group across four wordings** (original, both vocabularies replaced, records alone replaced and question alone replaced). That means 32 correct words, with newline scored separately. Each column has 12 groups per seed, replayed on three seeds. The repeated and fresh orders are related development tests. They should not be pooled as independent samples.

The bank, pointer, cursor and engineered reader never participate in Core scoring. For the repeated prompts the two reader controls come from #92. For the new prompts both are rerun on the full text and six pages. We also score query-only inputs and replay each model with uniform pooling in place of learned matching.

### Protected memory

Each fit starts with 24 pairs of opposite worlds, one live bank per world. Each bank contains two subjects. Before training, the protected parent writes and answers questions about both. The two updates for one subject are encoded in advance on CPU, kept outside the bank and committed after update 384. The original banks are queried again after update 768. A pair counts only when both free answers and their newlines are correct. The memory events give no gradients or tokens to the active Core.

This checks whether a separate protected path preserves and revises a live store during training. Routing is explicit. The adapted Core has no direct bank interface. The standard 15-check battery runs once per frozen parent, with weight fingerprints rechecked after every fit.

## Reproduce

Use the project Python environment. Set the tokenizer, v4.9 export, #89 wheel blocks, #90 rehearsal blocks, #91 agreement blocks and filtered cache paths as in [#92](BI_LIQUID_FORMATS.md). Set `$formats` to the directory with its three pinned mixed checkpoints. Use a fresh output directory. The input weights, story data and generated checkpoints stay local. New runs can produce different weights.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/balance-repeat'
$inputs = @($tok, $root, $wheels, $previous, $interactions, $formats, $cache, $out)
python -m dev_slm_liquid.balance_probe @inputs
python -m dev_slm_liquid.balance_train @inputs
python -m dev_slm_liquid.balance_eval @inputs
python -m dev_slm_liquid.balance_report @inputs --dest "$out/report.json"
```

The [scorecard](../reports/bi_liquid_balance.json) contains hashes, per-seed results, memory checks and criterion outcomes. Each reasoning panel vector gives first words /96, opposite pairs /48, complete groups /12, complete groups including newline /12 and newline count /96. The `solved` and `exact` fields identify individual groups. Training times may overlap other jobs.
