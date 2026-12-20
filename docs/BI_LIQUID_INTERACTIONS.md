# Can practice with two cues transfer to a different rule?

**Yes, within a familiar format on two of three seeds.** Practicing either interaction let those two models handle the other one perfectly, including changes to individual pieces of evidence. Training for the same number of steps on one-cue rules gave at most 2/36 complete groups on either unfamiliar family. One seed continued to fail, and reversing the cue words broke the skill on all three. Stay at 3M.

## What changed from #90

The [previous experiment](BI_LIQUID_CONTEXT_TRANSFER.md) always let the learner succeed with one cue. To see whether that explained the failures, we gave it practice where both cues matter. The [protocol](BACA_INTERACTION_PROTOCOL.md) was written before fitting. These are development tests on known families, with new prompts. The external benchmark stayed sealed.

An observation like `red up day green` shows a move around a three-word wheel. There are four possible combinations of up/down and day/night. Every play has a twin in which each move goes in the opposite direction. In the **agreement** family, up/day and down/night share one direction and the other combinations take the opposite direction. In the **exception** family, one combination reverses the direction used by the other three. Both overall direction and, where applicable, the location of the exception vary by play.

Each seed starts at its #90 rehearsal checkpoint. Every third batch practices the original wheel game, and another third practices single-cue rules. The remaining third varies across four matched continuations.

| Practice | Variable batch | Unseen family tested |
| --- | --- | --- |
| Single | More single-cue plays | Both |
| Shuffled | Outcomes exchanged independently between twins at each move | Control for coherence |
| Exception | Three combinations agree and one differs | Agreement |
| Agreement | Direction depends on whether the two cues agree | Exception |

The number of occurrences of each move at every position is identical across arms when counting both twins. The evaluator regenerates and fingerprints the streams, checks shared batches and independently decodes the coherent moves to verify the exclusions. Random shuffling can occasionally produce a coherent sequence by chance.

Only the recurrent Core including its learned context matching was updated. The frozen input and output layers still contribute to neural decoding. Each run counts **2,883,067 entries** including the preserved v4.9 parent and lexical tables. The previous stopping head is omitted. The 12 RTX 3080 continuations each use four passes and 768 steps × 32 plays × 59 next tokens = **1,449,984 predictions**. All positions receive ordinary causal language loss. There are no rule labels, answer choices, entailment supervision or probe examples in the training stream. The optimizer and schedule are the same as the short runs in #90.

## What the tests require

Each prompt shows three demonstrations of each combination on one wheel. A new start is supplied on the opposite wheel. Neither possible answer appears in the prompt. The two worlds have equal token counts and identical query text. The model generates freely over the full vocabulary without a pointer or reader. Scoring checks both the first word and subsequent newline.

- A **pair** requires the right answer in both opposite worlds. A **group** requires all four pairs for the same demonstrations. Strict groups also require all eight newlines.
- A **one-cell edit** pairs an agreement table with the exception table differing at one cue combination only. The three demonstrated outcomes for that cell change. To pass, the model must change just the corresponding answers and keep all others correct across both worlds, 16 answers in total.
- **Random** mixes the demonstrations. **Blocked** keeps the three demonstrations for each combination together. **Reversed** exchanges the order of cue words in demonstrations and questions, with fresh presentation orders. It tests sensitivity to format. Its scores are excluded from the primary criterion.

The 1,152 unique prompts are disjoint from #90. Each condition and family has 12 groups repeated on the same three seeds (1701–1703). A denominator of 36 counts seed-by-group trials. It does not represent 36 independent training runs. The primary criterion requires at least ten percentage points over each control, improvement on two or more seeds and no loss on any seed, separately for random and blocked orders. Each transfer direction is assessed independently.

## Findings

At four passes both directions met the planned criterion in random and blocked orders. Each number counts complete groups out of 36. The single-cue and shuffled columns refer to the same held-out family as the trained arm. The last column requires successful application of both tables after the one-cell edit.

| Practice → test | Order | Trained | Prior | Single | Shuffled | Matching off | Edit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exception → agreement | Random | 24 | 0 | 0 | 0 | 0 | 24 |
| Exception → agreement | Blocked | 24 | 0 | 0 | 0 | 0 | 24 |
| Agreement → exception | Random | 24 | 1 | 0 | 0 | 0 | 24 |
| Agreement → exception | Blocked | 24 | 0 | 2 | 1 | 0 | 24 |

All 24 complete groups per row also terminated correctly. The same two seeds (1702 and 1703) got all 12 groups each in both arms, including every one-cell edit. The third (1701) got zero complete groups even on the practiced rule types. On random orders it got 46/96 and 49/96 held-out first words and only one opposite pair in each direction. The results depend strongly on the starting checkpoint. No seed was dropped.

The engineered reader received the whole text and six memory pages. It solved zero opposite pairs on every panel both at eight passes and with prompt updates suppressed. The neural query by itself also solved zero pairs. Replacing the learned matching operation with uniform pooling at evaluation eliminated every complete held-out group in the primary comparison.

On random orders, swapping the three matching scalar writes across opposite worlds reversed both outputs in 61/97 correct agreement pairs and 59/97 correct exception pairs. Exchanging three writes matching neither cue reversed zero in each case. This intervention measures reliance on the learned context pathway in successful cases. It does not explain every prediction.

### Limits

All four cue combinations were demonstrated. Matching a cue combination and applying its direction on another wheel is enough to succeed. This study leaves missing-case inference, general entailment and novel vocabulary open.

The planned reversed-word stress test produced zero held-out groups in either direction. An exploratory replay then kept the random panel fixed and swapped only the cue words in the records, query or both. These are correct opposite pairs /144 at four passes.

| Test family | Unchanged | Records only | Query only | Both |
| --- | ---: | ---: | ---: | ---: |
| Agreement after exception practice | 97 | 5 | 0 | 1 |
| Exception after agreement practice | 97 | 5 | 0 | 0 |

For example, changing `up day` to `day up` in just the query also reduced newline generation to 15/288 and 10/288 respectively. The model appears sensitive to the expected sequence format, so the drop cannot be attributed solely to a failure of reasoning. This replay involved no additional fits. All original scores and hashes matched. The supplementary measurements are under `cue_swaps` in the per-seed random panel.

### Extra passes and retained skills

| Practice → test | Random groups at 1 / 2 / 4 / 8 passes | Blocked groups at 1 / 2 / 4 / 8 passes |
| --- | --- | --- |
| Exception → agreement | 0 / 14 / 24 / 24 | 1 / 16 / 24 / 24 |
| Agreement → exception | 2 / 13 / 24 / 24 | 2 / 14 / 24 / 24 |

Four passes improved on two, and eight produced no additional complete groups. These are fixed-depth measurements. They do not establish autonomous stopping.

| Arm | Familiar single-cue groups /72, random | Original wheel pairs /432 | Story loss |
| --- | ---: | ---: | ---: |
| Prior | 48 | 422 | 10.166 |
| Single | 48 | 431 | 10.404 |
| Shuffled | 48 | 432 | 10.609 |
| Exception | 48 | 407 | 10.437 |
| Agreement | 48 | 432 | 10.544 |

Earlier wheel scores include newline and use the #89 audit. The original game remains strong with rehearsal, though exception practice lost 15 pairs relative to the starting point. Mean story negative log likelihood on 16,384 previously filtered confirmation positions worsened in every arm. The retained parent fingerprint was verified. This experiment did not exercise live bank access or change the default model.

## Reproduce

Use the project Python environment with a fresh output directory. Set `$tok` to the verified v8k tokenizer, `$root` to the v4.9 export directory, `$wheels` to the #89 directory containing `long_shared` weights, `$previous` to the #90 directory containing the pinned `review` blocks and `$cache` to the filtered story cache. These inputs are local. The [prior study](BI_LIQUID_CONTEXT_TRANSFER.md) describes producing them. Exact fingerprints are required, so freshly trained replacements can differ.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/interaction-repeat'
python -m dev_slm_liquid.interaction_probe $tok $root $wheels $previous $out
python -m dev_slm_liquid.interaction_train $tok $root $wheels $previous $out
python -m dev_slm_liquid.interaction_eval $tok $root $wheels $previous $out --cache $cache --dest "$out/report.json"
```

The [scorecard](../reports/bi_liquid_interactions.json) stores each seed's reader controls, hashes and measurements. Panel vectors contain first-token hits /96, correct pairs /48, complete groups /12, strict groups /12 and newline count /96. Each `edits` count is the intersection of the complete agreement and exception groups at the same depth. Training times can overlap other jobs.
