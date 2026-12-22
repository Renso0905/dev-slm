# Bi-Liquid BACA · Learning a hidden direction without the reader

**The original BACA Core learned to infer a hidden rule without the engineered reader.** All three seeds transferred to unseen wheel combinations at the longer training budget. They solved 400/432 paired audit cases, including termination, compared with 2/432 from matched shuffled training and zero with the Core residuals disabled. At one third of the training budget there was little separation from shuffled observations. Keep the default model and memory path unchanged. Direct bank recall failed after adaptation.

[Protocol](BACA_WHEEL_PROTOCOL.md) · [Seed-level scorecard](../reports/bi_liquid_wheels.json) · Issue #60

## What the network had to infer

Four three-word wheels define possible moves. For example, one cycles through red, green and blue. Another cycles through one, two and three. A play has a hidden direction. The network observes several moves and completes the next observation on a different wheel. An example pair, abbreviated to three demonstrations, illustrates the task.

| Demonstrations | Identical prefix | Expected next word |
|---|---|---|
| red then green · green then blue · blue then red | one then | two |
| red then blue · green then red · blue then green | one then | three |

Neither answer occurs in either prompt. Word counts and final query tokens match. The two wheels in each evaluation prompt never appear together in a training play. Individual words and wheel transitions are familiar. A model has to use the evidence to choose between the two directions. The generator's wheel indices and directions never enter the model.

The full frozen BACA reader and the reader with prompt residuals suppressed each received the complete prompt and all six evidence pages at eight passes. Both got zero paired answers across the three splits. This directly tests the reader on this format. The neural experiments use only causal token inputs, with no supplied memory, state store, cursor, pointer, choice list, register boundary or answer-specific head. First-token accuracy uses greedy output over all 8,192 tokens. The model must change its answer correctly for both twins to get credit. Token-level checks covered all 1,152 distinct prompts across the three splits and the three-source stress test. Strict scoring also requires the next generated token to be a newline.

## Controls and training

Each of three in-project v4.9 starts (1701–1703) received paired streams. The shared condition records eight forward play observations per sequence. At each step a randomly chosen start moves in the shared direction, with a 1/16 chance of slipping. One in five cues on average is a stationary hold. Each sequence samples from one adjacent wheel pair. The independent control exchanges complete observations between opposite plays independently at each position. Every batch retains the exact same observations, starting tokens, word frequencies and positions. Only consistency across observations changes.

All 31 next-token positions contribute equally, including unpredictable starts and punctuation. No benchmark data, task-specific entailment labels, evaluation examples, derived chains or supervised rule labels were used. Training consists entirely of synthetic developmental play. The unmodified external benchmark was not run.

- **Original Core** starts from v4.9. Only the recurrent block is eligible for updates. All other tensors, including loop controls and the tied vocabulary, are checked by hash. An exact copy of the 462,048-weight starting block keeps the total at 2,918,331 entries including lexical tables.
- **Pooled Core** is an exploratory replacement following the weak original results. It learns local features of four consecutive prelude states and projects them to one scalar per token. A causal running sum divided by the square root of prefix length passes through tanh. A shared neural update repeatedly refines each position from the local features, their product with that scalar and the current state. There is no parser or programmed direction calculation. The frozen prelude and coda retain their own attention. The 420,640 additional parameters plus the complete original model total **2,876,923** entries.
- **Budget** is 512 updates × 64 plays × 31 predictions = 1,015,808 positions for each short arm. Each longer comparison starts afresh from its respective initialization, shares the first 512 batches with its short run and adds 1,024 new batches for 3,047,424 positions per arm. The two Core designs received identical streams for a given seed, condition and budget. Cooldown moves to the end. Each fit uses four passes, FP32 weights, CUDA BF16 autocast, AdamW at peak 0.001 with weight decay 0.01, WSD with 24 warmup and 96 decay updates, and gradient clip 1. The 24 runs used the RTX 3080. Timings sometimes overlap other jobs and should not be ranked.

## Paired transfer

Each split uses 48 pairs per panel, repeated across the same three seeds, for 432 seed-by-pair results. Each row compares matched training budgets. The fourth column suppresses all Core residuals for the original block or sets only the learned prefix summary to zero in the pooled block. The latter retains the rest of the trained neural pathway.

| Core and split | Shared /432 | Independent /432 | Suppressed /432 | Shared by seed /144 |
|---|---:|---:|---:|---|
| Original, screen | 10 | 8 | 0 | 2, 0, 8 |
| Original, confirmation | 8 | 5 | 0 | 3, 2, 3 |
| Pooled, screen | 42 | 0 | 21 | 15, 25, 2 |
| Pooled, confirmation | 41 | 1 | 21 | 12, 26, 3 |
| Longer original, screen | 396 | 3 | 0 | 141, 123, 132 |
| Longer original, confirmation | 391 | 1 | 0 | 136, 125, 130 |
| Longer original, fresh audit | **400** | **2** | **0** | **142, 126, 132** |
| Longer pooled, screen | 382 | 8 | 110 | 94, 144, 144 |
| Longer pooled, confirmation | 381 | 9 | 112 | 93, 144, 144 |
| Longer pooled, fresh audit | **388** | **6** | **116** | **100, 144, 144** |

All shared four-pass pairs also passed strict termination. Prompt suffixes alone and the untrained parent scored zero pairs. The audit was reserved for the longer follow-up. Its prompt orders are disjoint, but the templates and three model seeds are shared. The longer pooled fit passed the ten-point and seed consistency screen on the audit. It missed the no-regression requirement on the first two splits because suppressing the summary helped seed 1701 by one and five pairs respectively. The stronger result over shuffled training held on every seed. The original Core was also tested at the longer budget after inspecting the pooled results. That comparison is exploratory. It met the ten-point and seed consistency criteria on all three splits.

The longer original Core solved **140/144** pairs with consistent evidence, **140/144** after a delay and **120/144** with conflicting evidence. The four-pass score of 400/432 includes 832 correct first tokens out of 864 prompts. The two budgets differ in the number of observations, updates and onset of decay. The experiment does not isolate which of these factors caused the change.

| Audit pairs /432 | One pass | Two passes | Four passes | Eight passes |
|---|---:|---:|---:|---:|
| Longer original | 0 | 174 | **400** | 373 |
| Longer pooled | 234 | 349 | 388 | **394** |

With the original block, every seed improved from one to two to four passes. At eight passes two seeds declined and one held steady. Four was the training depth. This comparison leaves open how much of the one-pass loss comes from running a four-pass model off its trained schedule.

On the fresh audit with the longer pooled fit, six consistent moves yielded 140/144, three moves followed by three holds yielded 128/144, and nine moves with one exception per starting position yielded 120/144. All pooled seeds benefited from two passes over one. Only seed 1701 gained beyond two. This shows a benefit of additional inference on this task. No adaptive stopping was trained.

## Where the information travels

An exploratory interchange test on the longer fits swapped the earlier hidden states between the two prompts while preserving the last two query positions. The analysis counts only pairs originally solved correctly. For the original Core the prelude intervention exchanges both hidden states and the sensory values that flow directly to Core attention. The Core intervention exchanges the earlier output positions immediately before the coda. The final two hidden vectors always stay on their own side. The answers themselves are never supplied.

For the longer original block, exchanging the earlier prelude states reversed both answers in **399/400** successful audit pairs. Exchanging the earlier positions after the Core preserved **400/400**. The final query positions had therefore acquired enough information during the Core passes for the frozen coda to produce the original answer. This provides evidence of neural computation beyond reading a cue or copying a record. It does not identify a unique internal algorithm.

For the pooled Core, swapping immediately after the prelude reversed both predicted answers on 387/388 pairs. Swapping after the Core left all 288 correct pairs unchanged on seeds 1702 and 1703. Their final query states already carried enough information to choose the answer. Removing the summary reduced those seeds to 16/144 and 0/144. On seed 1701, swapping after the Core reversed 75/100 pairs, preserved 11 and broke the other 14. That seed relied more heavily on later access to the evidence. Exchanging only the scalar contributions before accumulation reversed all 288 correct pairs for seeds 1702 and 1703. It preserved all 100 correct pairs for 1701. This isolates two distinct solutions inside the neural stack, with frozen attention layers still active.

A second, post-hoc test interleaved observations from three wheels and requested a move on the fourth. Two wheels agreed and one dissented. Each group required the same query to work in both directions with all three placements of the dissenting wheel. No prior training play contained three evidence wheels. The longer original Core solved **48, 37 and 37** of 48 groups across seeds 1701–1703, totaling **122/144**. Disabling its residuals left zero. The pooled Core solved **4, 48 and 48** of 48 groups, including newline. Neither the matched independent controls nor the frozen reader with prompt updates suppressed solved any complete group. Suppressing the learned summary yielded 10, 3 and 0 groups. This test uses familiar vocabulary and one kind of cyclic transformation. It does not establish abstract entailment or general reasoning mastery.

## Costs and limitations

All 15 memory measures reached ceiling in the reserved parent path, including 256/256 full-bank pairs per seed. Directly using the adapted original Core for memory lost all 256 full-bank pairs on every seed, budget and training condition. The alternate Core has no bank interface. Use the retained parent for memory. There is no automatic routing or evidence that the trained Core can preserve a live store.

Mean held-out story NLL was 10.227 for the parent, 9.911 for the short original shared fit, 9.906 for the short pooled shared fit, 10.713 for the longer original shared fit and 10.267 for the longer pooled shared fit. The largest original regression was on 1703, from 9.855 to 11.200. The longer pooled comparison includes a regression from 9.875 to 10.345 on seed 1702. The test uses 16,384 previously filtered v5 confirmation positions. It is a regression diagnostic only.

For the next 3M comparison, hold out entire rule families. Test whether neural rule induction survives broader language training and can be used alongside protected memory. No promotion or scaling decision follows from these development probes.

## Reproduce

Use the previous study's verified tokenizer, filtered story cache and v4.9 export directory. Run in the project Python environment with a fresh output directory. Only intermediate checkpoints and local measurements go in that directory.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/wheels-repeat'
python -m dev_slm_liquid.wheel_probe $tok $root $out
python -m dev_slm_liquid.wheel_train $tok $root $out
python -m dev_slm_liquid.wheel_eval $tok $cache $root $out
python -m dev_slm_liquid.wheel_pool $tok $root $out
python -m dev_slm_liquid.wheel_eval $tok $cache $root $out --arms pool_shared pool_independent
python -m dev_slm_liquid.wheel_probe $tok $root $out --audit
python -m dev_slm_liquid.wheel_pool $tok $root $out --extended
python -m dev_slm_liquid.wheel_eval $tok $cache $root $out --arms long_shared long_independent
python -m dev_slm_liquid.wheel_patch $tok $root $out
python -m dev_slm_liquid.wheel_stress $tok $root $out
python -m dev_slm_liquid.wheel_train $tok $root $out --extended
python -m dev_slm_liquid.wheel_eval $tok $cache $root $out --arms base_shared base_independent
python -m dev_slm_liquid.wheel_patch $tok $root $out --base
python -m dev_slm_liquid.wheel_stress $tok $root $out --base
python -m dev_slm_liquid.wheel_report $out "$out/report.json"
```
