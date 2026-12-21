# Bi-Liquid BACA · Conditional transfer under 3M

**The neural Core applied familiar cue rules without the engineered reader on two of three seeds. It failed to transfer reliably to rules requiring both cues.** Rehearsal preserved the earlier skill. Keep the default model unchanged and stay at 3M.

## What the learner sees

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) continues the [wheel experiment](BI_LIQUID_WHEELS.md). In that experiment a single direction explained a whole play, apart from holds and noise. Here direction changes within a play. Each move has a start, two cues, an outcome and a newline. A fragment could read

```text
 red up day green
 gold down day white
 red up night green
```

In coherent training only one cue matters, chosen at random per play along with its polarity. Each 60-token play has three moves for each cue combination and six moves on each of two adjacent wheels. Its twin has the same starts and cues, with every direction reversed. The null control independently exchanges outcomes between twins at each move. This preserves observations and token counts at each position across a batch while breaking consistency within a play.

Only the Core trains. Every next token contributes, including starts, cues and punctuation. There are no rule labels, entailment examples, benchmark records, test prompts or supervised intermediate answers. The model sees synthetic forward play designed to support learning. This is a controlled test of transfer within that domain.

## What counts as solving a problem

Show all four cue combinations from all three starts on a single source wheel. Query a start on the opposite wheel, a pairing absent from conditional training. Neither possible answer occurs in the prompt. Reverse every demonstration and ask the same query again. The two 63-token prompts have identical token counts. Both answers must change correctly to solve a pair. Each group requires **all four pairs** for one presentation order, eight free predictions in total. Strict scoring also requires each next token to be newline. Neural decoding is greedy across the full 8,192-token vocabulary, with the engineered memory reader, pointer and cursor out of the path.

- **First** and **second** use the familiar one-cue rule types.
- **Agreement** groups up/day with down/night and reverses direction for the other two combinations.
- **Exception** gives one combination the opposite direction to the other three. All four exception locations occur equally often.

The last two families are absent from coherent training. All four cells are demonstrated at test time, so even a perfect score could reflect matching a cell and transferring its direction. Missing-cell inference, new vocabulary and abstract entailment remain open.

Each family has 12 groups per split, replayed on the same three seeds (1701–1703). The denominator 36 counts seed-by-group trials. The four splits vary presentation order and rotate exception locations. They reuse wheel identities and starts. The 1,536 prompts are unique. Treat all splits as development evidence. The [protocol](BACA_CONTEXT_PROTOCOL.md) records the sequence of decisions, including two exploratory follow-ups. This was not a preregistered study.

The gate requires a gain of at least ten percentage points over each relevant control, a positive gain on at least two seeds and no losing seed, separately for each family and split. The frozen reader with the full prompt and six pages solved zero opposite pairs, both at eight passes and with prompt updates suppressed. Query-only replay also solved zero pairs.

## Comparisons

All 30 fits used the RTX 3080 with FP32 weights, BF16 autocast, four recurrent passes, AdamW at peak 0.001, weight decay 0.01, 24 warmup steps, 96 decay steps and gradient clipping at 1. Each continuation starts from a verified [wheel checkpoint](../reports/bi_liquid_wheels.json). The total budget counts the entire v4.9 parent including lexical tables, the adapted block and any fitted stopping head.

- **Original** (`transfer`) continues the original Core after coherent wheel training. Compare identical initialization with shuffled observations (`null`), coherent observations after shuffled wheel training (`cold`), the unadapted wheel checkpoint and disabled Core residuals. The total with a reserved bank Core and stopping head is 2,922,972 entries.
- **Learned matching** (`attention`) starts from the pooled wheel Core. A shared 192 × 32 projection matches each local query to the local state preceding each scalar write via causal softmax over six times cosine similarity. The weighted sum is scaled by the square root of prefix length and passed through tanh. The recurrent block refines its state using that summary. The model has no hand-coded cue detector. Compare training with uniform pooling (`uniform`), matched shuffled training (`shuffled`) and disabling matching after training. With the retained parent and head the total is 2,887,708 entries.
- **Longer practice** starts again at the same matching initialization. Compare conditional practice throughout (`long`) against replacing every third batch with fresh plays from the earlier wheel game (`review`). The shared batches are identical. Each has a shuffled conditional control with the same replacement schedule and a matching-disabled replay. Only the short study has a separately trained uniform control.

Short fits use 768 updates × 32 plays × 59 predictions = 1,449,984 next-token positions. Longer fits use 2,304 updates and 4,349,952 predictions each. The latter change both observation count and schedule. With rehearsal, conditional practice falls by one third. A separate policy fit, where used, gets 22,656 additional next-token observations with frozen model weights.

## Conditional transfer

Each cell counts complete groups out of 36 at four passes. All successful groups also passed strict newline scoring. The last two rows use fresh orders reserved for the longer comparison.

| Continuation | Split | First | Second | Agreement | Exception |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Audit | 3 | 9 | 0 | 0 |
| Learned matching | Audit | 24 | 24 | 0 | 2 |
| Longer, new game only | Audit | 24 | 24 | 1 | 5 |
| Longer, with rehearsal | Audit | 24 | 24 | 0 | 0 |
| Longer, new game only | Final | 24 | 24 | 0 | 3 |
| Longer, with rehearsal | Final | 24 | 24 | 0 | 0 |

The original continuation cleared the gate only on the second cue across splits. Its unadapted checkpoint, disabled residuals, shuffled continuation and alternate start after shuffled wheel training each scored zero audit groups. Prior coherent practice appears useful here, but only one seed solved any first-cue groups.

With learned matching, seeds 1702 and 1703 solved every familiar group on every split. Seed 1701 solved none. Shuffled conditional practice produced zero groups on the corresponding last splits. Uniform training and turning matching off each gave zero short audit groups. Turning matching off after longer practice left zero final groups without rehearsal and three with rehearsal. The isolated gain on exceptions after longer practice (5/36 on audit) missed the threshold on screen, confirmation and final (1, 2 and 3 respectively). Familiar performance cannot support a claim of general two-cue reasoning.

### Which evidence mattered?

The longer new-game Core solved 42/144 final agreement pairs, yet completed zero groups. In an evaluation-only intervention, exchange the three scalar writes at demonstration outcomes matching both query cues between opposite worlds, leaving tokens and attention keys intact. As a control exchange three outcomes matching neither cue. Of the 42 initially correct pairs, 40 reversed both answers in the matching swap, all on seeds 1702 and 1703. None reversed on the control swap. The short matching audit showed 29/30 versus 0/30. These interventions isolate dependence on those writes in successful cases. They do not identify a unique algorithm.

On exceptions, the longer new-game runs solved 72/144 pairs including 24/36 exceptional cells. Seeds 1702 and 1703 each got every exceptional cell right and still completed just two and one groups respectively. This is why the primary measure requires the full table.

## Depth, retention and protection

Each depth column counts groups /144 on the last split available for that run. Old game counts strict pairs /432 on the earlier audit. Story loss is mean negative log likelihood on 16,384 previously filtered confirmation positions, lower is better.

| Continuation | 1 pass | 2 | 4 | 8 | Adaptive | Mean passes | Old game | Story loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 1 | 12 | 6 | 8 | 5.00 | 11 | 11.377 |
| Learned matching | 8 | 28 | 50 | 45 | 49 | 5.35 | 0 | 10.660 |
| Longer, new game only | 6 | 27 | 51 | 48 | 53 | 6.75 | 0 | 11.067 |
| Longer, with rehearsal | 3 | 26 | 48 | 47 | 47 | 5.59 | 422 | 10.166 |

The 4,641-parameter policy minimizes expected next-token loss plus 0.003 nats per additional pass on reserved observations. It takes the first median exit over depths 2–12. Replay groups prompts by chosen depth and scores both generated tokens at that depth. These are selected depths, not measured inference speedups. The extra two groups on the longer new-game run cost 2.75 more passes per prompt on average. All five adaptive successes on unseen families came from seed 1702. There is no reliable efficiency gain.

The original and pooled starting checkpoints scored 400 and 388 old pairs respectively, with story losses 10.713 and 10.267. Rehearsal preserved old-game performance even for the shuffled conditional control (411/432). It did not rescue the held-out families. No model was selected using story loss.

On the original coherent continuation only, directly exposing the adapted block to memory sessions gave 0/256 full-bank pairs on each seed. A request-local view with the pristine v4.9 Core and shared frozen outer weights passed all 15 memory checks on every seed, including 256/256 capacity. The pooled variants lack a bank interface. No automatic routing or live-store migration was tested.

**Next 3M question.** Can the model learn to bind both cues when a single cue stops being sufficient during practice? Use a broader distribution of unlabeled forward observations with additional cues, hold out entire interaction types again, and retain rehearsal and the opposite-world controls. The current training stream always rewards a single-cue solution. These results alone cannot distinguish that training limitation from insufficient capacity. The external benchmark was untouched.

## Reproduce

Use the project Python environment and a fresh output directory. Set `$tok` to the verified v8k tokenizer, `$root` to the v4.9 export directory, `$cache` to the verified filtered story cache and `$wheels` to the [previous study](BI_LIQUID_WHEELS.md) checkpoint directory. Each seed requires the exact `base_shared`, `base_independent` and `long_shared` blocks pinned in [the wheel scorecard](../reports/bi_liquid_wheels.json). These local weights and corpora are excluded from Git. A new training run can produce different weights.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/context-repeat'
python -m dev_slm_liquid.context_probe $tok $root $out
python -m dev_slm_liquid.context_fit $tok $root $wheels $out
python -m dev_slm_liquid.context_attention $tok $root $wheels $out --arms attention uniform shuffled
python -m dev_slm_liquid.context_probe $tok $root $out --final
python -m dev_slm_liquid.context_attention $tok $root $wheels $out --arms review long review_null long_null
python -m dev_slm_liquid.context_eval $tok $root $wheels $out --cache $cache
python -m dev_slm_liquid.context_stop $tok $root $wheels $out
python -m dev_slm_liquid.context_trace $tok $root $wheels $out
python -m dev_slm_liquid.context_report $tok $cache $out "$out/report.json"
```

The [scorecard](../reports/bi_liquid_context_transfer.json) contains fingerprints, training times, peak allocations, controls and per-seed results. Each panel vector gives correct first tokens /96, opposite pairs /48, complete groups /12, strict groups /12, newline count /96 and an optional exit histogram. In each summary, `passes` is the gate result. `by_depth` contains counts at fixed depths. Timings can overlap evaluation jobs.
