# Bi-Liquid BACA v5.6–5.9 development screen

**The ordered reader can select the answer without the Core's residual updates on these problems.** On confirmation the variable-depth model solved 96 of 96 pairs at eight passes. Suppressing those updates while reading the prompt preserved all 96. Suppressing them only while decoding the next token left one successful pair. The difference is mostly in termination. It would be premature to use the full reader's score as evidence for scaling neural reasoning.

Keep frozen v4.9 and the four-pass default. This is an exploratory study under #60. The [scorecard](../reports/bi_liquid_reasoning.json) includes training and evaluation fingerprints, per-seed counts, pass histograms, held-out losses and memory checks. No checkpoint is promoted.

## v5.6 — What additional computation buys

Each cell below gives screen / confirmation successes on the variable-depth continuation. The panels use single-hop rebinding, an ordered three-hop fork and five- and six-hop ordered chains. Each panel has eight development worlds, two prompts per world and three model seeds. A strict success needs both free answers, each a single token followed by a generated newline. The same worlds recur across seeds. The long subset contains both five- and six-hop panels.

| Intervention | First token /192 | Strict pairs /96 | Long pairs /48 | Mean prompt passes |
|---|---:|---:|---:|---:|
| Four passes | 120 / 114 | 48 / 48 | 0 / 0 | 4 |
| Eight passes | 192 / 192 | 96 / 96 | 48 / 48 | 8 |
| Twelve passes | 128 / 128 | 64 / 64 | 32 / 32 | 12 |
| Existing cue count | 192 / 192 | 93 / 93 | 48 / 48 | 4 |
| Learned stop | 103 / 93 | 43 / 34 | 3 / 3 | 4.24 / 2.25 |
| Learned stop without ordered cursor | 68 / 77 | 26 / 27 | 2 / 3 | 4.26 / 2.25 |
| No ordered cursor | 64 / 77 | 24 / 25 | 0 / 1 | 8 |
| Ordinary episodic attention and pointer | 0 / 0 | 0 / 0 | 0 / 0 | 8 |
| Keep only first Core residual per call | 192 / 192 | 44 / 41 | 16 / 20 | 8 |
| Zero Core residuals throughout | 192 / 192 | 7 / 1 | 0 / 0 | 8 |
| Zero Core residuals on prompt only | 192 / 192 | 96 / 96 | 48 / 48 | 8 |
| Zero Core residuals on suffix only | 192 / 192 | 6 / 1 | 0 / 0 | 8 |

The last two interventions and the learned stop without the cursor were follow-ups after seeing the first screen. A zero residual sets the final interpolation gate to zero. All passes still run. The prelude, history mixing, loop embeddings, attention caches, local read state, binding walk, lexical tables, selection and pointer remain available. Therefore the intervention tests the contribution of the Core block output to the residual stream. It cannot isolate all neural computation or assign a percentage of intelligence to code. Removing the cursor leaves binding intact. The ordinary pointer control bypasses binding and path readout while preserving the supplied records. Removing machinery from an already trained system can itself disrupt performance.

The matched fixed-seven training control also achieved 96 / 96 strict pairs at eight passes in both phases, including 96 / 94 with prompt residuals suppressed. Its learned stop achieved 33 / 26 and cue counting achieved 92 / 87. Longer inference helped on long problems for both training schedules. Seed 1703 failed all pairs at twelve passes in both arms and both phases. On confirmation, variable seeds 1701 and 1702 stopped every prompt at two passes. Seed 1703 stopped at two or three. The extra capacity question remains open.

### Training design and costs

Each run begins at its seed's verified in-project v4.9 export. The starts, filtered TinyStories splits and separate held-out windows follow the [previous study](BI_LIQUID_PASSES.md). No external weights, benchmark materials, answer labels or graph depths enter training. These are short continuations. The lexical tables were built on a broader corpus and are inactive for story loss.

- Seeds 1701–1703 each use two disjoint splits and both schedules. Each run consumes 131,072 target positions. The first 56 batches of 32 × 64 positions update the model with terminal causal next-token loss. Fixed training uses seven passes. Variable training shuffles five copies of depths 2–12 plus one seven, seeded by model seed. Both spend 392 batch passes. The outer32 optimizer uses base LR 0.0004, WSD with 3 warmup and 11 decay steps, clip 1, FP32 weights, BF16 autocast and 1,024-position CE slices.
- The last eight batches use a frozen model at twelve passes, another 96 batch passes in each arm. Score every exit from 2 to 12 on the same next token. A 4,641-weight head learns a conditional stopping probability from the current 256-channel state. Minimize expected terminal NLL plus 0.003 nats per extra pass, forcing remaining probability to exit at twelve. The head uses AdamW at 0.003 for 128 updates of 128 positions each. The cost and decision threshold are exploratory choices.
- At inference stop the first time cumulative exit probability reaches one half. Each learned request runs individually and reuses the actual cache depth. No plan enters the head directly. The reader can influence the observed state. The cue control uses the existing visible chain length, minimum two and fallback four, on homogeneous panels. All ordered controls use the same extended eight-cue reader.
- Full bank sessions use the rank-24 checkpoint guard and four passes. All 15 checks reached ceiling at all 12 final checkpoints, including 256/256 full-bank pairs per run. Supplied-record experiments use the uncorrected trained model. The 3M accounting includes 2,009,665 neural weights, 446,618 lexical entries, 4,641 stopping weights and 520,674 corrections, totaling **2,981,598**. The bank and optimizer state are separate.

| Schedule | Held-out seven-pass NLL | Median training seconds | Median peak allocated MiB |
|---|---:|---:|---:|
| Fixed seven | 7.0272 / 6.9830 | 13.76 / 13.98 | 551.4 / 550.4 |
| Variable 2–12 | 7.0604 / 7.0237 | 13.88 / 13.67 | 839.0 / 839.8 |

Timings on the RTX 3080 with PyTorch 2.9.1+cu130 include head fitting and exclude guard construction and evaluation. Some CPU jobs overlapped. The measurements do not establish a serving speedup.

## v5.7 — Uncertainty

The variable model answered 72/72 supported questions per phase, including distractors and contradictions about a different item. It rejected **0/96** unsupported questions in each phase. A threshold of 0.5 on maximum non-question-mark single-token probability preserved the supported scores and rejected 34 / 46. The confidence proxy combines vocabulary and copy mass. The scorecard gives its answerability Brier error by condition. Confidence missed every missing item property in both phases. Invalid completions are recorded separately from abstentions.

A grammar-specific check requiring a unique owner-to-item and item-to-color link rejected all 96 and preserved all 72 supported answers in both phases. It can withhold an answer without supplying a replacement value. This result establishes a useful software control. Learned uncertainty remains open.

## v5.8 — Transfer

Each pair holds the question fixed and changes records to force a different answer. Strict variable-model scores out of 24 per phase were 21 / 20 for changed entity vocabulary, 24 / 23 for a new sequence of verbs, 24 / 24 for an intermediate node before diamond convergence, 24 / 24 for summer facts with winter distractors and **0 / 1 for inverse queries**. Ordinary memory attention and the unassisted pointer scored zero on every panel. The season probe always asks about summer. Vocabulary is new to these templates and may occur in the underlying stories. These small development probes do not establish relational frame mastery. The external harness and sealed tests were untouched.

## v5.9 — Generation

The adjective and noun must come from separate records. Swapping ownership changes both. Free greedy decoding permits spans, stops at newline and caps output at six tokens. Both the ownership prefix and an explicit request for color and item scored **0/48** exact responses per phase. The model emitted a newline too early. A two-query comparator uses the generated noun in a second query for its color and assembles the two returned words in the requested order. It achieved 48/48 in each phase. Software supplied the order and final newline. This separates available information from autonomous composition.

## v6.0 and the 5M pilot

The [untrained candidate](../dev_slm_liquid/core_pilot.py) adds a shared 256 → 2,368 SwiGLU residual on every recurrent step, preserving existing attention and memory interfaces. It adds 1,818,880 weights. Reserving the existing tables, head and an estimated 709,858 guard entries gives **4,989,662** total. This is a planning estimate. Recount the actual guard before deployment. Only CPU shape, parameter and optimizer partition checks were performed for this design.

Before using a 5M comparison to decide on 10M, freeze larger, independently generated panels with different templates and graph families. Include problems on which the current reader cannot determine the answer by itself. Repeat the prompt and suffix interventions. Compare first-token choice, termination, uncertainty, transfer and free generation separately at matched tokens, depth and memory conditions. Report failures and full BACA hardware costs at each size. A 30M pilot and the proposed 60M allocation remain conditional on those results.

## Reproduction

Use a fresh output directory and the verified tokenizer, filtered story cache and v4.9 export root from the previous study. Run from the repository root with the project Python environment active.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/reasoning-repeat'
python -m dev_slm_liquid.autonomy $tok $cache $root $out
python -m dev_slm_liquid.reasoning_depth $tok $root $out
python -m dev_slm_liquid.reasoning_panels $tok $root $out
python -m dev_slm_liquid.reasoning_report $tok $cache $root $out "$out/report.json"
```

The first timing run used a callback in the shared recursive loop. The historical package checks detected that source change. The final experiment uses a local prompt loop and the unchanged shared decoder. Replaying all 96 head-fitting batches reproduced the same state and loss hashes. Rerunning both learned policies on all 12 snapshots reproduced the pass histograms, first-token counts and strict pair IDs. Timing and peak allocation refer to the original measurements.

Development indices start at 101000 and 111000 for depth and 500 later for the other panels. The two phases reuse templates. No results here constitute a preregistered independent test or authorization to scale.
