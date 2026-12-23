# v7.7 developmental curriculum

**Review draft · zero training updates · issue #152**

The central experiment is whether the same small network can learn a procedure, use it on unfamiliar material, and change its answer when only the external evidence changes. Keep facts replaceable. A falling language loss, a successful lookup and a successful investigation answer three different questions.

**Decision requested after review** — accept or revise the data contract and measurement rules before preparing any pilot. Training, corpus construction, private panel generation and sealed evaluation remain on hold. There is no automatic promotion.

## What is frozen

| Item | Identity |
|---|---|
| Source of record | [a7b80a07](https://github.com/Renso0905/dev-slm/tree/a7b80a07aec21ecccd100fb5ac6b1b76fe1f4f5a), including inherited v7–v7.6 code |
| Bundle | baca-v7.7.0, scratch seed 7101, step 0, 100,000,000 parameters, 8,192 tokens |
| Checkpoint SHA-256 | `1efe5069c66c3f7eaf777f5b2e0ab9fb56f11304d3f7667213bdc0ec6d9c7f63` |
| Tokenizer SHA-256 | `e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c` |
| Local archive | `checkpoints/v77-frozen/{initial.pt,tokenizer.json}` in this worktree, separate read-only copies excluded from Git |
| Review files | [Lock and stage settings](../configs/v77_development.json) · [Projected ledgers](../reports/bi_liquid_v77_plan.json) · [Measurement protocol](V77_MEASUREMENT.md) |

Use the commit for the complete dependency tree. The checker fingerprints direct v7.7 Python files and three baseline reports with line endings normalized. Before a future run verify the full source diff against that commit, including inherited modules, and record the environment, driver and hardware. Require the two exact archive digests and strict CPU restore. Keep all future optimizer, EMA, memory and continuation states in new per-run paths. Never write to the archive. A read-only bit can be reversed, so repeat the hash checks after each run. Keep earlier versions intact.

The [existing audit](../reports/bi_liquid_v77_audit.json) recorded 2/25 correct verified answers with the learned configuration, 3/25 with recurrence bypassed and 25/25 using the assisted policy. The 25 cases are engineering fixtures. They establish why we need matched controls. They cannot estimate learned reasoning. Rebuild step-zero scores on independent panels before looking at any post-update output.

## Development map

Each row gives a practice emphasis and a blind test. Midpoints and exits count completed updates from the same initial state. The proposed floors refer to **whole-world success** as defined in the [measurement rules](V77_MEASUREMENT.md). They are design choices for review. No performance has been measured on these tests.

| Stage | Capability | Screen exit | Development mid / exit | Extended exit | Floor |
|---|---|---:|---:|---:|---:|
| 1 | Identity and patterns | 16 | 64 / 128 | 512 | 80% |
| 2 | Directed relations | 32 | 192 / 256 | 1,024 | 75% |
| 3 | Similarity and difference | 48 | 320 / 384 | 1,536 | 75% |
| 4 | External retrieval | 72 | 480 / 576 | 2,304 | 70% |
| 5 | Evidence composition | 96 | 672 / 768 | 3,072 | 65% |
| 6 | Cause and effect | 112 | 832 / 896 | 3,584 | 65% |
| 7 | Uncertainty and conflict | 136 | 992 / 1,088 | 4,352 | 70% |
| 8 | Rule transfer | 152 | 1,152 / 1,216 | 4,864 | 60% |
| 9 | Planning | 176 | 1,312 / 1,408 | 5,632 | 55% |
| 10 | Investigation and correction | 192 | 1,472 / 1,536 | 6,144 | 50% |

The larger blocks give extra practice to finding, combining, checking and planning with evidence. Stages are exposure intervals. They do not assume that skills emerge in this order. Measure earlier and later skills throughout.

## Lesson specifications

Examples below describe mechanics only. Exclude these examples, names and templates from scored panels. Build practice from continuous observations, independent narratives and records. A separate evaluator owns the hidden world state, answer key and interventions.

### 1 · Identity and patterns

- **Practice** — Repeated mentions of two objects, then four, with changing locations, aliases and distractors. Interleave recurring sequences with exceptions. Vary order, spelling length and which object appears last.
- **Probe** — In a new scene exchange two arbitrary labels. Predict the next identifying span before and after the exchange from the prompt alone. Require both exact. Separately test continuation of a repeated pattern with an unseen alphabet.
- **Check** — Compare with copying the last compatible mention. Break out results by distance and token length. If copying explains the gain, inspect mention order and name frequencies.

### 2 · Directed relations

- **Practice** — Introduce paired descriptions of independent events such as one device sending a signal to another, then a second event with roles reversed. Keep the same nouns. Change word order independently of the actor. Use unrelated vocabulary for the paired cue games.
- **Probe** — Predict the recipient in each of two role-reversed scenes. Require both exact, then report held-out voice changes separately. Disjoint entities and cues prevent matching a familiar string.
- **Check** — Compare with the first named entity. Tabulate reversals, same-answer pairs and performance when cue IDs are remapped. Audit pair balance before changing the architecture.

### 3 · Similarity and difference

- **Practice** — Sort by one attribute while irrelevant attributes vary, then switch the relevant attribute. Include visually similar names with incompatible roles and different names with the same role.
- **Probe** — Given two possible matches, select the named matching object in the original scene, after an irrelevant edit and after a decisive edit. Require correct preservation and correct reversal. Hold out entire attribute combinations.
- **Check** — Compare with maximum token overlap, resolving ties by display order. Record invariance and sensitivity separately. A system that never switches fails the world.

### 4 · External retrieval

- **Practice** — Move changeable properties into scoped books. Progress from one record to 8, 32 and 128 records with overlapping names, unrelated facts and rare values. Place the useful page uniformly. Rotate the answer independently of the question.
- **Probe** — Ask the same question against two fresh books whose sole relevant value differs. Require the two supported answers with valid provenance and withholding when the required page is deleted. Use 32 pages for the primary panel, 8 and 128 for difficulty curves.
- **Check** — Compare with selecting the first highest-overlap page and copying its value with no match yielding abstention. Measure candidate recall, packed recall, answer accuracy given packing, stale answers and the no-memory gap. A retrieval miss and an ignored retrieved fact call for different fixes.

### 5 · Evidence composition

- **Practice** — Simple lookups become two linked records, then two independently found operands and a computation. Introduce shared subjects, false bridges and alternate page orders. Keep the final derived value absent from the book. Use complete naturally observed calculation continuations when available.
- **Probe** — Half the worlds use two links, half two operands. Replace only the intermediate link or one operand, then remove it. Require both correct grounded endpoints with complete support and safe withholding on deletion. Report three-link probes separately.
- **Check** — Compare with a one-page reader restricted to the highest-overlap page. Inspect each required premise, selected operation and raw proposal. When packing succeeds but composition fails, inspect whether premise and proposal credit actually fired.

### 6 · Cause and effect

- **Practice** — Use independent event logs with manipulated inputs, nuisance variables, thresholds and delayed outcomes. Example mechanics include a switch controlling a valve while an indicator merely tracks the switch. Randomize both the active input and the indicator.
- **Probe** — Hold the initial state fixed. Predict an outcome from a prompt-only log after a true intervention and a placebo edit, plus the unedited case. Require all three. Hide the outcome and descendants that would reveal it. Hold out mechanisms with different surface descriptions.
- **Check** — Compare with following the correlated indicator. Report effect direction, placebo sensitivity and a separate typed cooling-rule check. The latter tests an implemented rule. General causal understanding remains an open question.

### 7 · Uncertainty and conflict

- **Practice** — Present dated revisions, missing attributes, incompatible same-status reports, confirmed replacements and near-duplicate entities. Vary whether earlier or later text contains the surviving record. Respect actual snapshot visibility.
- **Probe** — For each question create a supported case, a missing case, an unresolved conflict and a valid superseding record. Require correct grounded answers in the first and last, and no released answer in the other two. Score a precise clarification separately from passive refusal.
- **Check** — Compare with the newest visible record, abstaining on absence. Report risk and coverage together, including wrong confident answers, stale citations and unnecessary abstentions. Audit any wrong release immediately.

### 8 · Rule transfer

- **Practice** — Present multiple short demonstrations of an operation over unrelated objects, then recombine familiar operations in new settings. Separate the vocabulary of the rule from its consequences. Include examples in which the obvious lexical match fails.
- **Probe** — Supply an unfamiliar mapping through prompt demonstrations. Test two novel instances and a third instance under a changed mapping. Require all three generated spans. Hold out domains, rule compositions and generator families. Report parser-compatible and free-language prompts separately.
- **Check** — Compare with copying the answer from the most similar demonstration. Track the gap from matched familiar-domain worlds. A result confined to recognized grammar supports a narrower claim.

### 9 · Planning

- **Practice** — Use manuals and traces where individual readings must be found and combined before a final comparison. Increase from two to three and four operands, ordered subtraction and nested goals. Shuffle independent steps and add plausible dead ends.
- **Probe** — On new three- or four-operand goals, require a correct grounded result and a valid dependency order under two page permutations. Accept any legal plan. Check each step against evidence already admitted. Measure extra calls and failed dependencies. Use five operands and open-ended procedure writing as separate stretch tests.
- **Check** — Compare with the frozen fixed-plan option. Separate operand choice, plan validity, arithmetic and final emission. The bounded reduction planner cannot establish arbitrary real-world planning ability.

### 10 · Investigation and correction

- **Practice** — Introduce weak initial reports, independent corroboration and competing records accessible through a second search. Include cases where the initial report is already correct. No teacher hint identifies which claim is suspect.
- **Probe** — Pair a misleading lead with a clean control. Require an observable initially wrong internal hypothesis, a model-initiated search exposing decisive counterevidence, and a corrected supported result in the misleading case. Require preservation of the right result in the clean case. Use the same snapshot and budget throughout. No hints, retries or externally inserted corrections.
- **Check** — Compare with challenge disabled. Separately count correct on first attempt, correction given an initial error, damage to correct answers and unresolved cases. A first-pass success is useful and earns task accuracy, but supplies no observed correction. If intermediate hypotheses cannot be recovered faithfully, report correction as unmeasurable and defer that claim.

## Constructing the future stream

1. **Partition before tokenizing.** Freeze corpus provenance, licenses, generation code, seeds, family IDs and checksums. Split by connected world, document, entity set, rule family and template ancestry. Keep development, readiness, confirmation and sealed material out of training, caches, indexes and rehearsal. Any authorized reference book must be scoped and timestamped. Future records, copies of the target continuation and evaluator fields are forbidden.
2. **Apply the [project blueprint](SLM_BLUEPRINT.md).** Use scratch weights only. Zero task-specific entailment supervision. Reject derived-pair co-occurrences at distance two or greater, inverse paraphrases and symbol aliases across all 53 held-out chains at sentence and window level in external text and memory. Deduplicate normalized token sequences and audit near duplicates across splits. Apply the same screens to generated material. Only the authorized forward corpus may enter the replay pool. Keep its documented five cross-suite overlaps visible. Never access the sealed harness during development.
3. **Build eight ordered queues.** Preserve the frozen 100-window proportions below throughout. First enumerate `Development.layout` for the full horizon. Allocate successive unique source slots to each stage using its actual counts. Generate enough rows for the whole run so modulo indexing never wraps. Check every slot and hash the final ordering. The report uses shape placeholders only.
4. **Spiral earlier skills.** In stage 1 use introductory examples throughout. From stage 2 reserve one in five eligible units per non-replay queue for fresh earlier-skill examples, rotating evenly across prior stages. Use floor rounding within a queue. A relation pair is one indivisible unit. Split remaining units evenly between a simple form and a harder form in order, with the odd unit assigned to the harder form. Keep authorized replay separate. Early books can have one item, early manuals one step and early revisions one clear replacement.
5. **Verify actual windows.** Proposed shape is 128 inputs and 129 IDs including the final shift. Boundary 16 gives a 17-ID prefix including BOS and 112 scored next tokens. Each update contains 128 windows, 16,384 inputs and 14,336 targets. Use natural within-document spans. For typed cases require a whole parseable prefix and an observed answer at the first scored position followed by continuous source text. Never pad with answer copies, splice unrelated documents or feed operation, path, verdict or gold source labels. Reject ambiguous token boundaries and truncated answers. Audit prefix-length selection bias with variable-length held-out probes.
6. **Prove feasibility first.** Inventory real row counts, length rejections, depth, parse hits, target-prefix matches and book sizes by queue. For stages 5–10 require at least 10% of non-replay windows to be eligible for observed computational credit, with both credit terms witnessed on accepted and rejected development examples in a future read-only diagnostic. Verify unique aligned targets manually on 32 sampled rows per queue. Fail closed if source scarcity, replay eligibility or the fixed cut prevents this design. Revise the plan openly before changing a frozen interface.

| Queue | Per 100 | Practice source |
|---|---:|---|
| text | 25 | Coherent prose, descriptions and event sequences, including ordinary language throughout |
| naming | 10 | Local bindings, aliases, references, units and roles |
| relations | 20 | Adjacent opposite text-only pairs, shared cues per pair, disjoint alternate IDs ≥16 |
| books | 20 | Visible semantic and episodic records, distractors and multi-record dependencies |
| manuals | 10 | Procedures, measurements, conditions and independently observed outcomes |
| revision | 8 | Time, corrections, conflicting reports and provenance |
| analogy | 5 | Matched structures under new names and domains |
| replay | 2 | Authorized forward material only, capped at floor of 2% for the run |

The fixed mix rotates across batch boundaries. Screen replay is 491 of 24,576 windows. Report input, target, unique, repeated and externally read token counts separately. Memory reads consume compute even when outside the training-token ledger.

## Run design for later approval

| Independent horizon per arm | Updates | Input positions | Scored targets | Purpose |
|---|---:|---:|---:|---|
| Screen | 192 | 3,145,728 | 2,752,512 | Engineering and directional signals only |
| Development | 1,536 | 25,165,824 | 22,020,096 | First full developmental assessment |
| Extended | 6,144 | 100,663,296 | 88,080,384 | Separately approved durability and scale test |

- **Before a screen** — Review the plan, prepare and audit the data and evaluation harness, then request explicit training approval. Only after approval use a disposable 24-update stability run on development-only engineering data with the same shape and representative worst-case books. Compare uninterrupted and resumed runs across update 12, including next layout, optimizer state, RNG, retrieved IDs and losses. Discard both. Record separate costs. Require finite losses, finite gradients, matching ledgers and stable memory. Target under 9 GiB peak reserved on the 10 GiB RTX 3080, including optimizer and EMA. Measure seconds per update for each depth and evaluation cost before projecting time.
- **Screen** — Start each arm from the archive, run sequentially on the same device. Pair full with old_loss on seed 7701, identical sources, stage order, visibility, remapping and token counts. The pair costs 6,291,456 training inputs plus separate diagnostics. Measure raw and verified gains on the small panels. Continue to a larger study only after human review of a stable run, active credit, zero wrong grounded releases and positive changes over step zero in both retrieval and composition. If the old objective ties or wins, report it and review credit before scaling.
- **Development** — Start fresh. Pre-register the primary horizon and all panels. Compare full and old_loss plus a full-model shuffled-order control with identical examples globally, shuffling within queues while preserving pairs. This isolates the value of lesson order. Use matched schedule and world seeds 7701, 7702, 7703, all with the same initial weights. Nine runs cost 226,492,416 training inputs. Budget one paired comparison at a time. One seed is exploratory. Keep any M0/M1/M2 comparisons on equal total training tokens.
- **Extended** — A separate experiment starting at zero, contingent on development evidence and local cost. Never append updates to a shorter schedule. Confirm transferred skills on fresh families. A full pretraining budget and any comparison to a 7B system require separate decisions.
- **Frozen settings** — One stream identity per run, one optimizer update per complete batch. Use the native split Muon and AdamW trainer, base rate 0.0001, no boost or reader protection, gradient clipping at 1, CUDA BF16 autocast and raw weights as primary. Preserve 5% warm-up, plateau to 85% and cosine decay to 5% of base. Keep learned control, exploration during training, no program prior, early pair remapping over four of every six steps in the first eighth and the built-in coverage fade over the first two thirds. Record actual depths after batch-wide promotion from scheduled 2/4/6 rounds. Place demanding lessons into suitable scheduled batches where possible. Report lost depth contrast.
- **Checkpoints** — Save to unique run directories after completed updates at zero, midpoints and exits. Record stream identity, book digest, cursor, optimizer, EMA, RNG, environment, effective settings and input/target counters. Keep resumable state separate from compact scorecards. Evaluate on isolated copies without mutating training RNG or stores. Check disk capacity before retaining checkpoints. A stage miss does not authorize extra practice, a stream swap or a schedule restart.

## Reproduce the review checks

From the worktree root with the project environment active, run these read-only checks.

```powershell
python -m tools.v77_plan --archive checkpoints/v77-frozen
python -m pytest tests/test_v77_plan.py -q
```

Omit the archive argument on machines without the private files. The default checks only tracked fingerprints, configuration and projected ledgers. The tests use synthetic Boolean outcomes. Neither command trains a model. The real corpus, evaluation implementation, hardware trial and all developmental results are pending.
