# Curriculum and training blueprint for the unified 2M model

**Proposed research protocol v1.0 | 17 December 2026 | Issue #38 | Model revision 1e3a201**

See [Phase 5H](PHASE5H.md) for the current review candidate, matched evidence controls and proposed staged retention measurement.
The [Phase 5C](PHASE5C.md) allocation and [Phase 5B](PHASE5B.md) dose and five-point limit remain in force. Training remains unauthorized.

## 01. What the pilot must demonstrate

**Research question.** Can one small language model learn to use a new reference book, derive relationships that the book never states, and act correctly when one fact or the goal changes, with its weights frozen?

Train language and relational responding together from the first part of development. Keep particular facts, events and procedures available outside the model. Change their assignments across worlds so that reading the current evidence is consistently useful. Preserve ordinary English so the model can recognize the same problem in unfamiliar prose.

> The decisive experiment is to give the same frozen model two editions of an unfamiliar book. Change one relationship between editions. The answer should change exactly where that relationship matters and stay stable everywhere else.

### Scope of the proposal

| Decision | Specification |
| --- | --- |
| One model | M3-2M-UNIFIED, seed 1701, random initialization. One continuous trajectory with periodic snapshots. No comparison models. |
| Capacity | 1,968,936 inference parameters. 2,083,624 including three multi-token heads and the register predictor. Vocabulary 8,192. |
| Pilot | About 100 million input positions on one RTX 3080. Review at 10M and 25M before committing the remainder. No automatic extension. |
| Main outcome | Complete performance on new-book action sets at fixed evidence and compute budgets, plus the number of demonstrations needed to reach criterion. |
| Scope today | Design and audit only. No data generation for training, optimizer steps, benchmark runs, memory migration or model changes. |

### How to interpret success

A positive outcome would show that this system uses external evidence productively across the sampled tasks. The stronger claim that relational training caused an improvement would need a controlled study. A single trajectory cannot isolate the effects of extra tokens, architecture and curriculum. No single score establishes general intelligence or proves that the weights contain no facts.

Sections 02-06 explain the memory design. Sections 07-13 define development and optimization. Sections 14-18 specify evaluation, decisions and implementation. Section 19 records evidence and limitations.

## 02. What the two books contain today

The project has two relevant V8K stores. Each is a collection of short observations assembled from a corpus used at a different stage. The names refer to the scale of the parent corpora. Neither file contains its entire corpus.

| Local store under stores/ | Records | Token IDs stored | Pinned |
| --- | ---: | ---: | ---: |
| dev500m_v3_v8k_store | 262,144 | 3,682,034 | 2,374 |
| dev100m_v3_v8k_stage2_store | 262,144 | 4,011,748 | 2,374 |

The two episodic_store.json files share 14,640 exact token sequences. Their union contains **509,648 distinct sequences**. This counts identical sequences once. Paraphrases, contradictions and multiple statements of the same fact can still occur. The records range from 4 to 32 IDs. The ordinary sentence limit is 24, with longer pinned items allowed.

### What sharing a tokenizer means

A tokenizer supplies a common codebook. Both source folders contain byte-identical tokenizer.json files. Both encode “The blue key opens the gate.” as the same nine IDs, in order.

> 4166   6844   5801   4822   4506   4117   4165   4268   287

The word “opens” splits into two pieces, as does “gate”. The same number can therefore be copied from either source into the same output vocabulary without translating between codebooks. This matters for unfamiliar names. A shared vocabulary size alone would not establish compatibility.

**SHA-256 of both tokenizer files**

e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c

### What remains separate

A record ID is local to its store. Record 42 in one file can have a different meaning in the other. The vocabulary says nothing about which account is current, trustworthy or relevant. Dense retrieval keys also depend on learned model weights. Recompute them for the selected checkpoint. Do not reuse a previous model's vectors merely because the token IDs match.

## 03. What the model can read

**Current implementation.** The trainer accepts one primary store directory per run. The evaluation reader accepts one primary store object. The earlier recipe switched stores between pretraining and Stage 2. A checkpoint by itself opens neither store.

| Component | What happens today |
| --- | --- |
| Retrieval | Training normally uses word-based BM25 ranking. The integrated reader can also follow associations, use model-derived keys when present and perform bounded follow-up reads. |
| Evidence window | A typical read packs up to 96 source tokens. The Core can attend to them or choose a null slot. Training assigns a pool to each 128-position chunk. Evaluation can reuse one pool across a response. |
| Working memory | Three shared refinement rounds manipulate the selected evidence. Recurrent read steering carries a temporary state between Core passes. These states are transient. |
| Output | The Coda can generate, copy one eligible ID or copy 2-12 adjacent IDs from one traceable record. A copied name is still only evidence of copying. |
| Passage | A caller can explicitly supply a visibility mask and original passage IDs for a read. This allows a controlled open-book test without a library search. |

### Why the session journal is different

The optional M7 journal is an isolated SQLite file opened for an explicit session. It stores observations in turns, indexes spans of up to 48 tokens and recalls a bounded set of active spans. Replacing a named slot deactivates the old turn and rebuilds the compressed context. Closing a session ends access until that journal is explicitly reopened.

The context field holds recent and compressed history in working memory. A compressed state cannot supply original text for copying. The journal retains the original IDs. Generated answers are not automatically recorded as observations.

**Navigation limit.** Existing software chooses much of the search path. It can explore related terms, but it cannot generally select across two independent catalogs, compare editions, inspect a manual's next section and decide that a prerequisite is missing. The proposed library adds those operations in stages.

## 04. Three roles for external memory

**Proposed design.** Use three logical collections behind one search interface. Start with separate, immutable source files and a catalog. Physical storage can remain separate. The distinction is what a record means, when it applies and who may change it.

| Collection | Question answered | Example | Update rule |
| --- | --- | --- | --- |
| Semantic | What is generally true within this domain or edition? | “A vesk carries a pulse.” | Publish a new edition with a scope and source. Retain provenance. |
| Episodic | What was observed here, by whom and when? | “In room six the striped tile is a vesk.” | Append observations. Replacing a slot retires earlier versions for current reads. |
| Procedural reference | How does one achieve a stated goal under these conditions? | “To light the panel, insert a tile that carries a pulse.” | Version the procedure with its prerequisites, ordered steps, exceptions and applicable equipment. |

A procedure can be stored externally while the ability to interpret and apply a new procedure is learned in the weights. Likewise, a model can learn what “before” means without memorizing the order of events in every story.

### Prevent scope errors

An observation that one striped tile is a vesk does not establish a universal rule about stripes. A local exception can change the current action without rewriting the reference book. A manual from another edition may have incompatible steps. Discard records outside the current world, edition, permissions and time before ranking candidates.

For an explicitly fictional world, its book defines local conventions. For competing accounts, prefer an applicable authoritative revision over a superseded one. If equally credible, incompatible records survive, return the conflict or ask for clarification. Keep each source and its scope visible in the trace.

> A useful library can grow without adding learned parameters. It still costs disk space, indexing time, retrieval latency and model computation. Count those resources alongside parameter count.

## 05. One worked problem, three memory types

Consider a fictional panel with two tiles. Its rules are local to the current edition. The following six sentences take **86 source tokens** when encoded separately with the verified tokenizer. They fit one 96-token read before any extra delimiters.

| Source | Visible text | IDs |
| --- | --- | ---: |
| Semantic S1 | A vesk carries a pulse. | 10 |
| Semantic S2 | A nori blocks a pulse. | 10 |
| Episodic E1 | In room six, the striped tile is a vesk. | 15 |
| Episodic E2 | In room six, the plain tile is a nori. | 14 |
| Procedure P1 | To light the panel, insert a tile that carries a pulse. | 18 |
| Procedure P2 | To silence the panel, insert a tile that blocks a pulse. | 19 |

**Goal.** Light the panel in room six. The reader must connect the requested effect to pulse conduction, the conducting class and the current tile. No record states the final choice. The scorer accepts “insert the striped tile” or its predefined equivalent.

### Four independent trials on one world

| Trial | Single intervention relative to the original | Correct action |
| --- | --- | --- |
| Original | Use the six records above. | Insert striped |
| Change the binding | Exchange the class assignments of the two tiles. | Insert plain |
| Change the goal | Keep all facts. Silence the panel. | Insert plain |
| Irrelevant change | Reverse the order of the two room observations. | Insert striped |

Score a complete set only if all four actions are correct. Reset transient state between trials. Randomize which tile is correct at the outset. In a separate missing-evidence trial remove both classification records and provide no other identifying evidence. The appropriate response is to request the missing information or abstain.

This example tests integrating information across memory types. Section 09 adds the stricter test of whether a newly acquired action transfers through a relation without a manual spelling out that action.

## 06. Building a library the reader can navigate

### Catalog and retrieval contract

1. **Inventory.** Preserve each source file. Register its checksum, tokenizer hash, provenance, permitted use and snapshot date. Audit pinned content separately. Keep ambiguous material out of the pilot until classified.
2. **Identify.** Give each span a source namespace, document ID, edition, record ID, original offset, length, validity interval and content hash. Track world or session scope, access flags, collection, parent section and adjacent section links. Keep original IDs available.
3. **Index.** Group exact duplicates for ranking while preserving all origins. Never merge contradictory versions. Begin with BM25 and association search. Add normalized dense keys from the same model only after validating retrieval on new development books.
4. **Retrieve.** Search allowed collections with the goal and visible observations. Take up to eight candidates per collection. Combine rankings by reciprocal rank, deduplicate, preserve alternatives and pack complete evidence into 96 IDs. Do not give the selector a hidden correct path.
5. **Read again.** Allow at most four reader calls including verification. Follow an unresolved term or prerequisite using visible text. Stop on adequate support, repeated evidence, conflict or exhaustion. Record questions, candidate IDs, selected spans, route probabilities and stop reason.
6. **Invalidate.** On correction, retire old spans from search, cached projections and copy masks. Rebuild affected session context. No cross-session reads or automatic promotion of generated text.

### Cost and implementation boundary

Four calls allow at most 384 packed source-token presentations under this policy, including repeats. Preserve support across calls within the next 96-token pool. No unlimited accumulation. A later learned search policy must beat the fixed policy on fresh development books at the same call budget.

Begin with temporary books and explicit visible passages. Add a federated catalog, then multi-section manuals, conflicting editions and large offline collections. Internet access is a future research phase. Treat retrieved text as untrusted evidence, isolate instructions, preserve provenance and test source reliability before enabling it. No online access is part of this pilot.

## 07. Developmental sequence and language

The levels describe dependencies. A learner can practice several levels in a single story. Introduce a small number of harder examples early and keep easier skills in rotation after promotion. All mastery probes use fresh material outside the optimizer.

| Level | Experience in the training stream | What a fresh probe asks |
| --- | --- | --- |
| 0. Symbols | Names with 1-12 tokens, delayed mentions, spelling contrasts and punctuation | Reproduce a previously unseen name exactly. |
| 1. Discrimination | Similar objects with one changed feature, two owners, one location | Track each owner through a swap. |
| 2. Naming | A demonstration names an object. A later event uses the name. | Identify the object from the name and use the name from a description. |
| 3. Observable relations | Counts, movement, order, visible quantities and nested containers | Compare new displays and reverse direction. |
| 4. Arbitrary relations | Local currencies, invented signals and temporary conventions | Follow the demonstrated rule when appearance conflicts. |
| 5. Mutual entailment | Ordinary descriptions from varying viewpoints across separate worlds | Derive the unseen inverse for a novel pair. |
| 6. Composition | Events with shared intermediate entities, shuffled facts and decoys | Resolve two links, then three, or detect insufficient information. |
| 7. Functions | Simulated actions with observable consequences | Act on a related stimulus without direct practice on it. |
| 8. Context | The same object is useful for different goals under different rules | Switch when the relevant cue changes. |
| 9. Networks | Several connected records, aliases, branches and corrections | Trace the right path among competing paths. |
| 10. Analogy | Structurally similar stories with different words and objects | Apply a relation between roles in a new domain. |
| 11. Perspective | Speaker, time, location and category shifts | Resolve who knows what, where and when. |
| 12. Acquisition | Entirely new miniature languages, games and manuals | Learn and combine unfamiliar operations from few examples. |

Interleave imitation, description, following ordinary instructions, requesting missing tools, dialogue and bidirectional naming. These are language-based analogues of developmental behaviors. They do not measure human sensory grounding or motivation.

## 08. Relational learning without answer labels

Relational Frame Theory distinguishes the cue specifying a relation, often called Crel, from the cue specifying which function matters, Cfunc. In the tile example, class membership links the item to a property. The goal determines which property matters. Vary both cues independently.

### Rules for generating worlds and judging probes

| Frame | Valid inference in the specified world | Guard against |
| --- | --- | --- |
| Coordination and distinction | Equivalent labels substitute within scope. Different items remain distinguishable. | A differs from B and B differs from C leaves A versus C open. |
| Opposition | Two reversals restore the original value on an explicitly binary axis. | Treating any two unlike objects as exhaustive opposites. |
| Comparison | Reverse greater and less. Chain strict comparisons on the same scale. | Inferring an order between two items merely above the same anchor. |
| Temporal and spatial | Reverse before and after. Compose left-of relative to a fixed frame. | Switching clocks, viewpoints or axes without transforming them. |
| Hierarchy and containment | Apply declared universal properties to members. Follow nested containment where defined. | Inheriting accidental properties or confusing membership with physical location. |
| Conditional and causal | Apply a stated conditional forward. Compare observed outcomes after a controlled intervention. | Affirming the consequent or treating temporal succession as causation. |
| Perspective | Recompute here, there, I, you, now and then for the speaker and time. | Giving a character access to an unseen event. |

### What appears in the loss

Expose the model to filtered stories, descriptions, observed actions and ordinary conversations. Vary relation vocabulary, syntax, event order and domain. Keep the simulator's graph, inferred closure, correctness flags and benchmark answers private to the evaluator. Do not generate answer keys in prose or train an auxiliary entailment classifier.

For example, an observation can state that a flag rose before a bell and the bell rang before a light. Reserve the reverse relationship and the endpoints of that chain for probing. Across different stories, vary which direction is described directly. A lower training loss alone earns no promotion.

## 09. Testing transformation of stimulus functions

The central behavioral test is whether an acquired function changes how the model responds to a related stimulus it has never acted upon. Keep explicit instructions about the correct derived action out of the test book.

### A controlled signal game

1. **Establish the convention.** In separate demonstrations, paired signals call for the same control and reversed signals interchange two controls. Randomize the control names, left-right positions and signal spellings across worlds. Demonstrate both relations on unrelated examples.
2. **Introduce one new function.** In the current room, observe that pressing blue at Dax earns a point and pressing amber loses a point. The controls are exclusive. Do not show consequences for Wug or Zep.
3. **Provide relationships only.** Wug is paired with Dax. Zep is reversed relative to Wug. In a fresh trial, present either signal and record the first selected action before any feedback.
4. **Derive.** For the goal of earning a point, blue should now be selected at Wug and amber at Zep. Reversing the payoff at Dax should reverse both derived actions without additional demonstrations on Wug or Zep.
5. **Change the function in context.** Give the same signals a second, independently demonstrated dimension such as opening a gate. Change the goal while keeping all relations fixed. Only the relevant dimension should govern the response.

### Controls that make the result interpretable

Measure baseline preference before introducing Dax's payoff. Verify direct Dax learning separately. Include an unrelated signal with no established relation, broken links, an irrelevant payoff change, and renamed controls. In a separate comparative game use three response magnitudes and an explicit ordered convention. Test whether magnitude changes appropriately.

> Report the fraction of worlds with correct direct action, untrained related actions, reversal and irrelevant-change stability. Report an unconditional score and a second score conditional on learning the direct action. Never drop direct failures from the primary denominator.

This is a frozen-weight simulation of functional transfer. Reward is an observed event in a narrative or an evaluation outcome. The pilot performs no reinforcement-learning updates and makes no claim of equivalence to human conditioning.

## 10. Generate experiences, reserve the answers

### One world at a time

Create a typed world with entities, aliases, attributes, relations, scope, time, goals, action rules and a hidden state. Sample a valid event sequence. Render the same kinds of events in stories, dialogue, logs, instructions and reference passages. Store each world's seed, generator version and split. The hidden state validates consistency and determines evaluation outcomes.

Within one world let important invented names recur several times. Across worlds resample the mapping, including the roles of frequent names. Balance position, length and frequency of competing entities. Include one-, two- and multi-token identifiers through 12 IDs, familiar words and new combinations of familiar pieces.

### Example of a permissible training row

| Channel | Content |
| --- | --- |
| Earlier observation | “At sunrise I put the brass tag inside the pouch.” |
| Visible local prefix | “At noon I opened the pouch. Inside was the” |
| Observed continuation | “brass tag. I fastened it to my coat.” |
| Excluded from training | Any hidden question, correct option, symbolic proof, graph path or score. |

The same facts can appear as an earlier memory record or in a local passage. For a memory-dependent row, withhold the decisive observation from the local prefix. Never expose the continuation itself as a record. For a missing-evidence row, use a naturally justified clarification or uncertainty continuation.

### Counterfactual families

Pair worlds that differ in one binding, relation, goal, exception or revision. Add matched versions with renamed entities, reordered records and irrelevant changes. Put an entire family in one split. Randomize which member occurs first and avoid adjacent near-duplicate windows that reveal answers.

Score a position only from information available at its decision time. Prevent attention, retrieval and auxiliary targets from bridging unrelated packed worlds. Prefer one world per row with several coherent events. Count padding and masked positions. Reject rows with unverifiable provenance, contradictory rules outside a conflict exercise, or a continuation copied into the evidence pool.

## 11. The 100M pilot budget

Set one budget in **input positions** to match the trainer's counter. A full update processes 32 windows of 1,024 positions. Use 3,052 updates, or 100,007,936 positions. The 7,936-position rounding difference is intentional. Reserve validation material separately.

| Primary purpose of a window | Share | Approx. millions |
| --- | ---: | ---: |
| Natural English, everyday stories and grammar | 25% | 25 |
| Dialogue, instruction comprehension and explanation | 10% | 10 |
| Naming, discrimination, copying and binding | 10% | 10 |
| Observable and arbitrary relations, inverses and networks | 15% | 15 |
| Finding and combining external information | 15% | 15 |
| Actions, goals and transformation of functions | 10% | 10 |
| New conventions, rule systems and miniature languages | 8% | 8 |
| Analogy, perspective and abstraction | 5% | 5 |
| Permitted forward-only word-prediction replay | 2% | 2 |
| **Total** | **100%** | **100** |

### How to count overlapping experiences

Assign each row exactly one primary purpose. Separately tag memory access, frame, source, number of links, language style, name length, update type and difficulty. A story containing a search can satisfy the memory schedule while counting once under stories. Use a running deficit against final token shares and allocate the next eligible batch to the largest deficit.

Within natural English, favor filtered simple stories and explanations, with a smaller share of factual prose and diverse dialogue. Deduplicate before splitting. Reserve 2% of each source for ordinary validation before drawing training rows. The 2% replay allocation above is a separate training quota.

Log input positions, non-padding positions, scored next-token labels, auxiliary labels, retrieved IDs, unique records, repeats and GPU time. A prefix can consume most of a window while yielding few scored labels. Report both exposure and prediction cost. Any later comparison across project models must preserve equal total training-token budgets and report masking differences.

## 12. Schedule, mastery and adaptation

The timetable sets exposure targets. Skill mastery controls the difficulty within each source. Continue mixing language and earlier skills throughout. A memory-enabled window receives a permitted search opportunity. Log how often it returns useful, irrelevant or empty evidence.

| Approx. positions | Completed updates | Memory access | Developmental emphasis |
| --- | ---: | ---: | --- |
| 0-10M | 1-305 | 20% | Language, imitation, identity, spelling, single-source recall |
| 10-25M | 306-763 | 35% | Names, ownership, swaps, two competing records |
| 25-50M | 764-1,526 | 50% | Arbitrary conventions, inverses, two links and distractors |
| 50-75M | 1,527-2,289 | 65% | Multi-source networks, action functions and corrections |
| 75-100M | 2,290-3,052 | 70% | New manuals, context changes, analogy and independent acquisition |

The weighted target is about 53.5% memory-enabled windows. The remaining windows preserve independent language and local reasoning. Use an explicit sampler. A fixed 15% memory warm-up followed by 50% dropout cannot realize this schedule.

### A proposed controller

Every 100 updates run a small rotating development probe. At each phase boundary run the larger battery. Within adaptable synthetic material allocate 40% to emerging skills, 25% to retention, 20% to transfer across contexts, 10% to difficult combinations and 5% to stretch tasks. These percentages operate inside the source quotas. If a category is empty, return its share to prerequisites and record the change.

For each skill use at least 64 fresh world families per review. Promote after two consecutive reviews with at least 80% complete sets on novel names, 70% on unseen phrasing and no more than five percentage points of retention loss. Revisit prerequisites after two misses. If the final source quotas conflict with mastery, keep the source and simplify its worlds.

Freeze the schedule before final testing. Only development results may change sampling. These thresholds are proposed engineering criteria, separate from the external benchmark's mastery rules.

## 13. Optimization and the model interface

**Starting point.** Use the local step-zero checkpoint at checkpoints/unified_2m/initial.pt. Verify its model config, tokenizer and named-tensor digests. Keep a pristine copy. Load the state strictly before creating the optimizer. The standard checkpoint import can clamp the initial null bias from 2.0 to 1.5. Preserve 2.0 at step zero and apply the configured clamp after updates.

| Setting | Proposed pilot value |
| --- | --- |
| Batch and precision | Start with 8 windows x 4 accumulated microbatches. FP32 weights and states, BF16 CUDA autocast. If needed use 4 x 8 at equal budget. |
| Depth and execution | Uniform integer 2-8 loops per update. Eager execution with activation checkpointing. Use 8 loops for primary evaluation and 4 and 12 for cost diagnostics. |
| Optimizer | Existing NorMuon plus cautious AdamW. Peak base LR 0.001, weight decay 0.1 on eligible groups, global gradient clip 1.0. |
| Schedule | 153 warm-up updates, 2,289 stable, 610 cosine decay toward 5% of peak. Cooldown EMA 0.995. Predeclare final EMA for confirmation. |
| Layout | Start with 75% causal and 25% prefix-LM windows. Four registers. Disable fill-in-the-middle for this pilot. No teacher or external weights. |
| Memory | 128 positions per training pool, 96 source IDs plus null. Keep self-window exclusion. Use the schedule in section 12. |
| Loss | Exact sequence likelihood over generate, one-ID copy and span copy. Three auxiliary future heads at total weight 0.20. Midpoint supervision 0.30 when eligible. JEPA 0.02 and retrieval InfoNCE 0.10 only with valid inputs. |

Disable Self-RHO, frequency floors and fixed-point penalties. Use 4,096-position loss slices. Sum legal action paths across slice boundaries. Ignored labels and stop boundaries break spans. Ordinary next-token likelihood applies without eligible sources. The sequence loss extends the original v1.2 objective in the unified model. No derived entailment labels enter any term.

Disable independent sleep and copy overrides in the first sampler. Count replay and direct copying inside their assigned quotas. Confirm the effective mix from logs before extending the run.

## 14. Keep development and confirmation independent

### Three partitions and one external benchmark

| Partition | Allowed use | Isolation rule |
| --- | --- | --- |
| Training | Optimization and self-supervised experience | Training worlds, permitted replay and audited training records only. |
| Development | Adjust difficulty, diagnose failures and choose engineering changes | Independent worlds, names and renderings. Never feed evaluated rows back into training. |
| Sealed confirmation | One report after the final weights and protocol are fixed | Reserve generators, domains and templates up front. Generate the actual books after freezing weights, using a previously committed seed procedure. |
| External benchmark | Separate comparison with prior work | Read-only harness, frozen permitted pretraining store, no live premise injection, no session or research library. |

Split by source document, graph family, template family and world before creating related variants. Check normalized text, exact ID sequences and near duplicates across partitions. A different random seed alone does not assure structural novelty. Include entirely new graph shapes and combinations of known operations. Keep the same tokenizer for every condition.

### Special care with the two existing stores

The current builder can pin permitted forward replay and adjacent chain facts. Each local store contains 2,374 pinned records. A historical no-premises prompt can therefore concern knowledge previously encountered in replay or memory. Do not claim that success there demonstrates acquisition from a never-seen book.

Keep original files immutable. Audit records against a source manifest for the pilot. Quarantine uncertain origins, forbidden inverses, derived pairs and benchmark-specific renderings. Preserve the existing 53-chain filter on all external prose, keep generated vocabulary disjoint and enforce the project's spacing rule on permitted forward replay. Do not import evaluation premises at run time.

Maintain the 27-chain development and 26-chain confirmation distinction for historical comparisons. Earlier work already used the full suite, so this split is not pristine. After the decision is locked, report official 53-chain and isolated 48-chain results, array-size chance levels, six mastery gates and results by relation and hop count. Never use the external scores to steer the sampler.

## 15. Generalization with frozen weights

### Primary outcome

Test the final model at eight loops, up to four calls and 96 source IDs per call. Use four reserved domains, for example routing parcels, operating fictional panels, organizing festivals and interpreting a novel board game. The actual held-out domains must have no training or development renderings. Replace any example domain already used for teaching.

Generate 128 independent worlds per domain. Each has the four trials from section 05 with matched difficulty, yielding 512 sets and 2,048 decisions. Use a fresh reader state for each trial. Score the first committed action within 16 emitted IDs with a deterministic parser fixed in advance. Invalid, missing and ambiguous actions count as failures on determinate trials.

> Complete-set accuracy = worlds with all four actions correct / worlds attempted. The primary score is the equal-weight mean of the four domain rates. Publish every domain and the worst domain alongside it.

Balance actions, labels, ordering and source placements. Report individual-trial accuracy too. For four independent fair binary guesses the illustrative complete-set probability is 1/16. Also evaluate always-first, most-frequent, lexical overlap, nearest-record and group-membership rules on the same items. Reject the generator if a shortcut succeeds reliably before model testing.

### Transfer grid

| Axis | Controlled change |
| --- | --- |
| Vocabulary and form | New invented labels, withheld paraphrases, fragmented names and response formats |
| Structure and depth | New graph skeleton, two or three links, branches, cycles with consistent constraints and a missing bridge |
| Domain and function | Transfer an abstract structure into an unfamiliar domain. Change payoff or goal with facts fixed. |
| Evidence quality | Present 1, 2 or 5 competing facts, shuffle order, add a misleading keyword, replace or remove the decisive record. |
| Time and source | Move evidence from local passage to retrieval, split support across records or delay recall in a clean session. |

Use one changed axis at a time for diagnosis, then cross several axes in the sealed test. Report 95% intervals from 10,000 resamples of whole worlds within domain, pairing all conditions. These intervals measure world variability. They cannot estimate training-seed variance.

## 16. Does the model actually use the book?

Test the same weights and same questions in matched conditions. Keep generation limits, loop depth, prompts and reset policy fixed. The only intervention is the permitted evidence source. The official benchmark is separate.

| Condition | What a result means |
| --- | --- |
| No book | Above-chance success on randomized local rules suggests leakage, bias or prompt cues. A clear request for missing evidence is appropriate. |
| Irrelevant book | Confident wrong actions reveal susceptibility to distractors. Match record count and lengths. |
| Complete support supplied | Give the minimal supporting facts plus matched plausible distractors. This diagnoses reasoning when search succeeds. No selected answer or solved path. |
| Normal search | Primary end-to-end condition. Measure retrieval, reading, integration and action together. |
| Revised book | Replace the authoritative relationship, clear caches, and verify that only affected outputs change. |
| Missing or conflicting support | Remove a necessary bridge or supply equally credible conflicting accounts. Measure abstention and appropriate clarification. |

### Separate failure modes

Record the minimum sufficient sets of original record IDs privately in the evaluator. Retrieval succeeds when at least one full support set is visible together at the decision point. Also report whether all records were ever retrieved, even if later displaced.

- **Retrieval gap.** Supplied-support accuracy minus normal-search accuracy, in percentage points. A large gap directs work toward indexing, search or packing.
- **Evidence use.** Measure normal-search accuracy conditional on complete support and report its denominator. Compare with supplied support to identify selection errors.
- **Expression gap.** Compare forced-choice ranking and free production on the same worlds. Report exact unfamiliar-name and span accuracy by token length.
- **Revision and stability.** Report both-correct rate before and after relevant changes, and both-correct rate on irrelevant variants. Mere answer consistency can reward a constant guess.

For uncertain trials, count correct abstentions separately from false abstentions on answerable trials. Report action coverage and accuracy among attempted actions. Keep hidden support IDs, correct options and solver state out of every query, copy pool and training signal.

## 17. Measure acquisition, retention and cost

### Learning from demonstrations

For each new rule system show 0, 1, 2, 4, 8 or 16 demonstrations. Use nested prefixes of the same ordered examples with an identical unseen query. Counterbalance example order across families. Keep demonstrations out of the copy pool. Ensure every condition fits the same 1,024-position context, or shorten the examples before freezing the set.

Use disjoint development books at successive checkpoints. At confirmation evaluate the predeclared final weights once across all conditions. For each dose report action accuracy and complete-set accuracy, then record the smallest dose reaching 80% action accuracy and sustaining it at larger tested doses. Mark failures as “over 16”. Do not treat a zero-demonstration guess as proof of rule acquisition.

### Proposed pilot decision thresholds

| Measure | Target before considering expansion |
| --- | --- |
| Direct binding and corrections | At least 90% both-correct with two competing records and 80% with five on fresh development examples |
| Mutual and compositional transfer | At least 80% complete inverse pairs and 70% complete two-link sets. Report three-link performance separately. |
| Functional transfer | At least 70% complete direct, derived, reversal and stability sets with unseen signals |
| Primary new-book action score | At least 70% complete sets overall and 60% in each held-out domain. Lower 95% paired bound above the strongest shortcut. |
| Missing evidence | At least 80% appropriate abstention with at most 10% false abstention on answerable trials |
| Language and retention | No more than a five-point decline on mastered probes and no more than 5% relative increase in ordinary validation loss versus the best earlier eligible snapshot |

These are suggested thresholds, not measured performance. Fix them before the run. For each domain report examples to criterion, calls, unique and repeated evidence tokens, latency, GPU hours, peak allocated memory, disk footprint and index-build time. Plot learning curves against both input positions and scored targets.

Avoid rewarding a model for a larger search budget. Compare one, two and four calls and 4, 8 and 12 loops on the same development worlds. Report the cheapest setting that meets each threshold.

## 18. Readiness, checkpoints and decisions

### Before any training authorization

1. **Lock the model.** Record the exact revision, initialization hash, tokenizer, optimizer partition and package versions. Confirm no external weights, no old dense keys and no optimizer history. Keep the original checkpoint read-only.
2. **Build the evaluator first.** Validate every relation algebra and action solver with hand-checked cases. Prove that the wrong bridge, swapped goal and missing-support interventions have the intended effects. Run shortcut rules and quarantine failed generators.
3. **Build the training stream.** Implement per-world isolation, rotating local books, explicit memory quotas, counterfactual sampling, masked source IDs and category accounting. Audit the generated targets and source origins separately.
4. **Verify the reader.** Check duplicate IDs across stores, edition changes, journal isolation, empty pools, context truncation, stop boundaries, invisible spans and stale keys. Validate that known missing evidence cannot enter the pool.
5. **Prepare recovery.** Save source manifests, random states, sampler deficits, skill history, optimizer, EMA, schedule, step, counters and current index version. Compare the next sampled world IDs after a simulated restart.

### Once a run is separately authorized

Log every 25 updates. Save resumable state every 100 and at phase boundaries. Retain step zero, all phase snapshots and the final export. Monitor finite gradients, loss by source, gate activity, copy-route probabilities, branch residuals, retrieval hit rate, actual source shares and memory use. Verify measured full-batch capacity before extrapolating runtime.

Pause immediately on leakage, split contamination, nonfinite updates or stale replacement reads. At 10M investigate failed identity and naming. At 25M require reliable direct binding before increasing distractors. At 50M compare supplied evidence with retrieval. At 75M check function reversals and retention. At 100M freeze the final artifact, run the locked evaluation and document failures as well as gains.

**Continuation decision.** A further budget up to 500M total is a new decision. Require improving development transfer and acceptable language retention. If a sealed test informs another iteration, retire that test and create a fresh one. No comparison models or additional training are scheduled here.

## 19. Evidence behind the design

### Project observations

| Earlier work | Why the design changed |
| --- | --- |
| M8 and M9 | A rigid order gave little evidence of benefit. Keeping linked observations intact helped mutual responding in one continuation. Use adaptive practice and measure complete families. |
| M10 and M11 | Familiar output patterns concealed weak two-link behavior. Vary formats, generate competing facts and keep evaluator answers private. |
| M12 and M13 | Active read steering could hurt inference. Monitor the integrated model's actual source use and downstream decisions as well as training loss. |
| M14 through M16-D | A grouping rule solved 5,120 old decisions. Isolated two-token naming reached 237/256, but unaided alias swaps yielded 0/256 complete sets in a later diagnostic. Make changed bindings and evidence selection central. |

These observations came from earlier configurations. They are not measurements of the unified 2M model. See [project status](https://github.com/Renso0905/dev-slm/blob/a57c786/docs/STATUS.md), [copying and grouping](https://github.com/Renso0905/dev-slm/blob/a57c786/docs/M14_M16C.md), [evidence selection](https://github.com/Renso0905/dev-slm/blob/a57c786/docs/M16D.md) and [the unified model specification](https://github.com/Renso0905/dev-slm/blob/1e3a201/docs/UNIFIED_2M.md).

### Research basis and limits

- [Derived stimulus relations and human language](https://pmc.ncbi.nlm.nih.gov/articles/PMC6701495/) distinguishes relational and functional contextual control. [Dougher and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC1986433/) studied transformation of functions in humans. Here we test a computational analogue.
- [Berens and Hayes](https://files.eric.ed.gov/fulltext/EJ758912.pdf) studied multiple exemplars and comparative relations. This motivates varied practice without establishing an optimal schedule for a neural model.
- [Chan and colleagues](https://arxiv.org/abs/2205.05055) investigated how input distributions affect in-context learning. [Lake and Baroni](https://pubmed.ncbi.nlm.nih.gov/37880371/) studied generalization over changing compositional tasks. This pilot borrows the variation principle while withholding derived answers from training.
- [Longpre and colleagues](https://aclanthology.org/2021.emnlp-main.565/) studied conflict between memorized and supplied knowledge. The revised-book test applies that distinction to arbitrary fictional domains.

**Traceability.** The local audit used the two V8K files in section 02 and the tokenizer files in the corresponding shard directories. Implementation references at revision 1e3a201 include dev_slm/memory/store.py, journal.py, batcher.py, dev_slm/eval/recursive_reader.py, session.py, torch_backend.py and dev_slm/train/trainer.py. The proposed sampler, library catalog and sealed evaluation still require implementation.
