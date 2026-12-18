# Unified 2M research roadmap

**Planning baseline · 17 December 2026** · One model, initialized from scratch. No training is authorized by this document.

> As the model develops, does it need fewer experiences to learn a new capability and use it successfully in an unfamiliar situation?

Imagine giving the model a manual for a machine it has never seen. It reads a rule, sees which part is installed and chooses a control. Replace the part and the answer should change. Reorder the same observations and the answer should stay the same. Remove the identifying observation and the model should ask for it. Each of these outcomes tells us something different about how it uses evidence.

## Where to begin

[Phase 5U owner review](PHASE5U.md) covers the new ten-source production path and the remaining release decisions. The model is frozen. Phase 6 remains on hold.

[Phase 5T readiness review](PHASE5T.md) records the earlier frozen rehearsal and its integration findings.

[Issue #42](https://github.com/Renso0905/dev-slm/issues/42) covers Phases 1–4, the adaptive curriculum controller, training integration, monitoring dashboard and readiness audit. That work has its own implementation and review. Take its audit as input here. Record unresolved blockers and the revision reviewed. A passing audit never launches a run.

The [original build handoff](history/DEV_SLM_2M_BUILD_HANDOFF.md) used Phase 5 for the next pilot decision. This roadmap separates content preparation in Phase 5 from the decision to train in Phase 6. The [earlier model blueprint](history/MODEL_BLUEPRINT.md) records the design history. Treat both snapshots as historical references. Their branch names, comparison experiments and commands do not set the current work order.

| Reference | What it defines |
| --- | --- |
| [Project requirements](REQUIREMENTS.md) and [architecture](ARCHITECTURE.md) | Scientific constraints and runtime boundaries |
| [Unified 2M specification](https://github.com/Renso0905/dev-slm/blob/1e3a201cc938d899f86bd2081566130c78489a9c/docs/UNIFIED_2M.md) | The single combined architecture |
| [Curriculum and training blueprint](https://github.com/Renso0905/dev-slm/blob/9ac8f5188b543e416e7400e79c3256996f18989b/docs/UNIFIED_2M_CURRICULUM.md) | Source quotas, interventions and proposed criteria |
| [Development systems](https://github.com/Renso0905/dev-slm/blob/aff78b4173feba1dae7b1c582c1ee460b793eb31/docs/DEVELOPMENT_SYSTEMS.md) | External library, procedural worlds and frozen evaluation |

The handoff reports a generator audit across 512 development worlds. Required evidence was retrievable for all 2,048 decisions and five tested shortcuts each solved zero complete sets. A separate 324-trial pipeline check with the untrained model solved zero of four primary sets. Both checks precede training. Neither estimates trained performance.

## Phase 5 · Prepare the curriculum and the books

The [5Q review candidate](PHASE5Q.md) keeps the original budget below and divides the proposed 2% replay allocation into 977 forward replay windows and 976 new workshop windows. All other source totals are unchanged. The architecture remains frozen and Phase 6 stays on hold.

**Deliverable** — a versioned content manifest, representative examples, a split audit and a locked evaluation plan. Keep corpora, stores, private answers and checkpoints local.

Teach natural language alongside increasingly varied experiences. Begin with descriptions, naming, requests, imitation and corrections. Vary objects, word order, speakers, goals, distractors and conventions independently. Include many examples where familiar wording leads to a different action. Keep some examples simple throughout so earlier skills remain measurable.

| Proposed share of input positions | Primary purpose |
| ---: | --- |
| 25% | Natural English, short stories and explanations |
| 10% | Dialogue and instruction comprehension |
| 10% | Naming, discrimination, copying and binding |
| 15% | Relations, inverses and networks |
| 15% | Finding and combining external information |
| 10% | Goals, actions and consequences |
| 8% | New rule systems and miniature languages |
| 5% | Analogy, perspective and abstraction |
| 2% | Permitted forward-only word-prediction replay |

Count each window once. Include review examples within the budget. Deduplicate and reserve 2% of each source for ordinary validation separately. Track unique records, repeats, padding, masked positions and scored targets.

### Design experiences around three relational skills

- **Mutual entailment.** Teach comparisons through descriptions and demonstrations. Test whether the model can reverse a novel relation correctly, such as deriving “shorter than” from “taller than.”
- **Combinatorial entailment.** Distribute two compatible links across records. Test a new endpoint relation, then remove one link or introduce an exception. Include relations that do not support chaining.
- **Transformation of stimulus functions.** Establish a convention for equivalent or opposite signals. Demonstrate a consequence for one signal. Test action on a related signal, reverse the original consequence and retest. An unrelated signal should remain unaffected.

Use ordinary next-token prediction on language and observed experiences. Keep derived test answers, solver traces and task-specific entailment labels out of training. Simulated consequences are observed events. Reward optimization would require a separate protocol.

### Keep facts replaceable

Inventory the two existing collections as episodic source material. Record source, tokenizer, scope, time and edition. Give the three memory roles distinct jobs even where they share storage.

| Memory | Example in a new machine task | Check |
| --- | --- | --- |
| Semantic | A striped tile belongs to class B | Swap the local classification |
| Episodic | A striped tile was installed today | Correct the observation and isolate sessions |
| Procedural reference | Class B requires the left control | Issue a revised manual and retire the old rule |

Keep the persistent session journal scoped to its owner and world. Rotate books and local facts. Test whether a changed edition overrides yesterday’s answer with weights frozen. This measures reliance on evidence. It cannot prove that no fact entered the weights.

**Exit decision** — audit provenance and near duplicates across natural text, generated families, templates and books. Hold back whole families and four confirmation domains. Record exclusions and unresolved overlap. Keep the external benchmark read-only. Lock the confirmation plan and its digest independently before training, without generating sealed worlds.

## Phase 6 · Run one pilot after explicit approval

[Phase 5S](PHASE5S.md) finalizes the public Benchmark V2 protocol. Its fixed retrieval policy and independent study design remain separate from curriculum feedback. No private cases have been assigned.

The [Phase 5R integration rehearsal](PHASE5R.md) verified held delivery and short deterministic recovery on disposable synthetic inputs. The launch path still requires a reviewed ten-source release, independent approval and separate owner authorization. Phase 6 remains on hold.

Review the Phase 4 audit and Phase 5 evidence together. Freeze the model revision, fresh initialization hash, tokenizer, optimizer settings, data manifest, thresholds and resume procedure. Use zero pretrained weights. Retain checkpoints along one trajectory. Defer architecture changes until the results identify a specific limitation.

The proposed budget is 3,052 updates × 32 windows × 1,024 positions = **100,007,936 input positions**. The memory percentage is the chance to request a read during that interval. Log useful, irrelevant and empty reads separately.

| Review near | Update | Memory opportunity | Decision question |
| ---: | ---: | ---: | --- |
| 1M | 31 | 20% | Are losses, gradients, resource use and accounting stable? |
| 10M | 305 | 20% | Can it follow simple language and preserve identity? |
| 25M | 763 | 35% | Can it bind new names, retrieve and accept corrections? |
| 50M | 1,526 | 50% | Can it reverse relations and combine two links? |
| 75M | 2,289 | 65% | Do changed consequences transfer to related signals? |
| 100M | 3,052 | 70% | Can it learn an unfamiliar convention from a short manual? |

Use fresh development probes throughout. For each skill, review at least 64 fresh world families per check. Promote after two consecutive checks with at least 80% complete sets on new names, 70% on unseen phrasing and at most five percentage points of retention loss. After two misses, revisit prerequisites within the same source budget. Pause for leakage, unstable optimization or broken accounting. Record the reason and preserve the last valid checkpoint.

## Phase 7 · Measure learning with frozen weights

**Primary question** — how many demonstrations does it take to act correctly in a new system? At each checkpoint, use matched development families with 0, 1, 2, 4, 8 or 16 demonstrations. Hold the unseen query fixed, use nested examples and reset reader state between conditions. Report the accuracy curve and first demonstration count meeting the predeclared criterion. Record “not reached” beyond 16. Compare checkpoints at equal search and context budgets.

Cover miniature languages, games, tools, mathematical conventions, relational systems and simulated environments. Reserve the sealed evaluation for the final eligible checkpoint. Use eight loops, up to four searches and a final pool of up to 96 source IDs. For each of four reserved domains, score 128 independent worlds. Require all four actions in a world to be correct across the original, changed binding, changed goal and irrelevant change. Parse the first committed action within 16 emitted IDs. Count invalid responses as failures on answerable trials.

| Proposed gate to lock before training | Target |
| --- | --- |
| Primary complete sets | Equal-domain mean ≥70%, worst domain ≥60%, lower paired 95% confidence bound on the advantage over the strongest shortcut above zero |
| Direct binding and correction | Both correct ≥90% with two records and ≥80% with five |
| Relational transfer | Complete inverse pairs ≥80%, two-link sets ≥70%. Report three-link sets separately |
| Functional transfer | Complete direct, derived, reversal and stability sets ≥70% |
| Missing evidence | Appropriate abstention ≥80%, false abstention ≤10% |
| Retention and language | Mastered skills lose ≤5 percentage points and ordinary validation loss rises ≤5% relative to the best eligible earlier checkpoint |

Report 512 complete sets and 2,048 primary decisions with per-domain scores. Resample whole worlds within domain 10,000 times, pairing interventions. Report search calls, evidence tokens, latency, GPU hours and peak memory. Intervals describe variation across worlds. One run cannot establish training-seed reliability or isolate the causal effect of the curriculum.

| Observed failure | Next investigation on development material |
| --- | --- |
| Supplied evidence works, ordinary search fails | Check whether every required record survives retrieval and packing together |
| Correct support is visible, derived answer fails | Separate binding, link composition and rule application |
| Ranking succeeds, free response fails | Inspect language generation, action formatting and parser failures |
| Answers persist after a relevant edit | Test stale records, copied answers and position shortcuts |
| More demonstrations help only familiar templates | Expand variation and audit leakage before claiming transfer |

Keep the sealed result intact. Any redesign needs fresh confirmation material.

## Phase 8 · Learn when to seek information

Use the fixed lexical search policy as the reference. On development tasks, measure when the model should answer, request a missing fact, search again, reconcile a correction or stop. Compare decisions on the same worlds at equal call and token limits. Advance when the model improves complete sets or reduces search cost at equivalent accuracy while preserving abstention and correction performance.

## Phase 9 · Test persistent interaction

Give the model a continuing simulated environment with goals, delayed consequences, changing rules and an external journal. Test whether it resumes a task after interruption, corrects an obsolete belief and keeps unrelated sessions isolated. Compare intact, missing and revised journal entries with weights frozen. Report task completion, repeated errors, recovery time and cross-session leakage. Resolve any isolation failure before expanding the environment.

## Phase 10 · Expand only where evidence warrants it

Review the failure table and the cost of each successful task. If support is missing, improve the library. If retrieval succeeds but reasoning stalls across unfamiliar domains, investigate capacity. Consider 5M and later 10M only after documenting the specific limitation and an equal-budget test. Keep the 2M result as the reference.

Evaluate larger libraries, online sources, multimodal input, persistent learning and longer planning as separate proposals. Each needs a measurable benefit, a resource limit and a fresh transfer test. The first decision after the pilot is which limitation to address.
