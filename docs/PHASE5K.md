# Phase 5K · Learning to reason with information beyond the weights

Issue 46 · **Phase 6 remains on hold** · Research design for one Unified 2M trajectory

**Can a small model understand an ordinary request, find information that became available after training, derive the answer, and communicate it accurately?** The companion developmental question asks whether it needs fewer demonstrations to use a new system as it gains experience.

[Capability map and contrasts](PHASE5K_MAP.md) · [Machine-readable design](../configs/phase5k.json) · [Coverage report](../reports/unified_2m_phase5k.json) · [5J evidence and review boundary](PHASE5J.md)

## What we want the model to become

A person should be able to ask a question in familiar language about something the model has never encountered. The model should recognize what the person wants, identify the missing facts, navigate an allowed source, combine the relevant information, check whether it suffices and respond in language the person can use. A correction should change only the conclusions that depend on it. When a missing fact belongs to the user, a good question may be the most useful answer.

The weights should carry durable skills such as language, reference, comparison, following instructions, reasoning about relations, selecting evidence and expressing uncertainty. A local book can supply changing facts, a scoped journal can supply events, and a manual can supply current procedures. Temporary working memory connects them for one request. The system should still understand language when the catalog is empty.

“Pure reasoning” is a direction for the design. Language training inevitably exposes the model to facts and conventions. We cannot establish that the weights contain no facts. We can establish that a particular random assignment was made **after** a checkpoint was fixed, that its conclusion was never provided, and that the model used that assignment correctly. This is the strongest practical test of the idea.

### One example of the standard

A person asks, “Which counter should I go to for my parcel?” The receipt gives the parcel code. A current ledger links that code to a depot. A separate notice assigns each depot a counter. No document states the final answer for this parcel.

| Intervention | What a useful learner does |
|---|---|
| Ask the question another way or reorder the notices | Gives the same correct counter |
| Change the ledger entry for that parcel | Follows the updated path to the newly correct counter |
| Change the notice for another depot | Preserves the original conclusion |
| Hide the receipt | Asks for the parcel code, then finishes when it is supplied |
| Give two equally current incompatible notices | Describes the conflict and withholds the counter |
| Ask why after the answer | Identifies the ledger entry and applicable notice, separating observations from inference |

This illustration is public. Exclude its family from future independent confirmation. Never use the final question and derived answer as a training pair.

## What must develop

The [map](PHASE5K_MAP.md) connects seven capabilities to all thirteen existing controller skills, their prerequisites, eligible sources, three difficulty levels and explicit failure modes. Language comprehension and clear answers cut across every skill. Keep natural English and dialogue present throughout. A lower next-token loss by itself cannot show that the learner followed a request.

Relational frame theory motivates three distinct behavioral tests. A successful response provides evidence of the tested behavior. It cannot establish that a particular internal cognitive mechanism produced it.

| Behavior | Evidence required | Critical negative control |
|---|---|---|
| Mutual entailment | Given one direction of a novel relation, derive the appropriate reciprocal in time, rank and space. | A direction change can require a different relation. Reject indiscriminate symmetry. |
| Combinatorial entailment | Join compatible relations through a shared intermediate. Derive the endpoint in both directions. | Remove a necessary link, give a common successor with no ordering between predecessors, or change the context that licenses composition. |
| Transformation of stimulus functions | Observe a consequence at one signal. Transfer it through a local equivalence or opposition rule to an unpracticed signal. Reverse the original consequence and retest. | Change the goal, preserve an unrelated consequence and include an unlinked stimulus. Direct success alone is insufficient. |

Vary names, wording, positions, speakers, relation types, graph structures and source domains. Hold one axis fixed while testing another. Then combine unfamiliar axes. Include novel words in familiar structures and familiar words in unfamiliar structures. Delay and revise an episode. A character who missed the update should still act on their own information. Incorrect attribution to another person or session is a scope failure.

## The decisive experiment for a future independent benchmark

**Proposed study.** The current [5i.1 battery](../dev_slm/eval/transfer_metrics.py) already tests several components. This section defines additional requirements for 5M. It creates no trials and changes no existing decision threshold.

1. **Fix the learner first.** Record the checkpoint, tokenizer, policy, indexer, decoder, parser, context and budgets. After the checkpoint is frozen, assign new facts, relationships and rule editions using an independently controlled random stream. Record chronology, access logs and digests. Use opaque identifiers and balanced answer frequencies. Keep whole template, graph and seed families disjoint from training and development.
2. **Use paired versions.** Construct two worlds with identical user requests and incompatible correct conclusions due solely to one intervention. Include both change-required and stability-required controls in the same family. Counterbalance position, prompt length, recency, answer length and availability of lexical matches. Verify that omitting the deciding input makes at least two answers compatible with the visible request.
3. **Separate understanding, search and inference.** First show sufficient local prose. Next supply an unmarked, shuffled set of records. Then allow ordinary search of the same information. Match the question, alternatives, distractors and compute wherever the intervention allows. Include direct lookup and a derived conclusion over distributed sources. Score primary free responses before any private ranking or request for justification.
4. **Test limits of knowledge.** Remove, contradict and restore support. Reset the reader, book, session and caches between variants. For clarification, keep only the authorized turns within that variant. Include a case with the needed fact solely in another private session. Audit reads as well as answers. A scope violation invalidates the affected run and needs investigation.
5. **Test communication.** Include references across sentences, indirect requests, negation, changed roles, different phrasings and goals. Have the learner commit a concise answer, then give the relevant observations and how they support the conclusion. Grade meaning, support and irrelevant claims separately. Use independently blinded adjudication for open responses, a fixed rubric, two raters and a recorded resolution of disagreements. Never require hidden reasoning traces.

### What counts as navigation

The current [trial](../dev_slm/eval/generalization.py) calls the [library](../dev_slm/memory/library.py) with the question before the model responds. The system can retrieve useful records, while the learner can attend to and combine them. **Autonomous navigation remains untested.**

For a future model-directed policy, the learner must choose whether to answer, seek a fact, follow a reference, ask for clarification or stop. Give it public source descriptions and returned text only. Keep the storage and access controls in software. Compare against the fixed library on identical worlds with equal budgets. Count unnecessary calls, useful follow-ups, missing bridges recovered, failed lookups, premature stops, budget exhaustion, irrelevant reads and total cost. Include a control with the next useful source moved. A fixed path must fail somewhere by construction. Compare success at the same cost and cost at the same success. A preselected source or a tool that computes the answer cannot demonstrate learned navigation.

The [15 conditions](PHASE5K_MAP.md#external-information-study-design) form a test design, with separate roles for controlled component tests and the eventual end-to-end study. On answerable navigation trials, record whether a complete supporting set was actually visible together, whether the answer was right and whether it cited valid evidence when asked. On withheld trials, a generic refusal receives no clarification credit. The learner must identify the missing premise and resolve the task after receiving it. Keep invalid responses in the denominator.

For each independent family report all-required success separately for language, ordinary search, supplied reasoning, revision, missing-information handling and communication. Also report joint success on the predeclared applicable variants. Count a change or invariance only when **both** answers are correct. Report every domain, the equal-domain mean, worst domain, counts, and uncertainty from resampling entire families within domain. Choose sample sizes, reliability criteria and cost tolerances on development material before locking a future independent evaluation. No new success threshold is inferred from 5J.

| Pattern | Interpretation to test next |
|---|---|
| A paraphrase fails with full local information | Check comprehension, roles and output format before changing retrieval. |
| Supplied records work, ordinary search fails | Check whether the necessary records reached the decision together and whether their order changed. |
| Direct lookup works but supported derivation fails | Isolate the first failed inversion, composition or contextual rule. |
| Ranking works but free response fails | Check expression, copying, format and parser errors. |
| Performance survives removal of newly randomized facts | Investigate leakage, answer bias or unintended cues. |
| The answer changes on irrelevant edits | Check sensitivity to order, recency and visible distractors. |
| Correct short answers accompany unsupported explanations | Report an evidence communication failure separately. |

## Measurements already available

The [controller](../dev_slm/train/development.py) and [current review](../dev_slm/eval/development_review.py) remain authoritative for the pilot. The earlier [roadmap](ROADMAP.md) describes the original four-action design. The current primary score adds eight supplied decisions. Never pool versions.

- **Mastery.** A fresh family must pass every required trial within each rendering. At least 64 fresh families, 80% on new names and 70% on altered wording are required on two consecutive eligible reviews. At 64 families the minimum counts are 52 and 45. Promotion also requires the prerequisites, a full new baseline when required, and no measured retention drop over five percentage points across mastered levels. Baselines use 1,024 families. Screen 64 and expand a flagged screen by 960 fresh families, retaining the first 64. Missing required evidence is provisional. Two misses bring prerequisite practice. Reaching the level cap does not certify level 2 mastery.
- **Transfer.** The current joint metric requires four ordinary-search decisions and eight supplied decisions per world. Keep the operational and supplied rates visible. Current criteria include an equal-domain mean of at least 70%, worst domain of at least 60%, and a strictly positive lower paired 95% confidence bound versus the strongest shortcut. Resample 10,000 times by whole world within domain. A full panel uses 128 worlds in each of four domains, 512 worlds and 6,144 decisions. The developmental milestone battery has only 16 worlds per domain. It is diagnostic.
- **Secondary checks.** Existing cutoffs include 90% and 80% binding on two and five records, 80% for each inverse frame, 70% for two links and 70% for functional sets. Report three links separately. Require 80% appropriate abstention and at most 10% false abstention. Keep ordinary validation loss relative to the best eligible checkpoint and the fixed population digest visible. The roadmap's 5% language tolerance is distinct from the five-point retention limit.
- **Resources.** The normal reader uses eight loops, up to four searches, 96 source IDs and 16 emitted IDs. The first-line parser accepts a narrow response vocabulary. General conversation, targeted clarification, source selection and explanations need separate instruments. Do not silently relax that parser.

### Does experience make the learner faster at learning?

The [read-only analyzer](../tools/learning5k.py) uses the five scheduled development batteries at updates 305, 763, 1,526, 2,289 and 3,052. Report every milestone. Compare the first and last as specified in advance. Use fresh development families per checkpoint and nested demonstrations within a family. Keep the test input fixed across example counts. Do not treat different checkpoints as paired observations of the same worlds.

For each domain, report both action accuracy and the share of families correct in both operation orders at 0, 1, 2, 4, 8 and 16 examples. The present task states the operation types. It tests acquiring local parameters and combining operations. It cannot establish discovery of arbitrary new operations.

1. Preserve the existing smallest positive dose sustaining 80% action accuracy at every larger dose. Keep 0 and 1 as controls. One example leaves the other operation unspecified.
2. Separately report the first **identifiable** sustained dose starting at 2. If none succeeds, record null, meaning beyond 16. For example, passing at 2, missing at 4 and passing at 8 and 16 gives 8. Never turn a censored result into a numerical dose.
3. Report the change in the equal-domain mean of both-order family success over 2, 4, 8 and 16 examples. Also show the full curves, domain-specific thresholds, joint twelve-decision change and resource cost. The controller separately tests both orders at 8, 4 and 2 examples as difficulty increases.

Consistently earlier sustained success alongside better both-order transfer supports the developmental prediction on these tasks. A flat or declining curve, deterioration on changed rules, or gains confined to familiar wording weaken it. Mixed evidence stays mixed. Report ceiling effects, missed criteria and uncertainty. A single run cannot separate the effects of architecture, more tokens and curriculum. A better dose curve cannot establish learned navigation.

## What the coverage audit found

The [audit](../tools/phase5k.py) bound this design to the 5J pilot configuration and package. It verified the hashes of the prior teaching and control summaries and all seven synthetic feedback scenarios. It reconciled 39 skill-level cells, 2,496 teaching pairs and 55,296 scripted trials. These are **opportunities and controls**. No trained results exist.

Of 97,664 windows, the controller assigns 61,528 to specific skills. English, dialogue and replay occupy the remaining 36,136. Guided or stretch exposure may precede prerequisite mastery. The fixed no-feedback schedule exposes level 1 through stretch practice and never reaches level 2. In the simulated all-pass trajectory every skill receives practice at every level. The [full map](PHASE5K_MAP.md) reports delivered windows, including what happens if symbols stall. It makes no assumption about where a real learner will progress.

### Decisions for 5L and 5M

| Priority | 5L experience design | Independent 5M measurement |
|---|---|---|
| Communication | Preserve English and dialogue. Vary references, directions, speakers, goals and correction language. | New speakers and paraphrases, matched goal swaps, direct answers and explanations scored separately. |
| Information use | Show a person navigating a catalog, following references, asking for missing information and acting on evidence. Rotate source locations, editions and incomplete records. | Require a new route and a new combination of sources. Test whether search is necessary. |
| Relational transfer | Present adjacent observations and consequences in varied contexts. Keep derived answers and solution traces out. | Use independently authored frames, structures and consequences. Include cases where the inference is invalid. |
| Breadth and repetition | Prioritize independent families, especially the single remaining intraverbal training family. Record family, split, source lineage and effective masked exposure. | Hold out whole families. Challenge repeated wording, answer length, positions and first-record cues. |

Keep the 5J review-only inventory, its 2% cap and 100,007,936-position budget unchanged here. The 5J diagnostic showed 135–136 appearances per group and only 47 eligible leading groups, all LRFFC. Estimate distinct structures, usable prediction targets and repetition before setting generation targets. A proposed independent experience supply may supplement or replace existing material only under a separately reviewed allocation and source contract. This design does not make generated material eligible as legacy replay.

**Separation.** The public specification shares behavior definitions, interface limits and aggregate metrics. The future training and independent test implementations must separate generators, seeds, templates, books and family identifiers. A private evaluator owns answer keys, scope checks and sufficient support sets. Only authorized observations enter the training stream. Keep held-out answers, cue–target exports, hidden tags, solver traces and evaluation logs out of the learner's input, memory, copy routes and training targets. Audit normalization, token sequences, near duplicates, family lineage and shortcuts across splits. Keep the external benchmark unchanged, independent and out of this workflow. The existing development battery shares project code and provides no independent V2 result.

### Attribution and experiment boundaries

| Question | Comparison | Limit |
|---|---|---|
| Does the frozen reader use a source? | Same request under normal search, supplied support, absent support, changed facts and matched decoys. | Measures the whole system and its dependence on the evidence. |
| Does more computation help? | On development only, compare 4, 8 and 12 loops on the same checkpoint and exactly the same visible evidence. Track latency and invalid responses. | Extra loops cost more. Eight remains the reference. |
| Does the learner select information? | Compare a future model-directed policy with fixed search under equal access, calls, source IDs and response budgets. | The present system cannot answer this question. |
| Does training order or architecture cause gains? | A separately authorized future study could compare structured and shuffled exposure to identical observations. Compare M0, M1 and M2 at matched parameter and training budgets, with multiple seeds. | Outside the current single-trajectory pilot. Do not infer causality from checkpoint trends or compare against unrelated historical runs. |

## Reproduction and handoff

From the worktree root, with the project Python environment and the existing isolation hook, the first check reads the tracked specification, report, package and map. The second independently recalculates coverage from the local 5J summaries. Neither reads training text, runs a model or creates worlds. Refresh the two generated design artifacts only by explicitly adding `--write` to the second command after reviewing a specification change.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:OMP_NUM_THREADS = '2'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if ($LASTEXITCODE) { throw 'Missing isolation hook' }
& $py -B -m tools.phase5k
& $py -B -m tools.phase5k --proof G:/dev-slm-5j/runs/proof
& $py -B -m pytest tests/test_phase5k.py -m "not gpu" --tb=short
& $py -B -m ruff check .
```

The future offline reader accepts an already completed pilot's telemetry directory and a separately obtained final journal digest via `python -m tools.learning5k DIRECTORY --journal-sha256 DIGEST`. It checks the committed artifacts and rejects partial or mixed-version summaries. The digest binds the files to the supplied journal. It cannot prove the provenance of that journal. A changed runtime requires reviewing the measurement contract. The tool never opens a checkpoint or writes feedback. Only temporary synthetic telemetry and the public development probe shapes were used to test it here.

**Phase 5K ends at design and measurement.** The new generator, independent benchmark, learned search policy, training and confirmation are outstanding. The earlier access incident, provenance review, quota and retention decisions, integration and separate authorizations remain open. No approval follows from this audit.
