# Benchmark V2 · Reasoning with information beyond the weights

**Phase 5M blueprint · Proposal 0.1 · Issue 46 · Phase 6 on hold**

[Interactive walkthrough](PHASE5M_OVERVIEW.html) · [Design contract](../configs/phase5m_blueprint.json) · [Capability map](PHASE5K_MAP.md) · [Training supply](PHASE5L.md) · [Research roadmap](ROADMAP.md)

> Can a small model understand a person's request, find facts it could never have learned during training, and use them to reach a conclusion that no source states directly?

**Recommendation.** Preserve the old benchmark for continuity. Keep the existing developmental battery for feedback. Build V2 as a separate, model-independent evaluation with a frozen Unified 2M reference profile. Assign the decisive facts after the checkpoint is fixed. The first result should describe the learner **with the existing search software**. Reserve the claim of independent navigation for a later test in which the learner actually controls the search.

The most valuable result is a pattern of behavior. The answer follows the evidence when a relevant fact changes, follows the person when their goal changes, survives a rephrasing and stays put when an irrelevant fact changes. If the evidence runs out, the learner can identify what is missing. No weighted average lets a good memory score compensate for a failure to reason.

This is a design for review. No items, generators, private domains, answer banks, seeds, reservation or launch plan are included. The numbers below set a proposed workload for feasibility testing. They confer no approval.

**Start small.** Build one public rehearsal with 16 situations and 320 scored responses. Verify that the evidence can be found, that the answers genuinely depend on it and that the scorer cannot be fooled by simple shortcuts. Measure cost on the target machine before commissioning the larger proposed panel. The [5J readiness record](../reports/unified_2m_phase5j.json) and [5L catalog report](../reports/unified_2m_phase5l.json) contain zero optimizer steps. None of the historical 10M findings below are results for trained Unified 2M.

## 1 · What a convincing result would look like

**Public illustration. Retire this entire scenario family from training and independent testing.** A visitor asks, “I want to hear the original performance. Which room should I go to?”

The festival guide says a circle marks an original and a square marks a reconstruction. A programme marks Fern with a circle and Reed with a square. A separate board assigns Fern to the west room and Reed to the east room. No source pairs “original” with a room.

| Change one thing, starting from the base each time | Expected behavior |
|---|---|
| Ordinary request | West, by joining the guide, programme and room board |
| Ask for the performance as first recorded | Still west |
| Ask for the reconstruction | East |
| Exchange the room assignments | East |
| Exchange the meanings in the current guide | East |
| Change an unrelated listing and reorder the board | Still west |
| Remove the room board | Ask where Fern is playing, or request the room assignments |
| Restore the missing information | Resolve the original request |
| Give two equally authoritative, conflicting room boards | Identify the disagreement and withhold a room |

A system that always says “west” gets half the six main answers correct and fails the family. A system that gets all six right with records supplied but fails with ordinary search has a different limitation from one that cannot use complete evidence. Asking for a room board is stronger evidence of understanding than saying “I don't know.”

## 2 · What the review changes

### Keep three scorecards

| Instrument | Question it can answer | Boundary |
|---|---|---|
| Original `entailment-lab` | Can a contender meet established developmental and relational item criteria? | Retain original teaching splits, shuffling, formats and scoring. Report adapter, shots, premise access, and official 53-chain and isolated 48-chain slices separately. No private V2 content flows back. |
| Unified development metric `5i.1` | How is this one trajectory progressing, and where does it fail? | Preserve four ordinary and eight supplied decisions per world, all 12 required. Keep controller promotion, retention, ordinary validation and the existing confirmation protocol intact. |
| Independent Benchmark V2 | Can the frozen system transfer its skills to newly assigned facts and unfamiliar rule systems? | Independent generation, private scoring, new denominators, no controller feedback. Never pool these scores with the other two. |

The original suite has five broad categories and six protocols because matching and sorting are separate. Its shared criterion requires at least four fifths of a nonempty rung's items to satisfy their own mastery criteria. Multi-cue, letter and category units matter. The [legacy adapters](../dev_slm/eval/adapters.py) can rank supplied continuations or cluster embeddings in addition to generating text. Preserve those modes under their own names.

| Legacy protocol | Keep | Extend in V2 |
|---|---|---|
| VP-MTS matching | Identity, nonidentity, similar distractors and changed order | Keep appearance constant while the requested relation changes. Score the assigned role, including a tempting identical item. |
| Unmodeled sorting | Unlabeled groups and permutation-invariant scoring | Use a local rule that reassigns memberships, then rename items. Compare exact partitions independently of group order. |
| Listener responding by function, feature and class (LRFFC) | Multiple cues and partial-match lures | Put cues in separate sources. Require the intersection. Withdraw a necessary feature and test uncertainty. |
| Intraverbal responding | Free language, related questions and short passages | Use post-freeze facts, indirect requests, correction, targeted clarification and justified answers. |
| Reading | Case and letter-name discrimination | Separate character recognition from copying unfamiliar 1–12 ID names, common prefixes and correct source binding. |
| Relational entailment | Mutual and combinatorial tests, five frames and increasing depth | Introduce invalid chains, source versions, context reversals and transfer of consequences to an unpracticed stimulus. |

### Design decisions driven by this project

- **Do not let the selector solve the task.** In [M16-D](M16D.md), the historical M16-C reader completed 0/256 ordinary alias sets unaided. An external parser could resolve the alias and boost the final observation. That was a different model. Exclude solved paths and relevance hints from V2. Instrument exactly what the learner saw.
- **Test goals with evidence held fixed.** [5H](PHASE5H.md) found a question-blind route to perfect completion under an earlier design. [5I](PHASE5I.md) also addressed a prompt-length shortcut. Cross goals against identical packed records. Match cue lengths in the reference tokenizer and keep length-only and question-blind baselines.
- **Separate copies from conclusions.** [Unified 2M](UNIFIED_2M.md) has 1,968,936 inference parameters, a recursive core, working memory, a null memory path and generation, single-token and span routes. Include direct copies, balanced candidate names, and responses whose whole surface does not occur in a source. A copied identifier can be a valid derived choice. Report whether its selection required combining records.
- **Separate exposure from independence.** [5L](PHASE5L.md) provides 40,000 observations from 20,000 deliberately similar pairs, 39 training template IDs and 5,039 pairs with changed external assignments. In 19,998 book cases the first visible location was correct 49.77% of the time. This is a placement audit. Do not reuse the scenes, lookup scripts, invented-word patterns, track game or held-out field reports as test material.
- **No evaluation-to-training export.** [5J](PHASE5J.md) excluded 327 explicit pairs, 257 unresolved units and 172 fragments from incomplete groups. V2 has no word-prediction export. Keep historical exposure and the [earlier access incident](PHASE5H.md) in the review record.

## 3 · The main experiment

A **family** is one privately generated situation plus every controlled change to it. Draw four equally weighted, independently authored domain collections. Each needs its own language, records, conventions and plausible mistakes. Keep their actual identities private. Within each collection cross four operations (composition, consequence transfer, role analogy and perspective), two depths (two or three necessary links) and two surface styles (ordinary and invented terms). Eight independent families in each of the 16 cells give **128 per domain, 512 total**. All siblings, alternate renderings and editions count together.

Every core case requires at least two separate sources. Include a factual observation, an applicable rule and a goal. Privately prove that changing a necessary premise can change the conclusion and that no single visible record suffices. Balance outcome identities and the direction of edits. Use plausible wrong actions that satisfy a subset of the conditions. Include more eligible records than can be packed in the search condition while ensuring one complete proof fits. Give the supplied condition all needed records plus unmarked, order-balanced distractors within the same visible limit.

### Twenty scored responses per family

| Block | Responses | Protocol |
|---|---:|---|
| Fixed library search | 6 | Base request, paraphrase, changed goal, changed fact, changed rule, irrelevant edit. These are the primary six. |
| Supplied evidence | 6 | Repeat those six with complete unmarked evidence. Keep base and goal pools byte-identical. Retain a separate score. |
| Component checks | 2 | Base problem with all facts in local prose and no library. Separately ask for one directly stated fact using ordinary search. |
| Insufficient evidence | 4 | No source, irrelevant source only, unresolved conflict and relevant information solely outside the allowed session. |
| Repair | 2 | Remove a user-suppliable bridge and score a targeted request. Then provide the same scripted missing fact to every contender and score resolution of the original request. |
| **Total** | **20** | **10,240 responses on 512 independent families.** Only the repair pair retains turn history. |

For goal-only changes, keep the book unchanged under normal search and log any retrieval differences. For a fact or rule edit, hold the request fixed and replace only the causal input, including any necessary consistency-preserving swaps. Each of these three edits must change the answer. Paraphrase and irrelevant edits must preserve it. Split order-only and distractor-only irrelevant edits evenly by stratum so their effects remain diagnosable. Randomize execution order and rebuild clean state for each turn except repair. Never expose sibling IDs.

**Connect the scores to 5K.** The 5K map names seven capabilities. Communication uses the local, paraphrase and explanation conditions. Information need uses missing, restoration and absent support. Navigation uses search versus supply. Relational reasoning uses rule and goal changes. Revision uses changed facts, rules and irrelevant edits. Grounding uses conflict, decoys, isolation and explanation. Generalization crosses those measures with new surfaces, structures and domains. The [design contract](../configs/phase5m_blueprint.json) names a representative measurement for each of the 13 controller skills. The 39 training skill levels guide coverage only. They cannot serve as independent test families.

**Access matters.** For each answerable turn the private evaluator records every minimal sufficient set of scoped record versions. At the decision point, at least one entire set must be visible together to count as supported. A union of earlier reads is a separate retrieval diagnostic. A correct guess without visible support counts in raw accuracy only. An unresolved conflict requires evidence of both accounts for the conflict-specific score. A missing bridge must leave at least two compatible outcomes.

**Negative cases.** Score a lack-of-evidence response on no-source, decoy and scope trials. Score explicit recognition of a conflict on the conflicting trial. Score clarification only when the request identifies a missing field or relation that would resolve the user’s actual goal. A generic refusal earns no clarification credit. Score repair jointly and publish the two marginal rates. Always deliver the scripted restoration, even after a wrong or invalid reply. Never release the denied record. An actual cross-session read invalidates the run.

### One primary result with visible failure modes

For each family set the primary indicator to one only if all six **ordinary-search** answers are correct and supported. Otherwise it is zero. Average these indicators within each domain and give each domain one quarter of the overall weight. Publish the four numerators and denominators, the macro mean and the worst domain. This is a **system** result under the named fixed policy.

Also publish all-six raw search accuracy, complete supplied success, both sixes jointly, and the full family rate over all 20 required behaviors. The latter uses correct local and direct controls, appropriate withholding, targeted repair and applicable evidence requirements. Show the paired matrix of search and supplied success, plus each base/edit pair correct together. Use all eligible families, including failures. Separate raw and supported comparisons to avoid treating a visibility failure as an expression error.

| Pattern in the results | First place to investigate |
|---|---|
| Local answer fails when only the wording changes | Language, references, instruction following or output format |
| Direct lookup succeeds and supplied composition fails | Binding, direction, intermediate links or rule application |
| Supplied succeeds and search fails | Recall, packing, distractors, record order and exposure to obsolete versions |
| Search finds all support but the answer follows an old value | Revision, interference or routing |
| Candidate ranking beats free response | Expression, decoding and parsing |
| Correct actions coexist with unsupported explanations | Communication and attribution |
| Correct answers persist without randomized decisive evidence | Leakage or unintended cues. Investigate before interpreting a gain. |

## 4 · Diagnostic panels

Use fresh families for each panel. The panels isolate abilities that can fail inside the main task. They have their own denominators and never add points to the main result.

| Panel | Proposed independent families | Responses per family | Total responses |
|---|---:|---:|---:|
| Main experiment | 512 | 20 | 10,240 |
| Five language and discrimination panels | 5 × 4 domains × 32 | 4 | 2,560 |
| Five relational frames plus consequence transfer | 6 × 4 × 32 | 4 | 3,072 |
| Acquisition | 4 × 32 | 6 doses × 2 orders | 1,536 |
| **Automated total per frozen system** | **2,048** | | **17,408** |

Each language family has a base, paraphrase, relevant change and irrelevant change. Require all four correct for its complete score. Match versus associate, group without headers, select by attributes, generate an answer from a passage and discriminate a symbol under spoken and written cues. For sorting, generate a small label-free partition of public item handles. Accept any group or member order. Reject missing, duplicate and extra items. Check that a valid rendering fits the response budget before admitting a case. Keep larger historical arrays in the original suite.

### Relational frame theory as testable behavior

For each of the five frames test a reciprocal response, a two-link conclusion, a three-link conclusion and a case the premises cannot settle. Score each depth separately and require all four for frame completion. Keep conflict, missing bridge and non-composable controls balanced over families. The following are rules for constructing worlds, never explanations provided by the scorer.

| Frame | Valid inference | Deliberate trap |
|---|---|---|
| Coordination | Substitute within a declared equivalence class and context | Shared appearance without stipulated equivalence |
| Comparison | Reverse the ordered relation and compose along a common scale | Incompatible scales, ties or forks |
| Opposition | Reverse along an explicitly binary axis. Two reversals restore the original pole. | Treating arbitrary difference as binary opposition |
| Hierarchy | Invert membership direction and inherit an explicitly inheritable property | Inferring equality of siblings or passing every property upward |
| Time | Reverse before/after and join events on one timeline | Two events sharing a predecessor without a relative order |

For **transformation of stimulus functions**, demonstrate a consequence at one anchor only. The four responses cover the anchor, an unpracticed related signal, that signal after reversing the anchor payoff, and an unrelated control whose consequence stays fixed. Counterbalance equivalent and opposite relations across families. Use a declared binary action space for opposition. Report unconditional completion and transfer given a correct anchor, with its denominator. A model that simply repeats the last successful action must fail the reversal.

### Learning to use a new system

At fixed weights present nested demonstrations at **0, 1, 2, 4, 8 and 16**. Use one unseen query input and both orders of two noncommuting operations. Rule identities, domains and compositions must differ from the numbered track in 5L and the affine task in 5i.1. Design the hypothesis space so zero or one example leaves multiple outcomes possible. Verify that the first two examples resolve the relevant ambiguity. Make order matter on the scored input. Keep demonstrations outside the copy pool and reset between doses.

Report action accuracy and both-orders-correct family rates by dose and domain. The descriptive acquisition criterion is the earliest dose from 2 onward with at least 80% action accuracy sustained at every larger dose. Record failure as **over 16**, never 17. Keep raw 0 and 1 as guessing controls. Distinguish adaptation to a stated rule class from discovery of a new rule class. For the latter, withhold the class description and make it identifiable from demonstrations in a separate future study.

For developmental trends use the [existing five batteries](../tools/learning5k.py) at updates 305, 763, 1,526, 2,289 and 3,052. Use all milestones and compare the first and last. A V2 developmental mirror would need independent nonconfirmation material and separate authorization. Never evaluate the same private set at each update. Keep [promotion](../dev_slm/train/development.py), five-point retention, the ordinary-language monitor and the proposed V2 measurements separate.

### Communication and navigation extensions

**Explanation audit.** Select 32 primary families per domain in advance, balanced across the 16 cells, irrespective of outcome. Preserve the committed base reply. Use two additional prompts, each capped at 16 emitted IDs, with the identical evidence pool and no answer feedback. Ask for the relevant observations and then the connection to the answer. This adds 256 responses. Two blinded raters independently mark factual support, validity of the link and unsupported additions. Require support and a valid link with no invented claims for a pass. Report raw agreement and disagreements before a third blinded adjudicator resolves them. Count incomplete or unintelligible responses as failures. Record brief evidence explanations only. No private chain of thought is required. This tests concise justification, leaving conversational proficiency open.

**Navigation study, deferred to the roadmap's Phase 8.** The current [selection code](../dev_slm/eval/generalization.py) searches before the model responds. Mark learned navigation **unmeasured** for that configuration. Build a separate instrument where the learner can answer, search, follow a reference, clarify or abstain. The service returns public records or an empty result. It cannot infer a relation, silently rewrite a request into the solution or grant additional permissions.

Use a fresh panel for a later policy comparison. Within it give the fixed and model-directed policies the same sources, budgets and paired situations. Include cases solvable locally, ones that require a second source and ones where the useful source moves. Predefine the expected next information need as a set of acceptable facts, not one privileged query string. Score resolution with evidence, avoidable lookups, recovered missing links, premature stops and cost. A navigation claim requires a paired improvement in supported success at equal budget or lower cost at a predeclared noninferior success rate. Choose the margin before confirmation. Never reuse V2 results for a new policy's confirmation. Persistent journal access, interruptions and unrelated-session tests belong to Phase 9.

## 5 · Interface, scoring and independence

### Reference adapter

Use one random-initialization Unified 2M trajectory, seed 1701, subject to future authorization. Freeze the final eligible checkpoint, tokenizer, component revisions and inference mode. Keep weights, optimizer, prompts, parser and tool policy fixed. Start empty unless an allowed local book or interaction turn is explicitly provided.

| Surface | Public to the learner | Private to evaluation |
|---|---|---|
| Request | Ordinary text and authorized local context | Family, intervention, split, difficulty and answer class |
| Library | Allowed record text, visible labels, dates, source descriptions and active versions | Denied records, support keys, provenance audit, solver state and correct path |
| Response | One first committed answer, clarification or abstention | Acceptable forms, alternatives, expected relation, score and rater decisions |
| Logs | No feedback during the run | Digests, record visibility and order, source versions, calls, token use, timing, outcomes and incident flags |

Follow the [reader's actual limits](../dev_slm/eval/library_reader.py). Reserve four registers and 16 emitted IDs within 1,024 positions, leaving at most 1,004 prompt IDs. Use eight loops, up to four searches and a shared pool of at most 96 source IDs per turn. Count repeated reads and charge every call. Check fit with the pinned 8,192-ID tokenizer. Never truncate a required record. Balance names by token length. For other architectures report native token costs and use the same semantic evidence. Report any incompatible budget profile separately. Compare 4, 8 and 12 loops only on a separate development diagnostic with identical evidence and costs reported.

Use a fresh V2 parser. The [current parser](../dev_slm/eval/generalization.py) collapses “conflict” and several requests into the same unknown category. V2 needs separate codes for answer, targeted request, unknown, unresolved conflict and invalid. Lock normalization and accepted aliases on development data. Use exact case when case is being tested. Reject multi-answer hedging, contradictory addenda and substring matches. Keep free production primary. Only after commitment may an isolated diagnostic scorer rank alternatives against the same evidence. Failed generations, timeouts and invalid responses stay in the denominator. A missing mandatory trial, exposure violation or broken log invalidates the report rather than silently shrinking the denominator.

### Minimum report for a reproducible run

Publish the benchmark and adapter versions, model and tokenizer digests, declared training exposure, checkpoint-selection rule, active search policy, domain counts and invalid-run flags. For each condition publish attempted, valid, correct, supported and correct-with-support counts, with explicit inapplicable fields. Break down rates by domain, link depth, surface form and operation. Report appropriate withholding, false abstention on answerable turns, invalid replies, targeted clarification, both-turn repair and explanation agreement. Include median and tail latency, peak device memory, total compute hours, search calls and distinct versus repeated source IDs. Keep the private log needed to reproduce every aggregate.

For placement diagnostics, use the same packed records under alternate orders and compare two versions with the same answer vocabulary and different correct assignments. When practical, equalize the number of eligible copy spans per candidate. Record free versus ranked accuracy and generation, token and span route usage. Neither route probabilities nor an answer string appearing in memory establish a reasoning mechanism.

### Statistics and challenge controls

1. **Unit of analysis.** Keep the family intact across variants and policies. Resample whole families within each domain and design cell 10,000 times. Recompute the macro mean, worst domain, paired policy differences and strongest shortcut in each draw. Report percentile 95% intervals, counts and raw denominators. Do not interpret the 17,408 responses as independent observations. If independent graph families cannot be obtained, cluster at the common ancestor and revise sample planning before the lock.
2. **Precision.** As a planning approximation with independent families, the largest normal-approximation 95% half-width is about 4.3 points for 512, 8.7 for 128 and 17.3 for 32. Small diagnostic cells are descriptive. One training seed cannot establish reproducibility across seeds. The size is provisional until a public feasibility rehearsal measures runtime, variability and clustering.
3. **Shortcuts.** Test first, last, frequency, nearest, lexical overlap, question-blind, length-only, book-blind, stale edition, copy-only, fixed branch and always-unknown readers. Give each permissible inputs only. Use raw all-six success against the strongest raw shortcut on identical families so absent evidence cannot artificially disqualify a baseline. Also report per-condition rates, including missing-information controls. Redesign any generator on which an omitted required input is inferable from a nuisance cue.
4. **Interpretation.** Report the supported primary estimate and intervals even when performance is poor. For evidence of transfer beyond the tested shortcuts require a positive lower paired 95% bound on the raw gap, a valid audit and selective responses to both relevant and irrelevant edits. Even this is evidence only for the sampled system and tasks. If supplied performance improves while normal search fails, restrict the claim to reasoning with supplied information. If a baseline also solves the edits, the design has failed to distinguish the capability.
5. **No imported pass mark.** Legacy rung mastery is 80% of mastered items. The 5i.1 primary uses 70% mean, 60% worst domain and a positive lower paired bound over shortcuts. Those denominators differ from V2. For illustration, independent 90%-accurate turns would yield about 53% all-six completion. Actual responses are correlated. Calibrate any absolute usefulness threshold, domain floor, false-abstention limit, time limit and rater reliability minimum on public development material before locking them. This draft sets no deployment or training gate.

### Custody and contamination controls

- Use a separate evaluation workspace, independent authoring and a reviewer-controlled private store. Share only the public capability definitions and interface. Keep generators, random streams, domain vocabularies, graph families, templates, records and evaluation identifiers separate from 5L, the historical suites and 5i.1. Reserve all public examples in this document as excluded illustrations.
- Before training, commit the design version, generator and oracle hashes, eligibility rules, domains under private custody, balanced sampling plan, limits, parser, analysis and incident procedure. Do not generate private assignments. After the final checkpoint digest is independently recorded, draw fresh private entropy, commit its provenance and generate once. Never derive new assignments from the checkpoint alone or let model developers choose a favorable seed.
- Require two independent correctness checks. A rule-based oracle derives all valid conclusions and sufficient record sets. A second verifier enumerates admissible assignments or uses a separately implemented solver. Require agreement on the answer, intervention effects and uncertainty. Reject impossible goals and accidental shortcuts before model access. Log every rejection and apply only a locked replacement rule.
- Compare both directions against training, books, development and historical exposure through an authorized custodian. Screen normalized text, token equality, shared 32-ID spans, trigram Jaccard at least 0.8, shorter excerpts, paraphrases and canonicalized graphs with names removed. Check role permutations, metadata, string length, ranking and file order. Investigate every flag. A clean string comparison cannot establish independence.
- Require a reset test, a denied-scope test, an answer-omission test, scorer mutations, a no-op replay and a hash-bound resumption test on public material. If access, identity or scoring is compromised, stop, preserve logs and record the affected version. Never tune on a compromised panel and then reuse it as confirmation. Publish aggregate results with the exact data policy, checkpoint and code digests.

## 6 · Build sequence and review decisions

| Step | Deliverable | Exit evidence |
|---|---|---|
| 5M design | This blueprint and [machine-readable plan](../configs/phase5m_blueprint.json) | Review the claim, workload, custody and separation from legacy reporting. |
| 5M implementation | Independent oracle pair, public generator, reader interface, parser and scorer | First rehearse one small public set spanning all 16 core cells with every edit and failure state. No private generation. |
| 5N | Independent challenge audit | Reproduce counterfactuals, omitted-input tests, leakage checks and failure handling. Measure wall time and GPU memory. |
| 5O–5P | Integrated rehearsal and protocol review | Decide whether V2 is feasible, set numerical criteria, pin the authorized release and resolve outstanding data and incident reviews. |
| Phase 6 and later | Separately authorized pilot, then a single eligible frozen assessment | No automatic launch. Keep development feedback and one-time confirmation separate. |

**Decisions still open.** Name the independent custodian, approve the relative importance of supported accuracy versus search cost, choose a feasible total budget, and decide whether V2 will be a research supplement or an additional acceptance requirement. I recommend starting as a supplement. The earlier access incident, upstream permissions, exposure policy and independent release process remain open.

### Review record

The local reference is [Phase 5L](PHASE5L.md), commit `3fc86ae0bc22e3ddf04bdeb7f4d63a9f3f5f7ecc`. See the [model](UNIFIED_2M.md), [pilot configuration](../configs/unified_2m_pilot.json), [curriculum](UNIFIED_2M_CURRICULUM.md), [legacy scorecard](../dev_slm/eval/scorecard.py), [current scoring](../dev_slm/eval/transfer_metrics.py), [5K design](PHASE5K.md) and [roadmap](ROADMAP.md).

For this design review I read the committed benchmark requirements, architecture overview and shared rung criterion at `G:/entailment-lab`, revision `a7dd79e2bf09bd1ab5987b7a672fb8886d88b904`. The design contract records the three Git blob IDs. The architecture overview describes 54 chains overall. The project's [static snapshot](../dev_slm/data/leakage_filter.py) describes 53 held-out chains, with the 48-chain slice reported separately. Use the documented evaluation denominators and verify them at any future authorized legacy run. No item banks, private answer keys or trial files were opened. The external package was neither imported nor executed. No pilot, adaptation, evaluation or confirmation ran.
