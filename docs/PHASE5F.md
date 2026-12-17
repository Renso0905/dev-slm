# Phase 5F · Unified 2M review packet

17 December 2026 · Issue #46 · Local technical candidate only

**Decision requested** — Review the new examples, promotion probes and recovery checks independently. The candidate has no approval ledger or training authorization. The registered checks measure available learning signals, scripted behavior and preparation integrity. Learning and retention by a trained model remain open questions.

## Release to review

| Item | Identity |
|---|---|
| Worktree | G:/dev-slm-5f · task/46-phase5f · stacked on the reviewed, unmerged 5E worktree |
| Parent | 213c3ec67a3e4e8dd64b5ffda0dc25363caca048 · G:/dev-slm-5e/runs/corpus_5e_review |
| Parent manifest | aa0910509c0c042cca25373c4558cb57c88295fbae137adf16ea92cbdd544f59 |
| Implementation | 2dc5e46, 7d4bf85, then 4e9939d482726ca9d80f580abe3225beb0e7fedd |
| Candidate | runs/corpus_5f_review · unified-corpus-v7 · workshop-6 |
| Manifest SHA-256 | e036c31c878f3a9ee4677375f9a581139c31bb3b5a8630ab4d47565752d04049 |
| Evaluation plan SHA-256 | 011f8402f49f08f34e7482b79ac0252c58b7ce4fdc6a0035772adf24f9c86c59 |
| Tokenizer SHA-256 | e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c |
| Initial checkpoint SHA-256 | 218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883 |
| Local proof | runs/review · [aggregate report](../reports/unified_2m_phase5f.json) |

The starting audit is in G:/dev-slm-audit5e/runs/check/REVIEW.md. Thirteen tests failed on 5E before repair. The tests that passed on the old implementation were strengthened to require observer-dependent answers and competing aliases. The first 5F build in runs/corpus_5f_candidate is superseded (manifest 3a025cd6d278cdb7e1490ff50d19bd112dab4ea3f2dbc89ca51517af5edc931a). Its expanded test exposed a residual alias ranking shortcut. The only subsequent package change was in eval/world_probes.py. All 56 files other than that build's plan and manifest were copied by verified digest into the final directory. The plan and manifest were frozen again. Both older releases are preserved.

## Repairs and counterexamples

### Recovery integrity

The new train/numerics.py checker validates floating model state, both optimizer branches, second moments and EMA shadow data. It checks tensor names, shapes, dtypes, per-parameter steps, EMA count and schedule. The same checker runs at the live update boundary, before save publication and on a serialized state before any model or optimizer loads. Active-run violations use the existing failure stop. The trusted local recovery requirement is unchanged.

The original cutoff remains at 2,442. The first EMA observation is due at cursor 2,443 and the final count is 610. Disposable tests used clean pointers at 0 and 2,400. NaN in Muon momentum, infinity in AdamW variance, a negative variance and a NaN in the EMA failed the gate. The previous pointer remained available. A checkpoint with a recomputed file digest but invalid contents was rejected before it could overwrite a changed live tensor. A changed loss entry before the next save still raised journal drift. These are deliberately injected faults. No real optimization or trained restart was involved.

### Promotion and evidence

* **Function** now includes a gate-only change with a fixed point outcome, a reversal of the paired bridge, restoration of the unrelated signal's connection and two different starting tap counts. This separates gate lookup, propagation and magnitude from response position.
* **Perspective** now includes two people with separate observations. In a movement story the requested person and the observer both vary while the movement and the word “watched” stay fixed.
* **Network** now includes two competing alias cycles. Both carriers are named and their possessions stay fixed when the aliases are rewired. The first version still let a reader choose the first carrier returned by search. It solved 64/64 in both forms at level 1 and advanced at the second scheduled review. The final paired questions always name both aliases and ask for the first or second. The audit now compares the entire ranked hit sequence across those questions.
* **Abstention** now has sufficient and insufficient siblings for the same public question, including broken keys, comparisons on mismatched units, temporal forks, equality and rank. The four old phrases identified 1,024/1,664 unknown responses with no false alarms in 5E. On 35,712 new requests the same heuristic fired 4,096 times, including 2,048 false alarms. This is a 50% precision on that subset. The evidence test also requires a supported or locally solvable counterpart for every unknown question in each review family. Zero and one acquisition demonstrations remain diagnostic only.

These changes use metric version 5f.1. The questions, number of variants and complete sets differ from 5E. Use the paired mechanism checks for comparisons across releases. The 80% and 70% requirements, two eligible reviews, five-point retention tolerance and 8/4/2 promotion doses are unchanged.

### Training observations

* Local label rows draw the requested place independently of visible record order. In multi-candidate local practice the distractor lengths are matched to long target labels. Aliases can no longer be resolved by always copying the first visible name. Single-candidate practice remains intentional.
* Both stations now accept the same two tabs, selected independently, with separate installations and table orders. Switching just the attempted tab reverses the indicator without changing the other device, book or goal. The physical result still does not change solely because the observer states a different goal.
* The preparation criteria require each station's first-choice heuristic to fall within five percentage points of 50% and constrain fixed positions on competing lists and aliases to 65%. The positional check was corrected before freezing to count each of the five possible slots. Combining all four non-first positions would treat a five-way choice as binary. The thresholds are engineering choices.

## Systematic curriculum audit

Each skill was checked at every registered level in the development namespace. There were 64 fresh families per skill and level, with both phrasings of each family. Each complete family requires all its trials to pass. The two phrasings of each family are correlated. The table reports individual requests including both forms. See runs/review/controls.json for exact scores and denominators. Reference responders and heuristics see the prompt and bounded public search output only.

| ID | Skill | Tested progression | Level 0 | Level 1 | Level 2 |
|---|---|---|---:|---:|---:|
| 0 | Symbols | Echo, delay, interference | 256 | 256 | 256 |
| 1 | Discrimination | Two owners, five owners, correction | 512 | 512 | 768 |
| 2 | Naming | Bidirectional labels, competitors, alias and revision | 512 | 1,024 | 1,280 |
| 3 | Observable | Quantities, middle distance, units and disagreement | 512 | 640 | 1,152 |
| 4 | Arbitrary | Winner cue, new bindings, reversal | 512 | 640 | 640 |
| 5 | Inverse | Time, rank, space in both directions | 512 | 1,024 | 1,536 |
| 6 | Composition | Two links, three links, temporal fork with resolution | 1,920 | 1,920 | 2,432 |
| 7 | Function | Paired and reversed signals, missing connection, varying magnitude | 1,280 | 1,408 | 1,920 |
| 8 | Context | Installation and goal, joint changes, new manual | 512 | 640 | 1,024 |
| 9 | Network | Key bridge, competing alias groups, obsolete local fact | 512 | 1,024 | 1,152 |
| 10 | Analogy | Roles across voices, lending, distracting transaction | 512 | 1,024 | 1,024 |
| 11 | Perspective | Two observers, time shift, hidden movement | 1,024 | 1,280 | 1,792 |
| 12 | Acquisition | Both orders after eight, four and two demonstrations | 256 | 256 | 256 |

All 35,712 requests were scored through the free-response parser. The reference passed 64/64 complete families in all 78 combinations of skill, level and wording. The maximum prompt with registers and output allowance used 178/1,024 positions. All 23,552 required reads had support. No tested shortcut solved a complete family. Individual questions can still be solved without reasoning.

The original five controls run across all 39 cells. A sixth combines the 5E review's specific failures with ordinary solving for companion tasks in the 12 affected cells. The 1,664 within-family questions with an unknown answer all had a solvable counterpart under the same wording. This counts question groups. A group can have multiple unknown responses.

Separate controller fixtures pre-satisfied prerequisites and set the target difficulty before using the first two actual scheduled review seeds. The reduced reader scored 0/64 on both forms at each review and received prerequisite practice. The reference scored 64/64, passed on the second review and either advanced or maintained the cap. These are independent simulations, with no changes to the candidate schedule.

| Skill and starting level | Review cursors | Reference disposition |
|---|---|---|
| Function 0 | 305, 700 | Advanced |
| Perspective 0 | 305, 763 | Advanced |
| Network 1 | 305, 763 | Advanced |
| Composition 0 | 305, 600 | Advanced |
| Observable 2 | 300, 305 | Maintenance |

The training-namespace lesson audit adds 64 private pairs for each of the 39 combinations, split evenly between causal and prefix layouts. It checks changed answers and real collated labels. Function and context also test both attempted tabs independently. The separate transfer matrix has 312 renderings plus 1,338 distinct adaptive template combinations. Its registry and example material are local in matrix.json.

Seven full metadata simulations cover no feedback, misses, passes, alternation, stalled skill, regression and provisional reports. They conserve the nine source quotas, the five memory intervals and 3,076 stretch windows. There were 34,102 prerequisite windows with no feedback and 17,246 on universal passes. All 13 skills reach the cap on universal passes. Restart checks compare 100 subsequent plans at cursors 47, 99, 304, 305, 2,442 and 2,443, then the remaining plan at 3,051. The metadata and fixed archive checks are exhaustive within their stated scope. Sampling adaptive templates cannot predict the future learner's trajectory.

## Corpus and live verification

| Measure | Phase 5E | Phase 5F |
|---|---:|---:|
| Local first-candidate accuracy with competing labels | 358/358 | 73/358 |
| Local alias subset | 117/117 | 22/117 |
| Competing local labels on universal passes | 3,025/3,025 | 821/3,025 |
| Alias subset on universal passes | 854/854 | 162/854 |
| First listed tab per station, ignoring attempt | 14,888/14,888 | 7,366/14,888 |
| First indicator at a supported decision | 7,444/7,444 | 7,444/7,444 |
| Dependent events with sufficient evidence | 27,270/27,270 | 27,270/27,270 |
| Required book names with legal copy | 2,253/2,253 | 2,253/2,253 |
| Complete prior mentions for those names | 0 | 0 |
| Four head denominators | 94,021,531 / 93,754,648 / 93,487,765 / 93,220,882 | 94,020,574 / 93,753,691 / 93,486,808 / 93,219,925 |

There are 4,388 single-entry controls among 4,746 local lists. Counting those would conceal residual position effects on multi-candidate cases. Fixed-schedule target slots had counts 73, 63, 56, 89 and 77. The station-only rule got 3,708/7,444 first and 3,658/7,444 second readings by choosing the first listed tab and following the station table. This retains real table use and tests the necessity of the requested tab. Changing the attempted tab alone changed the outcome on all 14,888 interventions. The earlier prior-outcome test remains at one correct response per opposite pair, zero complete pairs.

The corpus holds 64,459 generated training and 1,318 validation workshops, zero rejected or retried rows and 35 in-place name redraws. There are 18,260 matched dependent primary events. The book naming fraction is 2,253/2,645 answerable events, 1,845 multi-ID. The four-mapping convention check retains 3,024 two-movement lessons, with the old equality heuristic solving 1,527. There were 1,453 ambiguity checks, including 177 competing claims.

The 97,664 windows include 73,248 causal, 24,416 prefix and 52,251 memory opportunities. The accounting is 96,340,094 content IDs, 390,656 registers and 3,277,186 padding positions. The total charge is **100,007,936**. Physical tensor allocation including independent segments is 120,056,020 at width eight and 119,246,497 at four. There are 1,676 individually high-padding windows and no whole microbatch above 15%. The live checker passed all 12,208 batches of eight and 24,416 batches of four, covering 84,948 scored events. It compares main inputs and labels, aggregate head counts and coverage, and checks contrastive eligibility with the actual packed origins.

The 28 natural source, index and replay assets are byte-identical to 5E. Source reconstruction was performed in the prior technical review. This pass verifies the pinned input digests, source catalogs, tokenization, grouping and exclusion. See [5E](PHASE5E.md) for the whole-family reservation rounding. There are 106,864 indexed natural records and 31,105,598 IDs. All 2,882 validation records remain outside the training index. Forward replay retains 363 eligible and ten reserved records, 69–70 exposures per eligible record, 1,989,576 content IDs and a minimum repeated-chain gap of 50,177 positions.

The fresh split scan found no automated collisions among 193,792 distinct normalized and token records against 1,922,459 validation span hashes. Repeated book strings are collapsed. Exact text, token and trigram tests cannot settle semantic near-duplication, source rights, exceptions or redistribution. Those remain independent review topics.

## Engineering proof and limits

* All 57 release files and 95 Python package files were verified against the manifest and the recorded Git tree. The verifier matched 30 supporting JSON reports. The final local decision SHA-256 is f12a675278765e48fe5bdd96f5a4fed6e0fb53952e1f8682674e41cc74cfb47d. Independent approval requires another reviewer to pin the identities outside the mutable release. The original and final 5F matrices and accounting agree. The additional collated tab intervention pass used the first 5F build. Its 56 data and audit files, renderer and collator are identical to those in the final build. That pass covered 11,138 causal and 3,750 prefix changes. The final lesson audit also checks 768 tab interventions across all six function and context levels.
* Both live inspections returned zero updates, 97,664 slots and 32,768 first-plan positions without creating a run directory. The separate primary battery supplied support on 2,048/2,048 development decisions across 512 worlds. Its five established shortcuts solved zero complete worlds.
* RTX 3080 eight-loop BF16 forward and disposable backward checks passed at both widths. Minimum reported headroom was 8,295,799,808 bytes in the fixture. No optimizer was stepped. The separate real-data check covered 24 finite loss rows, 20 paired contrastive cases and four tail-isolation tests. Contrastive loss changes agreed with their target within 0.000003. Eligible batches numbered 578/24,416 at four and 737/12,208 at eight. The synthetic EMA export had zero steps and zero tokens. The full reader reproduced scores, generation and copy behavior without evidence, with local evidence and with duplicate retrieval origins. The raw initial file and model tensor digests stayed unchanged.
* The larger evaluation has a cost. The level-zero rotation projects 84,352 requests. Universal passes project 103,936 fresh, 30,208 baseline and 147,008 retention requests. Add 33,920 phase trials and up to 132,480 candidate scores. Under concurrent verification the CPU preflight projected 36.9 and 98.2 hours in the two scenarios, excluding separate ranking overhead. A frozen eight-loop CUDA sample on one question per cell with both forms took 120.4 seconds for 78 requests while other checks ran. It verifies the reader path on all levels. It is too small and too sensitive to system load for scheduling. Check isolated review timing before committing machine time.
* The focused suite passed 122 CPU tests with two deselected. The broader nontraining suite passed 339 with 16 deselected and two excluded modules. CUDA passed two with 35 deselected. These suites overlap. Ruff and npm's scaffold test passed. There are no typecheck or build scripts in package.json. The first split and token verification commands ran too early to attach a release hash. Both were repeated after freeze.

## Decision

**Ready for independent technical review. Keep training on hold.**

| Gate | Result | Evidence or remaining decision |
|---|---|---|
| G1 · Budget and isolation | blocked | Accounting, grouped split, replay and automatic scans passed. Independent provenance, rights and semantic review remain open. |
| G2 · Consequential actions | pass | Complete support on 27,270 dependent events and all 7,444 required first indicators. |
| G3 · Naming | pass | Required legal action and no prior complete disclosure. Local slot controls checked separately. |
| G4 · Matched edits | pass | Book, tab, gate, observer, alias and missing-evidence interventions. |
| G5 · Shortcut resistance | pass | Registered and expanded controls failed promotion. Novel shortcuts are possible. |
| G6 · Coverage | pass | Fixed schedule, 39 development and lesson cells and sampled adaptive renderings. |
| G7 · Adaptation | pass | Synthetic schedule, threshold and scripted promotion checks. |
| G8 · Reproducibility | pass | Local pins, exhaustive two-width replay, recovery and frozen-reader checks. Integration remains pending. |

Software and frozen hardware preflight passed. Source approval and owner authorization remain blocked. Sustained optimizer capacity, numerical equivalence after a trained restart, a completed EMA, actual acquisition, retention and generalization are unverified. Architecture, initialization, tokenizer, optimizer, quotas and charged budget remain fixed. No project update, sealed world generation or external benchmark evaluation occurred.

## How to repeat the checks

Use a clean worktree at the implementation revision with new ignored output directories. Preserve the review candidate and never issue your own ledger. These are the commands for the materialized builds. The transfer from the first build to the final one copied every manifest-listed file except audit/confirmation-final.json into a fresh tree, verified its SHA-256, then froze a new plan. A clean rebuild can use the final directory name throughout. The seven synthetic feedback schedules and planner outputs were carried forward unchanged. The only intervening production code edit selects the public alias question. The final matrix, controlled readers, readiness, scorecard, live passes and frozen checks ran on that revision.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
& $py -B -u -m dev_slm.data.phase5b G:/dev-slm-5e/runs/corpus_5e_review runs/corpus_5f_candidate
& $py -B -u -m dev_slm.data.overlap runs/corpus_5f_candidate
& $py -B -u -m dev_slm.train.scenarios runs/check/feedback
& $py -B -m dev_slm.train.development plan --config configs/unified_2m_pilot.json --out runs/check/plan
& $py -B -u -m dev_slm.data.freeze runs/corpus_5f_candidate runs/check
& $py -B -u runs/check/edits.py
& $py -B -u -m dev_slm.data.freeze runs/corpus_5f_review runs/review
& $py -B -u runs/review/identity.py
& $py -B -u runs/review/split.py
& $py -B -u runs/review/retokenize.py
& $py -B -u -m dev_slm.train.lessons5b runs/corpus_5f_review runs/review/matrix.json
& $py -B -u -m dev_slm.data.scorecard G:/dev-slm-5e/runs/corpus_5e_review runs/corpus_5f_review runs/review/scorecard.json
& $py -B -u tests/diagnostic5d.py runs/corpus_5f_review runs/review/controls.json
& $py -B -u tests/audit5d.py runs/corpus_5f_review runs/review/teaching.json
& $py -B -u runs/review/ambiguity.py
& $py -B -u runs/review/promotions.py
& $py -B -u -m dev_slm.train.live5b runs/corpus_5f_review runs/review --workers 5
& $py -B -u -m dev_slm.train.pilot inspect --index runs/corpus_5f_review --root runs/no_launch --assets G:/dev-slm --size 4
& $py -B -u -m dev_slm.train.pilot inspect --index runs/corpus_5f_review --root runs/no_launch --assets G:/dev-slm --size 8
& $py -B -u -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --assets G:/dev-slm --index runs/corpus_5f_review --out runs/review/readiness
& $py -B -u -m dev_slm.train.frozen5b runs/corpus_5f_review G:/dev-slm runs/review/frozen.json
& $py -B -u runs/review/smoke_gpu.py
& $py -B -u runs/review/optimizer.py
& $py -B -u runs/review/recovery.py
& $py -B -m ruff check .
& $py -B -m pytest tests/test_phase5f.py tests/test_phase5e.py tests/test_phase5d.py tests/test_phase5c.py tests/test_phase5b.py tests/test_signal5b.py tests/test_pilot5b.py tests/test_corpus.py tests/test_development_integration.py tests/test_development_worlds.py tests/test_external_library.py tests/test_unified_2m.py -m 'not gpu'
& $py -B -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu
& $py -B -m pytest --ignore=tests/test_train.py --ignore=tests/test_teach_adapt.py -m 'not gpu' -k 'not live_entailment_lab and not full_checkpoint_eval_smoke_with_capped_items and not test_train_loop and not upgrade_training_cache_and_reload and not tier1_depth_extrapolation_r4_to_r12_and_bptt_grads and not matches_live_benchmark'
npm test
& $py -B -u -m dev_slm.train.refinement runs/corpus_5f_review runs/review G:/dev-slm-5e/runs/corpus_5e_review
& $py -B -u runs/review/verify.py
```

The supplemental scripts under runs are local and ignored. The final verify.py compares the two existing builds, including the saved test logs, and is specific to this handoff. The tracked gate is dev_slm.train.refinement. Re-running timed tests can change proof file hashes. Use new directories instead of overwriting evidence.

### Next independent decision

1. Rehash the manifest, implementation, full plan, acceptance criteria, parent, tokenizer and checkpoint. Verify against the committed aggregate outside the release. Check the selected source terms, grouping, attribution, raw transforms and semantic near copies.
2. Inspect samples.md, matrix.json, controls.json, teaching.json and scorecard.json in runs/review. Try new controls that ignore a necessary link or exploit rank and position. Recheck that changing one participant or rule changes only the appropriate outcome. Review false abstention and the cost of the expanded battery.
3. Repeat the fault injections in a disposable directory. Inspect the individual software, hardware, provenance, capacity and authorization verdicts. Reverify after integration. If a package byte or configuration changes, regenerate affected proofs.
4. Only an independent reviewer can decide whether to accept the candidate. The owner's update grant is separate. The earlier suggestion of a pause at 31 remains a proposal. No optimization command is included.
