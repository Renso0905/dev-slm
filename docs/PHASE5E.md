# Phase 5E · Unified 2M independent review packet

17 December 2026 · Issue #46 · Local candidate only

**Decision requested** — Review the release and the changed mastery tests. No approval, integration, training grant or confirmation has occurred. Keep the pilot on hold. Evidence here concerns the renderer, curriculum, controller, recovery and frozen model interfaces. It cannot establish that the learner will acquire or retain these skills.

## Identities

| Item | Value |
|---|---|
| Checkout | G:/dev-slm-5e · task/46-phase5e · dependent on the unmerged 5D checkout |
| Preserved 5D base | 82a0f97322237128987c6b2087fc5712c8c86d29 · G:/dev-slm-5d/runs/corpus_5d_candidate |
| Parent manifest | 256f0486464fd6347f6c38b265867e5aeedfcee9f54bfa288f92786f1d90c74b |
| Implementation | ef6c5051215e8fd13854fe78cdaff011ec9fde25 then d0e27c9124c20a45883c346da90047ca908e8440 |
| Review directory | runs/corpus_5e_review · unified-corpus-v6 · workshop-5 |
| Manifest SHA-256 | aa0910509c0c042cca25373c4558cb57c88295fbae137adf16ea92cbdd544f59 |
| Evaluation plan SHA-256 | beced2a0490eb360959f9eeee7c0f34261d05201c145d8a68498bd4487ce5724 |
| Tokenizer SHA-256 | e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c |
| Initial checkpoint SHA-256 | 218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883 |
| Evidence | runs/review · [aggregate record](../reports/unified_2m_phase5e.json) |

The previous review is in G:/dev-slm-audit5d/runs/check/REVIEW.md. Ten regression cases failed before the repair. The first build in runs/corpus_5e_candidate (manifest 13f349b434ca1e4755365ed2b63f1bfb40b30a3540009af1111991e527e09c12) is superseded. Its new audit caught an additional discrimination shortcut. At levels 0 and 1 the first retrieved label solved 64/64 families. Three new paired-question regression cases failed on that build and passed after correction. Only development_review.py changed within the pinned package after that build. All 56 release files except the plan and manifest were copied by verified digest into a fresh directory. Both new identities were frozen again. Review only the directory in the table.

## What changed

1. **False promotion.** Inverse probes now vary the requested direction and include a competing path. Analogy probes ask for each participant across active and passive descriptions with a third site. Lending cases vary both voices and the requested person. Training changes order, viewpoint, role and wording. The 5D review and the new fixed-schedule position check each used the corresponding grammar. The new first-candidate rule scored 1,120/2,238 inverse and 1,239/2,489 analogy outcomes, down from 2,238/2,238 and 2,489/2,489. Stretch-only scores were 63/142 and 63/129. For discrimination, both owners appear in each question. Changing first to second keeps the actual ranked records identical while changing the target.
2. **Conventions.** Each multi-movement workshop now has four distinct symbol mappings and 8, 6 or 4 demonstrations. The development promotion doses remain 8, 4 and 2. Both outcomes are scored. Counterfactuals permute demonstration labels while preserving the distance sequence and requested symbols. When the symbols differ, changing the second assignment leaves the first movement unchanged. Equality and recency alone previously solved 3,024/3,024. For four mappings, if the first value is absent from the last two, the diagnostic takes the first eligible recent distance. The rule solved 1,527/3,024 (50.5%), including 785/785 true repeats and 742/2,239 different-symbol attempts. Always choosing a different recent distance solved 742/3,024. Last-demonstration guesses scored 720/3,024 on the first movement and 776/3,024 on the second. The audit keeps 4,143 elementary examples separate. Four choices motivate a repeat band of 20–30%, a 55% ceiling for the equality heuristic and 40% for different-symbol attempts. This changes the two-choice repeat criterion.
3. **Missing coverage.** Advanced naming includes alias-only edits with an obsolete local value, an active replacement and a competitor. Context uses joint goal and installation changes and manual edits in place of duplicated requests. Local histories no longer announce which book has a missing or conflicting entry. Retired tags vary, with prior local exposure. Public examples, solver checks and breakouts follow below.
4. **Recovery.** Each commit extends an in-memory SHA-256 chain over the event and attached review and phase artifacts. Before publishing a checkpoint the code verifies the history against that chain, the previous committed prefix and the physical count of 32,768 per update. The synthetic regression saves at 31, changes event 50 before checkpoint 100, rejects both position and loss tampering, protects the earlier pointer, then restores and resumes the clean state. Prior corruption and uncommitted tail checks remain. This tests integrity against accidental changes. A local chain does not establish trust in a maliciously replaced checkpoint.

## Curriculum audit

The audit uses metric version 5e.1. Historical scores cover different questions. Each skill and level has 64 fresh families, each tested with the same names in both phrasings. A complete instance requires all constituent requests to pass. The evidence reader and five controls see public text through the same bounded retrieval and free-response parser. The generic controls use first word, last word, frequency or abstention. The fifth uses skill-specific cues. No model or answer key is passed to these responders.

**Development results** — 28,928 requests, with complete support on 18,560/18,560 requiring records. The largest prompt, registers and answer allowance used 178 of 1,024 IDs. No duplicate visible request within a family and wording, no unparsed control and no reference failure. The reference solved 64/64 complete families in each of 78 cells. The strongest shortcut count per 64 families is shown for each level. Counts were the same for both wordings. Perspective level zero is the residual to investigate, with 13/64 against promotion requirements of 52 and 45. The separate 20% alarm belongs to the primary development battery.

| Skill | Progression across levels 0 / 1 / 2 | Requests including both phrasings | Best shortcut per level |
|---|---|---|---|
| 0 · Symbols | Echo / delay / interference | 256 / 256 / 256 | 0 / 0 / 0 |
| 1 · Discrimination | Two owners / five / correction | 512 / 512 / 768 | 0 / 0 / 0 |
| 2 · Naming | Single / competing / alias and replacement | 512 / 1,024 / 1,280 | 0 / 0 / 0 |
| 3 · Observable | Compare / order three / incompatible scales | 512 / 640 / 768 | 0 / 0 / 0 |
| 4 · Arbitrary | One cue / two / reversal | 512 / 640 / 640 | 0 / 0 / 0 |
| 5 · Inverse | Time / add rank / add spatial direction | 512 / 1,024 / 1,536 | 0 / 0 / 0 |
| 6 · Composition | Two links / three / unresolved fork | 896 / 896 / 1,024 | 0 / 0 / 0 |
| 7 · Function | Paired / opposition and uncertainty / revaluation and magnitude | 896 / 1,024 / 1,280 | 0 / 0 / 0 |
| 8 · Context | Goal / joint changes / new rule | 512 / 640 / 1,024 | 0 / 0 / 0 |
| 9 · Network | Ownership / aliases / interference and revision | 512 / 768 / 896 | 0 / 0 / 0 |
| 10 · Analogy | Roles / loan reversal / competing transaction | 512 / 1,024 / 1,024 | 0 / 0 / 0 |
| 11 · Perspective | Observer / location shift / hidden movement | 768 / 1,024 / 1,280 | 13 / 0 / 0 |
| 12 · Acquisition | Eight / four / two examples | 256 / 256 / 256 | 0 / 0 / 0 |

In the training namespace, each of the 39 combinations has 64 matched interventions, 32 per layout. The 2,496 pairs add zero training positions. The test checks changed observed outcomes, collated labels and identical local histories for book-dependent edits. A separate transfer matrix checks 312 renderings plus 1,338 distinct adaptive template combinations. See runs/review/matrix.json for examples and the source and dependency registry. These designed cases supplement real production counts. The no-feedback archive stays at level zero in the controller. It cannot establish how often the live learner will reach the upper levels.

The seven metadata schedules cover no feedback, misses, passes, alternating results, a stalled skill, regression and provisional reviews. Each preserves quotas, memory intervals and 3,076 stretch windows. At cursors 47, 99, 304, 305, 2,442 and 2,443 the next 100 plans match after restart, with one remaining plan at 3,051. No feedback delivers 34,102 prerequisite windows versus 17,246 on universal passes. All 13 skills reach the cap in the latter scenario. The audit also perturbs each of 129 selected review results individually. See the aggregate record for delivered buckets, exposure and dose changes.

## Release evidence

The fixed archive has 97,664 windows, 73,248 causal and 24,416 prefix, with 52,251 memory opportunities. It charges 96,341,051 content IDs, 390,656 registers and 3,276,229 padding positions for **100,007,936** total. Heads 1–4 score 94,021,531 / 93,754,648 / 93,487,765 / 93,220,882 targets. The 193,635 independent segments add 20,048,084 tensor positions at width eight and 19,238,561 at four. Of the individual windows 1,676 exceed 15% padding. No whole microbatch does.

* All 64,459 training and 1,318 validation workshops were built. Zero rejected or retried rows and 35 in-place label redraws. All 18,260 designated dependent primary events had matched interventions and complete evidence. All 27,270 dependent events had support at the scored position.
* First action support was 7,444/7,444. Of these, 1,122 required one link, 3,159 two and 3,163 three. Across the 7,444 balanced pairs the prior-outcome rule solved 7,444/14,888 attempts and zero complete pairs. Across both memory modes 14,462/17,465 later attempts used independent mappings. There were 3,003 deliberate repeats.
* Of 2,803 scheduled memory naming opportunities, 2,645 had an answerable naming event, 2,253 required the book and 1,845 of those had multiple IDs. All 2,253 had a legal copy and zero had a prior complete mention. On the all-pass schedule the alias audit covered 571 causal and 115 prefix rows. The production check found ten distinct retired labels in 677 revision cases with prior exposure, up from one. All 1,453 missing or conflicting cases were checked against supported alternatives with matching histories, including 177 conflicts. Higher context levels had zero repeated public trials within each family and wording, down from 256 repeats per level. Reordering records remains an intentional comparison.
* The split scan counted 186,315 unique normalized records and the same count of unique ID sequences, 1,922,459 validation span hashes and no automated flags. Reused natural source files, indices and replay assets are pinned to 5D. The forward schedule retains 363 training records, ten reserved, 69–70 exposures each, 25,194 instances and 1,989,576 content IDs from 28,616 distinct-record IDs. Repetition and semantic near copies remain review topics.

### Ordinary validation

An additional local reconciliation (runs/review/split.json) matched all 106,864 indexed records by provider, dataset, row, raw digest, clean digest and split to the original curated pool. No family crossed partitions. The historical cache is supporting evidence outside the manifest. The document index has the same digest as in corpus_v1. The reservation uses whole groups before packing. The table shows rounding against the ceiling of 2% by record. The fixed training quotas then select a subset of eligible rows. Nine reserved SODA rows are absent from the packed index and none was reassigned to training.

| Provider | Curated records | Ceiling of 2% | Reserved before packing | Indexed validation | Indexed training |
|---|---:|---:|---:|---:|---:|
| Wiki | 38,840 | 777 | 785 | 785 | 38,055 |
| Simple | 41,234 | 825 | 825 | 825 | 25,422 |
| Tiny | 27,525 | 551 | 551 | 551 | 17,329 |
| Task | 7,922 | 159 | 160 | 160 | 3,881 |
| SODA | 28,491 | 570 | 570 | 561 | 19,295 |

The extra check in runs/review/retokenized.json verified 16 upstream files against their local release catalogs, all 31,105,598 indexed IDs against the pinned tokenizer and all 373 replay records. All 103,982 indexed training documents were used, and none of the 2,882 indexed validation documents was drawn. The minimum repeated-chain gap by the loader's convention was 50,177 positions. The 2% running cap held. These checks cover the indexed text and local hashes. They do not re-derive every original cleaning transform or supply an independent rights decision.

## Engineering evidence and limits

* The bounded pilot inspection returned 97,664 slots and zero updates. The output root was absent afterward. The full loader checked the candidate. An authorization grant was neither supplied nor inferred.
* The development battery found support in 2,048/2,048 decisions across 512 worlds. Each of its five existing shortcuts solved zero complete worlds. In additional isolated controller simulations with prerequisites pre-satisfied, the public evidence reader advanced on the first two scheduled reviews of discrimination (100, 200), inverse (305, 500), analogy (305, 763) and perspective (305, 763). The corresponding shortcuts scored zero on both forms and reviews for the first three. The perspective shortcut scored 12/64 and 10/64. All four went to prerequisite practice on the second miss.
* A fixture exported a synthetic EMA shadow with zero steps and zero tokens. The full reader reproduced continuation scoring, generation and copy behavior with no book, a visible passage and retrieved duplicate origins. Four real replay-tail interventions covered both layouts and widths with matching unaffected logits, masks, labels and pointer origins. This is a sampled isolation check. It does not separately instrument every internal hidden state.
* On the RTX 3080, eight-loop BF16 fixture forwards and disposable backwards passed at widths four and eight. Minimum reported headroom was 8,295,799,808 bytes before any optimizer state allocation. The separate frozen real-input check recorded 24 finite loss rows, 0.080–1.128 seconds and 108.3–499.6 MiB peak allocation. The 20 paired contrastive checks had maximum absolute loss-delta error below 0.000003. Eligible batches were 737/12,208 at width eight and 578/24,416 at four. These are sparse, intentional single-record positives.
* Plan for evaluation time. Level-zero rotation projects 69,376 trials. Universal passes project 84,992 fresh, 24,512 baseline and 125,888 retention trials. Add 28,480 phase trials and up to 119,680 candidate scores. The readiness smoke measured 1.08 seconds per trial while other audits ran. The resulting CPU projections of 29.4 and 79.2 hours are illustrative, sensitive to load and exclude separate ranking costs. Measure isolated performance before using them to schedule a pilot.
* Ruff and npm test passed. Focused CPU passed 103 with two deselected. Broader CPU passed 320 with 16 deselected and two excluded modules. GPU passed two with 35 deselected. These suites overlap. Tests use synthetic fixtures and development data. No protected evaluation, sealed examples, update, training run or checkpoint mutation occurred.

## Decision

| Gate | Verdict | Scope |
|---|---|---|
| G1 · Budget and isolation | blocked | Counts, grouping, file and automated collision checks pass. Independent provenance, rights and semantic review remain open. |
| G2 · Consequential action | pass | All fixed-schedule required events supported at prediction. |
| G3 · Naming | pass | No prior complete mentions in required cases. Legal action on every one. |
| G4 · Matched edits | pass | Declared interventions, controls, ambiguity and conflict checks passed. |
| G5 · Shortcuts | pass | Registered paired remapping and development alarms pass. Other heuristics remain possible. |
| G6 · Coverage | pass | Fixed schedule, 39 designed lesson and review combinations and adaptive samples. |
| G7 · Adaptation | pass | Seven complete metadata simulations, promotion and recovery fixtures. |
| G8 · Reproducibility | pass | Local repeatability, pinned bytes, frozen export and synthetic restart only. Integration and independent pinning are pending. |

**Ready for independent technical review.** Keep real data acceptance and owner authorization blocked. Optimizer capacity, trained restart equivalence, actual learning, completed EMA and empirical retention remain unverified. Preserve the architecture, seed, tokenizer, loss, optimizer, quotas and budget. After acceptance and integration, only the owner may decide whether to authorize a bounded pilot. The previously proposed first boundary remains updates 1–31. This packet grants zero updates.

The final identity check verified all 57 release files, 94 Python files and 29 local JSON artifacts. All 28 source, index and replay files match the preserved parent. Both exhaustive replays agreed with the superseded build after excluding only release identifiers. Width four checked 24,416 batches and 84,948 scored events. Width eight checked 12,208 batches. Local decision SHA-256 is 8ec6f8dec18044a506f90bfa71fe6d8967d2034b536bc5f8f00290b172eb9a55.

## Reproduction and independent review

Use the pinned implementation in a clean worktree with the same files and a new output directory. The commands below identify the local artifacts. Choose fresh names for a repeat. Never overwrite either build or supply an approval digest generated by the author. The first build and overlap checks were run before the discrimination correction. A direct build on the final code can use the review directory from the outset. The feedback files reuse the seven complete schedules, since the simulated review inputs and controller were unchanged. The second matrix run checks the frozen candidate itself.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
& $py -B -u -m dev_slm.data.phase5b G:/dev-slm-5d/runs/corpus_5d_candidate runs/corpus_5e_candidate
& $py -B -u -m dev_slm.data.overlap runs/corpus_5e_candidate
& $py -B -u -m dev_slm.train.scenarios runs/check/feedback
& $py -B -u -m dev_slm.train.lessons5b G:/dev-slm-5d/runs/corpus_5d_candidate runs/check/matrix.json
& $py -B -u -m dev_slm.data.freeze runs/corpus_5e_candidate runs/check

# The verified copy omitted the superseded plan and manifest.
& $py -B -m dev_slm.train.development plan --config configs/unified_2m_pilot.json --out runs/review/plan
& $py -B -u -m dev_slm.data.freeze runs/corpus_5e_review runs/review
& $py -B -u -m dev_slm.train.lessons5b runs/corpus_5e_review runs/review/matrix-final.json
& $py -B -u -m dev_slm.train.live5b runs/corpus_5e_review runs/review --workers 4
& $py -B -u -m dev_slm.data.scorecard G:/dev-slm-5d/runs/corpus_5d_candidate runs/corpus_5e_review runs/review/scorecard.json
& $py -B -u -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --assets G:/dev-slm --index runs/corpus_5e_review --out runs/review/readiness
& $py -B -u -m dev_slm.train.frozen5b runs/corpus_5e_review G:/dev-slm runs/review/frozen.json
& $py -B -u -m dev_slm.train.pilot inspect --index runs/corpus_5e_review --root runs/no_launch --assets G:/dev-slm --size 4
& $py -B -u tests/diagnostic5d.py runs/corpus_5e_review runs/review/controls.json
& $py -B -u tests/audit5d.py runs/corpus_5e_review runs/review/teaching.json
& $py -B -u runs/review/live4.py
& $py -B -u runs/review/positions.py
& $py -B -u runs/review/promotion.py
& $py -B -u runs/review/retokenize.py
& $py -B -u runs/review/split.py
& $py -B -u runs/review/check_pins.py
& $py -B -u -m dev_slm.train.refinement runs/corpus_5e_review runs/review G:/dev-slm-5d/runs/corpus_5d_candidate
& $py -B -m ruff check .
& $py -B -m pytest tests/test_phase5e.py tests/test_phase5d.py tests/test_phase5c.py tests/test_phase5b.py tests/test_signal5b.py tests/test_pilot5b.py tests/test_corpus.py tests/test_development_integration.py tests/test_development_worlds.py tests/test_external_library.py tests/test_unified_2m.py -m 'not gpu'
& $py -B -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu
& $py -B -m pytest --ignore=tests/test_train.py --ignore=tests/test_teach_adapt.py -m 'not gpu' -k 'not live_entailment_lab and not full_checkpoint_eval_smoke_with_capped_items and not test_train_loop and not upgrade_training_cache_and_reload and not tier1_depth_extrapolation_r4_to_r12_and_bptt_grads and not matches_live_benchmark'
npm test
& $py -B -u runs/review/verify.py
```

The supplemental scripts in runs/review are local and ignored. The final verify.py check compares the two existing runs and the saved test logs (focus.log, broad.log and gpu.log). It is specific to this handoff. The main lesson and control programs are tracked under tests. The change to the old convention tests preserves checks on both movements while requiring four mappings. The broader CPU selection deliberately excludes training and external harness paths. The npm scaffold defines only test. No typecheck or build script is available.

1. Check out the implementation above, compare every manifest entry and all 94 package files against Git, and verify the plan file, config and checkpoint digests independently. The aggregate report contains SHA-256 values relative to runs/review. A new timing run will naturally produce different report hashes.
2. Inspect samples.md, matrix.json, scorecard.json, the source catalog and replay provenance. Check raw rights and transforms, the whole-group validation rounding, independent semantic near copies, reserved namespaces and recurrence risk. Review conflict cases and try new position, order and retrieval baselines on development only.
3. Inspect readiness/readiness.md and the individual results in readiness/readiness.json. Repeat the frozen and synthetic checks in isolation if using the timings for capacity planning. Confirm the same release, environment and protocol after integration. A changed package or config requires fresh proofs.
4. An independent reviewer decides whether to accept the release. Keep any reviewed ledger digest outside the mutable release and verify through the real loader. Only the owner can authorize an update range separately. No start or confirmation command is part of this handoff.
