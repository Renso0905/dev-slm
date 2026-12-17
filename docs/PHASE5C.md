# Phase 5C • Unified 2M learning signal

17 December 2026 · [Issue 46](https://github.com/Renso0905/dev-slm/issues/46) · Candidate for independent review

The fixed schedule now contains 6,322 answerable two- or three-link action windows with memory enabled. The previous version had 342. Training has not begun. This is a test of the examples, the sampler and the frozen model interface. Acquisition, transfer, sustained optimizer capacity and numerical recovery after an update remain unverified.

Implementation `1ae75990c1c707bb90caae55f3f903ae102c2b06` on `task/46-phase5c` is based on the unmerged [Phase 5B](PHASE5B.md) handoff `13b7839`. The isolated worktree is `G:/dev-slm-5c`. The original worktrees, source blobs and initial checkpoint were left in place. No external weights, benchmark evaluation, sealed worlds, approval ledger or owner grant were used.

## What changed

### 1. Make the intermediate fact necessary

The action renderer draws the installation, intermediate conversion and response rule from independent streams. The mapping for each second device is fresh. In three-link cases the conversion can be reversed independently for either device. Both alternatives in each rule are printed, and their presentation order is shuffled. The local story identifies which device and tag were used. The outcome is an observed indicator color. No query receives the expected color.

A simple example illustrates why the distinction matters. In window 86, the yellow tag at the south station is glass. The south table maps glass to cool, and the manual maps cool to red. Reversing the manual changes the observation to blue while the local wording remains identical. A direct lookup by tag alone sees the material. It still needs the other records to predict the light.

The generator and packed-source checks counted 18,260 matched first decisions, all supported at the first differing token, including 1,514 shared onsets. In 7,444 answerable memory actions it also changed the second installation, tested 12,644 independent manual edits and 6,326 intermediate edits. Each relevant intervention changed the specified device and preserved the other device for the manual and bridge tests. The repeated-outcome rule got one of each pair correct, 7,444/14,888 and zero complete pairs. A separate parser reads the active records and follows the chain without using the simulator's predicted color. A missing link gets a clarification. Missing and local cases remain outside the supported-action numerator.

The ten cells below describe the fixed schedule. Link counts use answerable memory action windows. The final two columns count both memory modes and exclude missing observations.

| Phase | Layout | One link | Two links | Three links | Book names / names | Three-link routes | Two-operator episodes |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Causal | 71 | 85 | 24 | 46/54 | 67 | 227 |
| 1 | Prefix | 29 | 33 | 11 | 40/44 | 36 | 81 |
| 2 | Causal | 140 | 286 | 123 | 111/135 | 124 | 357 |
| 2 | Prefix | 42 | 103 | 45 | 95/121 | 47 | 112 |
| 3 | Causal | 241 | 635 | 453 | 260/306 | 294 | 566 |
| 3 | Prefix | 77 | 202 | 171 | 246/291 | 104 | 171 |
| 4 | Causal | 197 | 702 | 769 | 379/457 | 349 | 566 |
| 4 | Prefix | 56 | 230 | 259 | 309/363 | 101 | 173 |
| 5 | Causal | 198 | 654 | 991 | 431/483 | 326 | 583 |
| 5 | Prefix | 71 | 229 | 317 | 336/391 | 117 | 188 |

In all, 7,912 slots were allocated to memory actions. Of these, 468 were missing-evidence controls. All 7,444 answerable first outcomes were scored with the necessary records in the current pool. The two- and three-link share rises from 153/253 in phase one to 2,191/2,460 in phase five. Skill 6 also has independently reversible downstream signs. Its 1,565 answerable three-link routes include local practice.

The separate published-record reader reproduced 14,888/14,888 physical readings. The lexical shortcut selects the record with the greatest overlap with the station and tag and emits its first color. It answered all 1,122 direct cases correctly and abstained on all 6,322 multi-link cases. With misses charged for abstention, accuracy fell from 6,640/6,982 (95.1%) to 1,122/7,444 (15.1%). Filling each abstention with red produced 4,335/7,444 (58.2%). Choosing the first color in the correct station's manual scored 3,146/6,322 (49.8%) on multi-link cases. Independently changing downstream route signs changed the result in all 2,532 intervention checks. None of these numbers measures a trained model.

### 2. Increase eligible contrastive exposure

The schedule favors simple naming in prefix naming slots that have memory. The public prefix names the item and location. The collator requires a single visible first-version tag in that row's scope, a matching public cue and at least one distinct negative. It rejects a competing record with the same title and a duplicate positive. The learner sees the same target with private diagnostics removed. No solver identifies a positive among several plausible sources. The original InfoNCE weight is 0.10.

The full replay checks every width-eight microbatch. At width four it collates both halves of every prefix batch containing an enabled naming slot. All other batches are ineligible by construction. The frozen diagnostic compares the first two eligible batches at each width and phase against the identical batch with only the contrastive target disabled. It includes the head-one weighting of extra segments. The absolute tolerance for the difference is 0.0001 and sequence loss must agree to 0.00001. These are conditional forward measurements at initialization. They say nothing about the effect of an optimizer update.

| Width | Phase 5B batches | Phase 5C batches | Active batches by interval | Mean added loss in 10 paired checks | Mean share of batch loss |
|---:|---:|---:|---|---:|---:|
| 8 | 12 / 12,208 | 737 / 12,208 (6.04%) | 19, 55, 164, 232, 267 | 0.14669 | 0.602% |
| 4 | 8 / 24,416 | 578 / 24,416 (2.37%) | 8, 32, 122, 189, 227 | 0.12996 | 0.541% |

Width eight yielded 737 valid positives and 5,382 negative-key comparisons. Width four yielded 578 and 2,698 respectively. Only the 2,570 potentially eligible half-batches needed additional collation at width four. The maximum absolute discrepancy from the expected weighted loss change was 0.00000276 across 20 comparisons. Smaller batches give fewer opportunities for a legitimate negative. This auxiliary signal remains intermittent, especially in the first interval. Keep its actual incidence alongside the loss.

### 3. Protect exposure without granting mastery

A deterministic draw inside the existing source schedule reserves guided examples. The controls use the pre-existing nine purpose quotas, five memory budgets and requested 40/25/20/10/5 split. The realized allocation can differ. Guided examples occupy existing windows and are tracked separately from ordinary prerequisite practice. The draw covers 82% of enabled prefix naming slots, 19% of remaining naming slots, 24% of relation slots and 36% of convention slots in expectation, excluding stretch. For action skills, expected guided exposure increases from 58% to 88%. The mixed evidence pool also allocates 10% of other eligible requests to action chains. Guided two- and three-link tasks keep visible constituent facts. The guided designation does not change the review level. All 3,076 requested stretch windows survive each simulation. The two-miss rule still governs ordinary practice. Each skill's exposure counter records the skill actually delivered.

| Feedback | Guided | Prerequisite | Stretch | Two-link actions | Three-link actions | Three-link routes | Two operators |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 20,123 | 34,102 | 3,076 | 3,159 | 3,163 | 1,565 | 3,024 |
| All misses | 20,180 | 37,822 | 3,076 | 3,140 | 3,202 | 1,567 | 3,018 |
| All passes | 18,921 | 16,507 | 3,076 | 2,912 | 3,171 | 1,962 | 4,265 |
| Alternating | 20,123 | 34,102 | 3,076 | 3,159 | 3,163 | 1,565 | 3,024 |
| Symbols stalled | 20,076 | 37,926 | 3,076 | 3,126 | 3,202 | 1,566 | 3,015 |
| Retention loss | 17,518 | 34,312 | 3,076 | 2,390 | 2,470 | 1,552 | 3,014 |
| Provisional | 20,123 | 34,102 | 3,076 | 3,159 | 3,163 | 1,565 | 3,024 |

The first three columns are selected practice categories. The other columns measure overlapping skills. Full request, delivery and fallback counts appear in `feedback/*.json`. In the no-feedback schedule the other delivered slots are 2,820 emerging and 1,407 transfer. The seven schedules are exhaustive metadata simulations with restart checks. The lesson audit rendered 1,313 distinct realized combinations plus 312 matrix examples covering all 13 skills at three levels, two representations, both layouts and both memory modes. Only the no-feedback schedule was fully rendered. The review dose, prerequisites, two-pass requirement and retention criteria remain unchanged.

### 4. Broaden the observations

The generator varies speakers, workshop settings, item and material combinations, station vocabulary, comparison and route wording, demonstration order and distance. Both actions and names have eight report forms, including first-hand accounts, short dialogue and ledger entries. Training conventions draw two terms from 16 and assign distinct step counts independently. There are no arithmetic answer keys. The model observes movements. Fresh rule systems in the developmental evaluator remain separate.

Single-ID labels use a filtered pool of ordinary words. Longer labels combine invented words selected by actual V8K length and round trip. Alternative names can share their initial subwords. A pilot build caught a collision between the token for “fin” and the beginning of “finished.” The final renderer checks both potential names against the history before it chooses an intervention. It redrew 34 label sets in place. No accepted book name appeared locally before use. All 2,253 required name actions were legal, including 1,845 multi-ID spans. There were 392 intentional local controls and 158 missing cases among 2,803 memory naming allocations.

The measured inventory grew from 532 distinct labels in 964 required book names to 1,625 in 2,253. All 35 allowed single-ID names and all 120 unordered operator pairs appeared. Two-operator episodes grew from 328 to 3,024. In a deterministic sample of the same 2,020 generated addresses, the number of distinct lowercased alphabetic words rose from 363 to 900. The fraction of distinct four-word sequences rose from 94,838/1,137,142 (8.34%) to 167,621/1,165,386 (14.38%). Invented words contribute to these counts. This is a measure of surface variety, not evidence of generalization. The templates remain finite, and the eight settings are contextual variation rather than eight new tasks.

## Readiness evidence

| Check | Status | Evidence |
|---|---|---|
| G1 · Budget and isolation | blocked | Automated checks passed. External source rights, notices, semantic overlap and replay suitability still need independent review. |
| G2 · First consequence | pass | 7,444/7,444 scored and supported. All 27,270 intended dependent observations had their active support. |
| G3 · Naming | pass | 2,253/2,645 answerable names required the book, zero prior complete mentions and 1,845/1,845 legal multi-ID copies. |
| G4 · Edits | pass | 18,260 controlled first decisions and 1,453 missing cases checked. |
| G5 · Shortcuts | pass | Prior-outcome rule 50% paired. The word-overlap rule failed on all longer chains. Separate development support 2,048/2,048 with zero of 512 complete sets for each heuristic. |
| G6 · Coverage | pass | All levels and both layouts exercised. Generated scope IDs were unique across 65,777 training and validation addresses. |
| G7 · Adaptation | pass | All seven simulations reproduced the next 100 plans at 47, 99, 304, 305, 2,442 and 2,443 and the final plan after 3,051. |
| G8 · Reproducibility | blocked | Local identity, frozen reader, synthetic recovery and repeatability checks passed. Independent pinning, integration and approval remain outstanding. |

The width-eight replay reconciled all 97,664 windows and 193,635 independent segments. The 100,007,936 charged positions comprise 96,345,854 content IDs, 390,656 registers and 3,271,426 padding positions. The four heads score 94,026,334 / 93,759,451 / 93,492,568 / 93,225,685 targets. The live loader counted 120,056,020 tensor positions. The analytic extra compute is 20,048,084 positions at width eight or 19,238,561 at width four. No aggregate batch exceeded the 15% padding warning. The 1,676 individual windows above it remain visible in the accounting.

Software, real-batch materialization and hardware checks passed. The 36-trial frozen smoke produced 36 invalid free responses from the untrained initialization, as in Phase 5B. The replica preserved the original named tensors. Disposable EMA export and full-reader loading, inactive/active evidence, deterministic scores, emitted IDs and route behavior passed. Altering one real replay tail preserved unrelated logits, labels and pointer origins at both widths and layouts. Eight-loop mixed frozen forwards on the RTX 3080 took 0.367–0.977 seconds with 381–500 MiB peak allocation under concurrent audit load. These are individual frozen measurements. The separate disposable backward checks exclude actual optimizer state. Neither is a claim about sustained pilot capacity.

The changes trade some simple and adaptive practice for guaranteed experience. The 20,123 guided slots are 32.7% of the 61,528 adaptive slots on the reference schedule. Even a struggling learner can now see a long chain. Whether that balance is productive requires observation during a separately approved run. The frozen controls establish opportunity and valid loss activations only. In particular, direct lookup remains solvable and should be reported separately from composition. Human review should look for unintended linguistic cues and unnatural combinations in the short excerpts and in complete workshops.

## Release and reproduction

| Object | SHA-256 |
|---|---|
| Parent, unified-corpus-v3 | `a94ee6569d4b335f959018b469ebc6e8162deece77318e63f5f306be986806f7` |
| Candidate `runs/corpus_5c_candidate/manifest.json`, unified-corpus-v4, workshop-3 | `348826f9f20f652e08422ac9b802ffc4259fd1e698a2976b428625796b67171e` |
| Candidate `audit/confirmation-final.json` | `9a2f238b89701fd366d4593128cd2a87cde237ecbeec0ec63cbc88a71ab74204` |
| [Inherited criteria](../configs/phase5b.json) | `e8df66677b5973761ad1fffe2a7efcf9b80b0f1665f19faf674bc8b4c99f31d7` |
| [Additional engineering thresholds](../configs/phase5c.json) | `e165b3eb924f18e658bebc0675d30208ca83cb1a6ad1b987c579eb3151a60ca5` |
| V8K tokenizer | `e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c` |
| Initial file | `218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883` |

All 57 parent inputs and 92 parent code files matched their original recorded digests. The builder checked each reused source, index and replay file before and after copying. All old training addresses retain source, cursor, memory, world, layout and retrieval seed. Each interval retains the approved allocation of 1,952 / 5,130 / 12,208 / 15,870 / 17,091 enabled rows. All 3,052 updates retain 24 causal and eight prefix windows. No model architecture, optimizer, checkpoint, loss weight, tokenizer, source quota or total budget changed.

The 64,459 training workshops and 1,318 reserved workshops were accepted without dropping or retrying a window. The 34 name redraws are separate internal candidate choices. The scan found zero normalized, token, 32-ID validation span or ≥0.8 word-trigram flags after deduplicating repeated book strings. It counted 185,784 distinct normalized and token records and 1,922,459 distinct validation span hashes. Reuse of a short phrase or the same underlying concept can escape these tests. The 363 allowed forward records still recur 69–70 times. They occupy 1,989,576 content positions. Ten records remain reserved. All 53 protected chains and the separately isolated 48-chain reporting plan remain in place.

### Commands and results

Use PowerShell in the Phase 5C checkout. These are the successful command paths. Use fresh output directories when rebuilding. Earlier modules kept their existing names to avoid duplicating a loader, trainer or audit. The local handoff also contains `examples.md` and its excerpt script. Only generated aggregates go into source control. The final evidence is in `runs/check/`. Superseded logs are in `runs/draft_checks/`. The earlier partial builds `runs/corpus_5c` and `runs/corpus_5c_review` were interrupted after a label collision and an exposure shortfall were identified. Neither has a candidate manifest. The evidence-source schedule was corrected before the complete run. The 65% multi-link minimum and all inherited acceptance criteria were retained.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
New-Item -ItemType Directory -Path runs/check
& $py -B -u -m dev_slm.train.scenarios runs/check/feedback
& $py -B -u -m dev_slm.train.lessons5b G:/dev-slm-5b/runs/corpus_5b runs/check/matrix.json
& $py -B -u -m dev_slm.data.phase5b G:/dev-slm-5b/runs/corpus_5b runs/corpus_5c_candidate
& $py -B -u -m dev_slm.data.overlap runs/corpus_5c_candidate
& $py -B -u -m dev_slm.data.freeze runs/corpus_5c_candidate runs/check
& $py -B -u -m dev_slm.train.development plan --config configs/unified_2m_pilot.json --out runs/check/plan
& $py -B -u -m dev_slm.data.scorecard G:/dev-slm-5b/runs/corpus_5b runs/corpus_5c_candidate runs/check/scorecard.json
& $py -B -u -m dev_slm.train.pilot inspect --index runs/corpus_5c_candidate --root runs/no_launch --assets G:/dev-slm --size 4
& $py -B -u -m dev_slm.train.live5b runs/corpus_5c_candidate runs/check --workers 6
& $py -B -u -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --assets G:/dev-slm --index runs/corpus_5c_candidate --out runs/check/readiness
& $py -B -u -m dev_slm.train.frozen5b runs/corpus_5c_candidate G:/dev-slm runs/check/frozen.json
& $py -B -u -m dev_slm.train.refinement runs/corpus_5c_candidate runs/check G:/dev-slm-5b/runs/corpus_5b
& $py -B -m pytest tests/test_phase5c.py tests/test_phase5b.py tests/test_signal5b.py tests/test_pilot5b.py tests/test_corpus.py tests/test_development_integration.py tests/test_development_worlds.py tests/test_external_library.py tests/test_unified_2m.py -m 'not gpu'
& $py -B -m pytest --ignore=tests/test_train.py --ignore=tests/test_teach_adapt.py -m 'not gpu' -k 'not live_entailment_lab and not full_checkpoint_eval_smoke_with_capped_items and not test_train_loop and not upgrade_training_cache_and_reload and not tier1_depth_extrapolation_r4_to_r12_and_bptt_grads and not matches_live_benchmark'
& $py -B -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu
& $py -B -m ruff check .
npm test
```

The first four Phase 5C regression tests failed against the parent. The final focused suite passed 80 tests with two deselected. The broader non-GPU selection passed 297 with 16 deselected and two excluded modules. The exclusions avoid optimizer dispatch, adaptation and live benchmark evaluation. The CUDA selection passed two with 35 deselected. These counts overlap. Ruff and npm test passed. The sole npm script is a scaffold check. No build or typecheck script exists. The inspection entry point materialized 32,768 positions at width four and returned zero updates without creating the run root.

### For the independent reviewer

1. Check out the implementation and compare the manifest, code, protocol and criteria with the digests above. The local author pins in `runs/check/pins.json` do not constitute independent approval. Repin after any material change. The local `runs/check/decision.json` and the tracked [aggregate report](../reports/unified_2m_phase5c.json) contain hashes for the reports.
2. Inspect `runs/check/examples.md` for the eight short examples with public records and controlled edits, and `samples.md` for published-source samples. Inspect the actual source notices, row and document hashes, split membership, replay allowlist, short recurring templates, grammar quality, semantic overlap and the protected evaluation reservations. Review the phase and exposure breakdowns before deciding whether the balance suits this pilot.
3. Keep review and authorization separate. Only an independent reviewer supplies the schema-bound release ledger and communicates its digest outside the release. Recheck it with the same readiness loader and `--approval-sha256`. Integration and a clean owner-pinned revision are still required for the live pilot. The next possible owner decision would cover updates 1–31 only. Leave the 512 MiB headroom check, measured optimizer state, trained recovery and learning outcomes open. No duplicate step, confirmation or external evaluation is authorized.
