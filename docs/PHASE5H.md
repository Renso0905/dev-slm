# Unified 2M · Phase 5H implementation and review packet

17 December 2026 · Issue [46](https://github.com/Renso0905/dev-slm/issues/46) · **Hold Phase 6 for independent review**

The three reproduced failures now have passing development or synthetic checks. I recommend independent technical and source review of this exact candidate. I have issued no approval. There were zero project optimizer steps, no live update calls, no training run, no sealed worlds or reservations, no external benchmark scoring, and no owner grant. The isolation exception during preliminary verification is described below.

## Candidate and scope

| Item | Identity |
|---|---|
| Local branch | `G:/dev-slm-5h` · `task/46-phase5h` |
| Implementation | `55585184fae3c791ce711a0de643e2e9d79dbcc0` |
| Reviewed parent | `02ed6b6e7320064794423cbabfbeda60e9f7e4b4` · [5G handoff](PHASE5G.md) |
| 5G manifest | `27875d145cc1ac72949bc9306d6f2627246a95ab19e2acb9b8003df493468986` |
| 5H candidate | `G:/dev-slm-5h/runs/corpus_5h_final` · unified-corpus-v9 · workshop-8 |
| 5H manifest SHA-256 | `e5063cfcf811c284c6c11fa0ec1eff78849c4e13f33e59a0b982be65c2d61c52` |
| Evaluation protocol SHA-256 | `050b12f35304741c82a96da2d8567ee830b41c29b058399742e464e16180f09b` · metric 5h.1 |
| Tokenizer SHA-256 | `e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c` |
| Seed-1701 initial file SHA-256 | `218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883` |
| Evidence | [Compact report](../reports/unified_2m_phase5h.json) · full local proofs under `runs/check_h` |
| Local decision JSON SHA-256 | `0cd11d027e363d697b15dedb91dcc76c1744d750a1c73fac0d0e8f81b7a7d612` · 56 supporting JSON hashes |

The remote main branch was at `9e06b3266ebc7204e41e0b40f22c1b5bf5d8b540`, an ancestor of the submitted 5G work. The separate 5H worktree includes that unmerged dependency. Both earlier worktrees were left in place. No push, pull request or merge was made. The architecture, optimizer partition and hyperparameters, objective, tokenizer, initialization, charge convention and pilot configuration are unchanged. Model capacity remains 1,968,936 inference parameters and 2,083,624 including training heads. The package hash binds the plan. Recheck identities after integration.

**Isolation exception.** I initially reused the 5G test exclusions. They omit benchmark evaluations but miss two indirect dependencies. The default leakage filter loaded installed relation definitions. A legacy test helper also constructed external suite items to extract words for exclusion. This went beyond the instruction to avoid external benchmark use. I stopped the preliminary broad run and the outstanding checks, changed world and library filters to the repository's static 53-chain snapshot, blocked external imports in new Python processes, rebuilt from the pinned parent and repeated verification. No model was evaluated against those items, and no suite outputs were ingested into the candidate. The preliminary candidate in `runs/corpus_5h` is superseded. All 56 non-plan files, including every generated shard, match it byte for byte. All scripted mastery results also match. Only the plan changed within the file list. The preliminary materials in `runs/check` remain for audit. Review this incident as part of G1.

## Recovery

I reproduced the 5G examples before changing production code. All 17 initial 5H tests failed on that baseline. The live-format fixture uses fixed initial replicas, sentinel reductions and synthetic history. It takes no optimizer steps.

| Fault injected at synthetic cursor 31 | 5G latest | 5H latest |
|---|---:|---:|
| Intact, 930,000 first-head targets and best loss 7.5 | 31 | 31 |
| Reset first head to zero | 31 | 0 |
| Reset best loss to zero | 31 | 0 |
| Change a finite parameter after fingerprinting | 31 | 0 |

* [Runtime](../dev_slm/train/development_runtime.py) and [journal](../dev_slm/train/telemetry.py) now commit four batch target increments, nine source increments and the full counter digest at every cursor. The first-head increment must equal the source sum. Replaying the prefix checks logged totals, scheduled validation fields, positive finite losses and the running best. A stop between metric events has its own record. The [launcher](../dev_slm/train/pilot.py) also fences changes to its in-memory counters.
* The writer checks actual named tensors against expected weights, checks the staged file again and publishes the immutable object and pointer only after validation. Recovery recomputes the serialized named digest before touching the replica, requiring agreement with the stored hash and committed counters. Prior controller, optimizer, EMA and journal checks remain.
* [Regression tests](../tests/test_phase5h.py) cover each head independently, redistribution at constant source sum, zero and plausible incorrect best loss, other counter changes, finite weight changes and a changed hash. Save failures preserve the previous pointer. Rehashed load failures preserve a deliberately different live replica. A clean cursor-33 restart then succeeds. The 5G live-format test gained the new required journal fields while retaining its schedule and active-slot assertions.
* [Synthetic full rehearsal](../tests/rehearsal5h.py) reconstructed all target counts from the actual row lengths. It compared state and counters after 44 restorations, covering all 36 scheduled nonzero save points and eight additional stops, including 1, 27, 33, 99, 306, 2,442, 2,443 and 3,051. Validation values, optimizer progress and EMA history are artificial. The older missing-slot, decay, grade, invalid-moment, nonfinite-EMA and altered-event challenges also failed safely.

The approved launch path still requires a pinned pointer and trusted local pickle files. This checks consistency at publication and restoration. A malicious replacement of trust anchors and numerical equivalence after real training are outside this proof.

## Retrieval and mastery

The previous primary test could award a perfect result to a reader that never saw the question. I reproduced 512/512 such completions. The [new primary](../dev_slm/eval/world_probes.py) keeps the four operating trials with normal search. It adds eight supplied trials per world, crossing the two goals with a base book or an edit to one of binding, property or rule. Every pair uses the same six ordered records. The model sees neither an answer key nor a relevance marker. Each relevant position switches once in a pair. The [scorecard](../dev_slm/eval/transfer_metrics.py) requires all twelve actions for the primary macro rate, worst domain and paired bootstrap, and reports operational and fixed-order completion separately. Keep the four-trial operational denominator distinct from the twelve-trial joint denominator. Historical 5G scores are not directly comparable to 5h.1.

| Development reader | Normal actions / 2,048 | Supplied actions / 4,096 | Normal worlds / 512 | Joint worlds / 512 |
|---|---:|---:|---:|---:|
| First-ranked manual, no question | 2,048 | 2,048 | 512 | 0 |
| Public evidence solver | 2,048 | 4,096 | 512 | 512 |

All 6,144 decisions had complete support. Each domain had 128 worlds and 64 originals per side. The separate normal-search alarm remained clear for all five registered shortcuts. The new evidence check compared actual packed IDs, record identities, offsets and versions for 2,048 goal switches. The largest ordinary six-record book used 62 of 96 source IDs. The [reference and omission script](../tests/goal5h.py) used the free-response parser. It supplied no question to the omitted reader. Paired resampling uses 10,000 whole-world draws within domains.

### Audit of every skill

Counts are individual requests over 64 independent development families per cell and two phrasings of each family. Mastery uses all trials of a family. Every reference result was 64/64 in all 78 cells by wording. Every registered blind or targeted shortcut scored 0/64 complete families in the cells where it was exercised. Both layouts apply to the training examples. The review uses a single frozen reader with two question forms.

| Skill | L0 | L1 | L2 | What the audit challenged |
|---|---:|---:|---:|---|
| Symbols | 512 | 512 | 512 | Both requested owners, common-prefix codes and exchanged assignments, lengths 1–12 |
| Discrimination | 512 | 512 | 768 | Shared ranking, swapped owners, two or five records and later ownership |
| Naming | 1,024 | 1,536 | 2,048 | Both directions, both stones, direct ownership, retired records and aliases |
| Observable | 512 | 640 | 1,664 | More/fewer, median, same-unit winners, unit mismatch and conflicting reports |
| Arbitrary | 1,024 | 1,152 | 1,152 | Both winners and losers, lighter/heavier, colors and a meaning exchange |
| Inverse | 1,024 | 2,048 | 3,072 | Both directions and both disconnected anchors in time, rank and space |
| Composition | 2,432 | 2,432 | 2,944 | Both anchors over fixed paths, rewired links, missing bridges, forks and conflicts |
| Function | 1,792 | 1,920 | 2,432 | Fixed evidence for changed signals and payoffs, path selection, reversal counts and magnitude |
| Context | 1,536 | 1,664 | 2,048 | Joint primary criterion plus level-specific goal, binding and manual edits |
| Network | 1,024 | 1,536 | 2,048 | Both doors, independent key and carrier swaps, alias cycles and competing active revisions |
| Analogy | 768 | 1,280 | 1,280 | Both people, altered voice, different requested sites and later irrelevant transactions |
| Perspective | 2,048 | 2,304 | 2,816 | Both bins, independent case links, switched class ability, time and observer access |
| Acquisition | 256 | 256 | 256 | Both noncommuting orders at 8/4/2 examples plus separate changed-demonstration twins |

The [audit](../tests/diagnostic5d.py) checked 55,296 requests versus 38,016 previously. All 38,784 book-based requests had support, up from 25,344. Maximum context with registers and answer allowance was 178/1,024. There were 2,816 unknown responses in 1,664 groups that also had resolved cases. Per family and form the audit required a changed answer at identical context and packed evidence when only the question changed. It also required a changed answer at a fixed question when evidence changed. Acquisition used 768 additional demonstration twins for that second check, excluded from fresh denominators. These are necessary-information checks for deterministic public readers. They do not rule out every heuristic or demonstrate learning.

For Context, Network and Perspective the packed contrasts covered 512 pairs per skill and level, including both forms. The goal-, room- and bin-omitting readers previously passed 64/64 and advanced at 305 and 763 with prerequisites satisfied. Each now scored zero at both reviews and entered prerequisite practice. New starting-anchor and target-site controls also failed. The [scheduled replays](../tests/promotions5h.py) checked 55 controller paths across 21 skill-level cells with two eligible reviews each, including capped maintenance. They use real scheduled fresh addresses and synthetic perfect baselines to isolate promotion decisions. The retention simulation below tests measurement noise separately.

## Retention proposal for the research owner

The 5G controller took the largest decline across all mastered skill-level baselines. With two independent 64-family samples at 95% true success, the exact probability of an apparent decline above five points is 7.56% per comparison. Thirteen independent comparisons give 64.0% odds of at least one flag. A single flag resets the pass streak for every selected skill.

The candidate retains that global decision and the five-percentage-point limit. It changes how the decline is measured.

1. At an eligible promotion, establish a separate 1,024-family baseline at the mastered level. Keep it fixed. Avoid collecting a second baseline for a level already represented.
2. At every subsequent review, screen each mastered level on 64 fresh development families. If its decline exceeds five points, evaluate 960 more from a separate deterministic stream and pool all 1,024 outcomes. Preserve both counts in the controller. Never discard a bad screen or pick the better run.
3. Apply the original global cutoff to final measurements. A missing screen or necessary expansion leaves the review provisional. A decline of exactly five points is allowed. Require two eligible passes, at least 64 fresh families, at least 80% complete sets on new names and 70% on the second phrasing, and all prerequisites. Preserve 8/4/2 acquisition doses. Missing data preserves streaks. The ordinary-language regression limit of 5% relative to the best eligible loss is separate.

The [calibration study](../tests/calibrate5h.py) used 4,096 trajectories for each constant success probability across all 35 review dates. Both phrasings share the outcome for a family. Baseline and retest sets are independent, and fresh scores follow the original 5G random stream. Six paths per setting were checked against the actual controller at each review and replayed from JSON, 840 checks. Counts below are simulated, with no trained data.

| True success | 5G reaching Acquisition L1 | 5H reaching L1 | Exact-retention sensitivity | Median skills at cap, 5G → 5H | 5H trajectories with any false veto |
|---|---:|---:|---:|---:|---:|
| 100% | 4,096 | 4,096 | 4,096 | 13 → 13 | 0 |
| 99% | 3,801 | 4,096 | 4,096 | 13 → 13 | 0 |
| 95% | 22 | 4,096 | 4,096 | 4 → 13 | 0 |
| 90% | 0 | 3,979 | 3,988 | 2 → 13 | 68 |

Among the 22 reaching L1 at 95% in 5G the median first cursor was 2,600. The 5H median was 2,500, also the first L1 promotion in the all-pass scenario. At 90% in 5H, 3,514 reached every cap. Trajectory expansion rates were 4.82% at 95% and 10.18% at 90%. These probabilities are assumptions about **complete families**. More required actions can make any given family harder to complete.

A further near-threshold sensitivity run used a separate seed and identical fresh scores for the staged and exact-retention rules. At 85% true success the two rules reached Acquisition in 1,075 and 1,113 of 4,096 trajectories respectively, both with a median of seven skills at cap. At 80% neither reached Acquisition and both had a median of one skill at cap. A learner near the pass threshold can still stall because two eligible passes and the dependency graph remain demanding. The revised retention measurement cannot guarantee progression.

### Statistical tradeoff

For each loss size, 100,000 simulated baselines at 95% were rechecked over three reviews. The paired alternative reuses 75% of latent draws and independently redraws the rest. This is a sensitivity assumption. Reusing fixed probes would also compromise fresh-set isolation. The confirm-64 alternative requires both independent screens to exceed the limit against the same 64-family baseline.

| Rule | Stable false flag, one comparison | Detect 6 pp loss once | Detect 10 pp once | Detect 10 pp within three | Mean stable retest families |
|---|---:|---:|---:|---:|---:|
| 5G | 7.542% | 53.83% | 80.60% | 96.95% | 64 |
| Confirm with another 64 | 1.413% | 34.31% | 68.00% | 90.30% | 68.8 |
| Paired 64 | 0.373% | 54.32% | 86.61% | 99.62% | 64 |
| Always 1,024 | 0 observed | 79.31% | 100.00% rounded | 100.00% observed | 1,024 |
| Proposed staged rule | 0 observed | 49.03% | 86.36% | 99.69% | 109.1 |

A single 15-point loss was flagged 98.24% of the time in one review. The staged rule detected a persistent six-point decline within three reviews 83.79% of the time. Under independence, thirteen simultaneous six-point declines give a modeled 99.98% probability of at least one flag in a review. The same calculation for a widespread **four-point** decline gives 73.88%, despite each true decline being within tolerance. A single true four-point decline flagged 9.81% of the time. Correlation, reused baselines, small changes near the boundary and changes in real ability matter. Zero observed false flags under stationarity does not guarantee zero future risk.

**Decision required.** I recommend the staged design over the original rule for the measured operating points. It substantially reduces false alarms for stable learners while retaining a global response to measured regression. Accepting the tradeoff, including the possibility of missing a marginal decline on the first screen, belongs to the research owner before launch. The policy is implemented and pinned as a candidate. Any change requires fresh proofs.

## Corpus and pipeline

The builder copied 28 verified source, index and replay files from 5G. It generated 64,459 workshops and 1,318 reserved rows with scoped books. All 1,318 reserved rows were regenerated for comparison. The reference schedule stayed byte-identical. There were zero rejected rows, zero retries and 35 label redraws. Only 5,986 training texts changed, all Context. These comprised 5,642 level-zero and 344 level-one rows, or 4,495 causal and 1,491 prefix rows. Previously those lessons could change the stated goal without showing a goal-dependent outcome. The existing level-two chime now indicates whether the displayed color matches the changed goal at earlier levels too. The underlying device reading stays independent of the goal. Both stations on both versions passed 23,944 consequence checks. These are observed outcomes without derived action labels.

| Full reference pass | 5G | 5H |
|---|---:|---:|
| Windows / segments | 97,664 / 193,635 | 97,664 / 193,635 |
| Charged positions | 100,007,936 | 100,007,936 |
| Content | 96,342,349 | 96,345,098 |
| Registers | 390,656 | 390,656 |
| Padding | 3,274,931 | 3,272,182 |
| First-head targets | 94,022,829 | 94,025,578 |
| Second-head targets | 93,755,946 | 93,758,695 |
| Third-head targets | 93,489,063 | 93,491,812 |
| Fourth-head targets | 93,222,180 | 93,224,929 |
| Dependent events supported | 27,270 / 27,270 | 27,270 / 27,270 |
| Station edits passed | 14,888 | 14,888 |

* All 3,052 × 32 × 1,024 positions reconcile. The nine window quotas in [configuration order](../configs/unified_2m_pilot.json) are 24,416 / 9,767 / 9,766 / 14,650 / 14,650 / 9,766 / 7,813 / 4,883 / 1,953. The five memory intervals are 1,952 / 5,130 / 12,208 / 15,870 / 17,091, totaling 52,251. There are 24,416 prefix windows.
* The [loader replay](../dev_slm/train/live5b.py) compared the real inputs, labels, per-head totals and per-source first-head reductions at widths four and eight. Independent segments require 19,238,561 and 20,048,084 additional tensor positions respectively, outside the charged stream. Of 24,416 batches of four and 12,208 of eight, none exceeded 15% padding. Individual windows exceeding it numbered 1,676. Contrastive positives appeared in 578 and 737 batches, with eligible samples in all phases.
* The archive contains 84,948 audited prediction events. Of 7,912 allocated memory action slots, 7,444 yielded binary decisions and all had timely support. Among 2,803 naming allocations, 2,645 were answerable and 2,253 required a book. All 2,253 had a legal copy and zero earlier complete local answers. The previous-outcome rule got 7,206 of 14,462 actual remappings and 7,444 of 14,888 balanced trials right, with zero complete balanced pairs. Tab-only changes passed at both stations across 11,138 causal and 3,750 prefix interventions.
* A separate 2,496 training pairs covered 32 examples per layout per skill and difficulty. The adaptive matrix exercised 1,382 configurations plus 312 transfer renders. Seven full metadata trajectories preserved quotas, memory, 3,076 stretch slots, and deterministic restarts through the next 100 steps from 47, 99, 304, 305, 2,442 and 2,443, plus the final plan from 3,051. All-pass feedback reached all 13 caps. After two Symbols misses the remaining 6,122 slots included 3,984 scaffolds, 1,991 full retries and 147 stretch cases. Future adaptive material is sampled. Only the fixed no-feedback archive was checked exhaustively.
* Natural data checks covered all five providers, 106,864 documents, 31,105,598 IDs and 2,882 validation documents. The ordinary monitor contains 1,845 items of at least 129 IDs from three sources. Dialogue, short items and workshops are outside that scalar. Whole-record normalized and token equality, shared 32-ID sequences and 0.8 word-trigram Jaccard found zero cross-split flags over 193,792 unique records and 1,922,459 validation spans.
* The local replay ledger accounts for 363 eligible and ten reserved records from six suite identifiers, 25,194 occurrences, 69–70 per eligible record, 1,989,576 content IDs and a minimum repeated-chain gap of 50,177 positions. These checks validate the local ledger and filter. Source rights, attribution, permitted use and forward-only origin still need independent acceptance.
* The exploratory word-vector comparison found one natural pair above 0.75 cosine, Wiki 336177 and 336264. These satellite entries describe different launches with a shared template. Cosine was 0.801, trigram Jaccard 0.604. Keep them in their current partitions for this candidate and flag them for source review. The held-out item is 92 IDs, outside the ordinary monitor. Of 38,055 training Wiki items, 175 begin with a lowercase copula and contain 34,962 IDs in total. The opening was already present in 167 raw rows, appeared after cleaning in one, and followed excerpt selection in seven. Five validation items had the pattern, one long enough for the monitor. This is a quality warning. Revision of the inherited source mix is optional unless independent review rejects it.

## Engineering evidence and launch decision

The [readiness report](../runs/check_h/readiness/readiness.md) records each verdict separately. Software and hardware passed. Data approval and authorization are blocked. Sustained optimizer capacity is unverified. Inspections at four and eight both reported zero updates, 32,768 planned positions and the same first-plan digest. Neither created a pilot root.

* The RTX 3080 checks used eight-loop BF16 forward and disposable backward fixtures at both widths. Minimum observed fixture headroom was 7,911 MiB. No gradient step was taken. The frozen real-data check covered 24 loss rows, 20 contrastive comparisons, four isolation conditions, a fixture EMA export, reader behavior, RNG restart and the next batches. The initial file and named tensors were unchanged. Of 24 frozen losses, 22 were identical to 5G. The prefix action sample changed from 25.45206 to 25.41703 and its mixed-eight batch from 24.94170 to 24.94003. The samples contain revised text, so neither difference is evidence of learning.
* The no-feedback schedule projects 185,472 response trials, up from 124,160. Perfect passes with no expansions project 747,072, up from 338,240. This includes 309,248 baseline responses, 225,984 retention responses, 163,200 fresh review responses and 48,640 phase responses. Expanding every screen along that path would add 3,389,760. Phase ranking adds up to 170,880 candidate scores, previously 135,040. A 78-request frozen timing sample took 104.21 seconds under concurrent checks. No full trained-model review has been timed. Schedule time for evaluation separately from optimization and measure the first authorized review before extrapolating.
* The first broad CPU command used the inherited exclusions and was stopped after 60 test completions when I found the indirect suite access. I discarded that run. The isolated CPU run passed 373 tests with 20 deselected and two excluded training modules. Three additional [review boundary tests](../tests/test_review5h.py) passed separately. They replay the transition from committed cursor 399 to review 400 and compare screen, expansion, decision and post-review state. An initial test tried to restore cursor 400 before applying its review. The controller correctly rejected that incomplete cursor. The isolated GPU selection passed two with 35 deselected. Ruff and the npm scaffold passed. There are no build or typecheck scripts in package.json.

| Gate | Candidate assessment | Basis |
|---|---|---|
| G1 budget and isolation | **Blocked** | Numerical, split and local filter checks passed. Independent review of rights, attribution, provenance, semantic overlap and preliminary external access remains open. |
| G2 first action | Pass | All observed memory decisions supported at the target |
| G3 naming | Pass | No prior complete required answer, legal copies verified |
| G4 interventions | Pass | Device, relation and changed-goal consequences verified |
| G5 remapping | Pass | Balanced previous-outcome control at chance |
| G6 coverage | Pass | Both layouts, both phrasings and all 39 cells |
| G7 adaptation | Technical checks pass, policy pending | No tested false promotion, staged retest and seven feedback schedules |
| G8 preparation recovery | Technical checks pass | Rehashed fault rejection, real masks and synthetic restarts |
| Integration, independent decision and grant | **Blocked** | Separate roles and decisions required |
| Sustained capacity and trained restart | Unverified | Can be established only through separately authorized optimization |

**Recommendation.** Send the exact implementation, report, source cards, local samples, hashes and proof directory to a reviewer independent of the implementer. Have them challenge controller counters on both sides of serialization, test alternative evidence readers and verify the provisional retention design under correlated drift. Review the source exception and local replay origin explicitly. Obtain the research owner's retention decision, integrate and reverify the resulting code-bound release, then require a separate independent approval and owner authorization. No automatic continuation is appropriate. If those conditions are met, consider the previously proposed first 1–31 range, 1,015,808 charged positions, with a pause for capacity and restart verification.

Optional work includes reviewing more lexical templates, improving throughput for frozen evaluation, and expanding the heuristic library. A policy or provenance rejection, a material counterexample, or changed package inputs would justify another implementation pass. Merely collecting additional heuristics need not delay independent review.

## Reproduction notes

The local source material, generated data, proof scripts with fixed paths and full traces are intentionally untracked. Use a separate checkout of the implementation, a fresh candidate and proof directory and the same local assets. Preserve the submitted candidates and the original audit. The commands below show the paths used. Retarget the ignored scripts in a copy of `runs/check_h` before executing them. The core rebuild, replay, controller audit, primary controls, calibration and checkpoint rehearsal use tracked code. The dossier also contains supplementary checks of original provider files, the prior candidate and synthetic faults.

The isolated rerun set a process-local import block in a dedicated directory. Keep it in effect for subprocesses and spawned workers. This leaves the installed environment and external checkout untouched. The explicit local chain snapshot in both Phase 5H code paths is independently tested.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$idx = 'runs/corpus_5h_final'
$old = 'G:/dev-slm-5g/runs/corpus_5g'
$proof = 'runs/check_h'
New-Item -ItemType Directory -Path runs/isolated
Set-Content -LiteralPath runs/isolated/sitecustomize.py -Value "import sys`nsys.modules['entailment_lab'] = None"
$env:PYTHONPATH = (Get-Location).Path+'\runs\isolated;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
& $py -B -c "import sys; assert 'entailment_lab' in sys.modules and sys.modules['entailment_lab'] is None"
& $py -B -u -m dev_slm.data.phase5b $old $idx
& $py -B -u -m dev_slm.data.overlap $idx
& $py -B -u -m dev_slm.train.scenarios "$proof/feedback"
& $py -B -u -m dev_slm.train.development plan --config configs/unified_2m_pilot.json --out "$proof/plan"
& $py -B -u -m dev_slm.data.freeze $idx $proof
& $py -B -u -m dev_slm.train.lessons5b $idx "$proof/matrix.json"
& $py -B -u tests/promotions5h.py $idx $proof
& $py -B -u tests/goal5h.py $idx "$proof/goal_use.json"
& $py -B -u tests/calibrate5h.py "$proof/calibration.json"
& $py -B -u tests/rehearsal5h.py $idx G:/dev-slm $proof
& $py -B -u tests/audit5d.py $idx "$proof/teaching.json"
& $py -B -u -m dev_slm.data.scorecard $old $idx "$proof/scorecard.json"
& $py -B -u -m dev_slm.train.live5b $idx $proof --workers 6
foreach ($width in 4,8) {
    & $py -B -u -m dev_slm.train.pilot inspect --index $idx --root runs/no_launch --assets G:/dev-slm --size $width > "$proof/inspect$width.log"
}
& $py -B -u -m dev_slm.train.frozen5b $idx G:/dev-slm "$proof/frozen.json"
& $py -B -u -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --assets G:/dev-slm --index $idx --out "$proof/readiness"
& $py -B -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu
& $py -B -m pytest --ignore=tests/test_train.py --ignore=tests/test_teach_adapt.py -m 'not gpu' -k 'not live_entailment_lab and not full_checkpoint_eval_smoke_with_capped_items and not test_train_loop and not upgrade_training_cache_and_reload and not tier1_depth_extrapolation_r4_to_r12_and_bptt_grads and not matches_live_benchmark and not plan_guard_does_not_generate_confirmation and not bad_feedback_and_drift and not owner_scope_and_fence and not export_only_recovery' --tb=short
& $py -B -m pytest tests/test_review5h.py -m 'not gpu' --tb=short
& $py -B -m ruff check .
npm run typecheck --if-present
npm test
npm run build --if-present
foreach ($k in @("identity","sources","split","retokenize","replay_scan","ambiguity","battery",
    "schedule","stalled_render","verify_lessons","optimizer","drift","recovery","cursor_faults",
    "smoke_gpu","edits","neighbors","english","openings","retention_pressure","retention_oracle","margins")) {
    & $py -B -u "$proof/$k.py"
}
& $py -B -u "$proof/compare.py"
& $py -B -u "$proof/verify.py"
& $py -B -u -m dev_slm.train.refinement $idx $proof $old
& $py -B -u "$proof/verify.py" compare
```

The separate boundary test was added after the broad run. On the final submission it is also discovered by the broad selection. The scheduled control audit can start after the tokenizer is present and finish after freezing. It checks the input protocol, reader and tokenizer again before attaching the manifest digest. The independent station scan binds the tokenizer and reference schedule. The comparison script checks both against the frozen manifest. The supplemental verifier reads the expected manifest digest from `runs/manifest_5h.sha256`. For independent review compare against the printed pin above. The last command assumes the compact report has already been copied from the decision JSON. Runtime measurements, source paths, code revision metadata and the decision JSON can vary across checkouts.
