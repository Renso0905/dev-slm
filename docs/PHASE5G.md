# Phase 5G · Unified 2M technical handoff

17 December 2026 · Issue 46 · Candidate for independent review

**Keep Phase 6 on hold.** The four findings from the [5F review](G:/dev-slm-audit5f/runs/check/REVIEW.md) now have passing regression checks. These results concern example construction, the review criteria and synthetic recovery. We have no trained evidence of acquisition, retention or generalization.

## Candidate

| Item | Identity |
|---|---|
| Local checkout | G:/dev-slm-5g · task/46-phase5g |
| Implementation | a6919c04171af60105c3c45ffb65476299effa96 |
| Unmerged parent | 52a9a0ca6aa373664f3804504558c2d164d1f4b0 · G:/dev-slm-5f |
| Parent manifest | e036c31c878f3a9ee4677375f9a581139c31bb3b5a8630ab4d47565752d04049 |
| Local candidate | runs/corpus_5g · unified-corpus-v8 · workshop-7 |
| Manifest SHA-256 | 27875d145cc1ac72949bc9306d6f2627246a95ab19e2acb9b8003df493468986 |
| Evaluation plan SHA-256 | 53f9788332a1fe769a54ec39d8205cc98e93a7d71824e1897c37ccc57752644a |
| Tokenizer SHA-256 | e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c |
| Initial checkpoint SHA-256 | 218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883 |
| Aggregate | [Phase 5G evidence](../reports/unified_2m_phase5g.json) · local details in runs/check |
| Local decision SHA-256 | 90be23cebe63d8f2e2133cda692ec1620ca10d4c2be93fdbc85ed462f9e2ccc4 |

The final comparison verified all 47 supporting JSON hashes and matched the aggregate report by value. The readiness tool passed software and hardware and left the data approval decision blocked. The branch is stacked on the reviewed Phase 5F submission because the integrated branch lacks that work. Both prior release and audit worktrees are preserved. No approval ledger, owner grant, training output, sealed worlds, confirmation marker or external benchmark execution was created. The plan hashes the package. Any change to its Python files requires a new plan and matching proofs.

## What changed

I first ran the 13 new regressions in tests/test_phase5g.py against the untouched 5F implementation. All failed. Two more tests now cover the scheduled rates and actual card selection. The 5F review and the following acceptance conditions predate trained results. The model, initial state, optimizer, objectives, 64-family thresholds, 8/4/2 promotion doses, memory allocations, 5% stretch share and charged budget are unchanged.

### 1. Recovery integrity

The runner reconstructs the approved optimizer groups and parameter order from the model and pilot settings. It checks the learning rate against the live WSD cursor. Only parameters with a gradient should advance. Existing slot counters cannot disappear, decrease or jump farther than the elapsed updates. An unused parameter can remain uninitialized. The atomic pointer binds the committed counters. Simulation fixtures keep their initial rate because they do no optimization.

The journal now binds a digest of the entire controller state except the two fields that refer back to the journal. It includes skill levels, review history, retention baselines, exposures, remediation and sampler state. Saving and restoring require agreement. The live runner also compares the last committed controller and optimizer progress before another step. A dashboard receives only the existing aggregate fields.

| Deliberate fault between synthetic cursors 31 and 100 | 5F | 5G |
|---|---|---|
| AdamW group decay 0.1 → 0 | Restored 0 | Rejected, pointer 31 |
| Previously initialized slot removed | Restored empty | Rejected, pointer 31 |
| Grade changed without a review | Changed 16/32 next windows | Rejected, pointer 31 |

The suite also injects a backwards step count, erased history and changed exposure. Each save fails while the previous state remains usable. Each corresponding load fails even after the test recomputes the object digest. The prior nonfinite moment, EMA and altered loss protections still hold. Tests exercised scheduled rates at 1, 31, 153, 2442, 2443, 2444 and 3052, without optimizer updates. This protects consistency at the commit boundary. It does not authenticate maliciously replaced trust anchors. Resume still requires trusted local states, a pinned pointer and a fresh owner grant. See drift.json, recovery.json, optimizer.json and the tests.

### 2. Functional reasoning

The new four-way contrast crosses two branch assignments with two destinations. Each book contains both a paired and a reversed parent and two reversed child links. Rewiring the children preserves the query, payoff, subjects, relation counts and word multiset. Following the requested path changes the correct physical response. A global reversal counter must fail at least one sibling. The additional variants enter the function family in the review and the development battery.

### 3. Naming, aliases and quantities

Direct naming asks for one of two owners while both names are in the search query. Alias questions also include both codes. Each alias assignment is tested in both directions with a retired version, a fixed local past and two current records. The audit checks the actual ranked text sequence across paired requests. For each matched question the reader must distinguish the intended owner or code. The direct and alias shortcuts omit just that operation while solving companion tasks normally.

Distance trials now exchange the winner within steps and within metres. Identical digit formats occur in mismatched-unit and resolved observations. Two reports of the same walk can agree or conflict under the same introduction. The reference checks consistent units and counts corroborating duplicates once. The previous heuristic relied on the unit word, digits and introduction.

The metric version is 5g.1. There are more trials per complete family. Compare specific mechanism tests across versions, and establish new performance baselines for the new version. The primary thresholds have not been relaxed.

### 4. Recovery practice

After two misses the planner reserves every third eligible remediation slot for a full exercise at the current level. The two intervening slots retain prerequisite practice. This ratio is a design choice to preserve the majority of remedial practice while bounding the gap for eligible skills. It does not override missing dependencies, guided previews or stretch. A pass clears the counter. The counter survives a checkpoint.

In the stalled-Symbols scenario from planned update 306 onward, the same 6,122 Symbols slots changed as follows.

| Delivered exercise | 5F | 5G |
|---|---:|---:|
| Single-letter scaffold | 5,975 | 3,984 |
| Full current level | 0 | 1,991 |
| Stretch | 147 | 147 |

Every current-level retry asks for one of two cards with a shared prefix. The renderer also mixes this practice into ordinary Symbols lessons. Training and development use separate letter inventories. The 1,991 retries included 481 one-letter, 507 two-letter, 498 three-letter and 505 four-letter answers. The script counted all 6,122 rendered primary targets. A scripted recovery after misses can still promote through two eligible reviews. Sustained misses leave the level unchanged.

## Curriculum checks

The review used 64 fresh development families for each of the 39 skill and level combinations. The table counts individual requests across both phrasings. The phrasings share a family. A complete family must pass all its trials.

| Skill | Level 0 | Level 1 | Level 2 |
|---|---:|---:|---:|
| 0 · Symbols | 256 | 256 | 256 |
| 1 · Discrimination | 512 | 512 | 768 |
| 2 · Naming | 512 | 1,024 | 1,536 |
| 3 · Observable | 512 | 640 | 1,664 |
| 4 · Arbitrary | 512 | 640 | 640 |
| 5 · Inverse | 512 | 1,024 | 1,536 |
| 6 · Composition | 1,920 | 1,920 | 2,432 |
| 7 · Function | 1,792 | 1,920 | 2,432 |
| 8 · Context | 512 | 640 | 1,024 |
| 9 · Network | 512 | 1,024 | 1,152 |
| 10 · Analogy | 512 | 1,024 | 1,024 |
| 11 · Perspective | 1,024 | 1,280 | 1,792 |
| 12 · Acquisition | 256 | 256 | 256 |

The reference passed 64/64 for every combination and phrasing. All 25,344 book-dependent decisions had visible support. The largest prompt including registers and answer allowance used 178 of 1,024 positions. The audit found 1,664 question groups with both unknown and resolved cases. This is a group count. There were 2,816 unknown responses out of 38,016 requests.

The five standard controls and the prior targeted controls remain in the suite. The new controls are reversal counting at all three function levels, first-ranked direct naming at levels 1 and 2, ignoring alias rows at level 2 and comparing by words alone at Observable level 2. The 5G report gate requires exactly zero complete families for each new control. It also requires both 64/64 reference scores. The separate development battery checked 512 worlds with 2,048/2,048 supported primary decisions and zero complete worlds for its five shortcuts.

Controller fixtures started at the target level with prerequisites satisfied, using the first two scheduled review addresses. Each omission passed 5F in the indicated cell. The revised fixtures gave the following results at **each** review, in both forms.

| Omitted operation | Level | Review cursors | Shortcut | Reference | Reference result |
|---|---:|---|---:|---:|---|
| Function path | 0 | 305, 700 | 0/64 | 64/64 | Advance |
| Direct owner | 1 | 200, 300 | 0/64 | 64/64 | Advance |
| Direct owner | 2 | 200, 300 | 0/64 | 64/64 | Maintain |
| Alias link | 2 | 200, 300 | 0/64 | 64/64 | Maintain |
| Distance and unit | 2 | 300, 305 | 0/64 | 64/64 | Maintain |

Every shortcut in this table received prerequisite practice on its second miss. These scripted controls used only public prompts and the bounded retrieval output. They solve other companion tasks with the reference logic. Passing them does not rule out all strategies. See controls.json, promotions.json and tests/diagnostic5d.py.

The separate training audit used 2,496 private lesson pairs, 32 per layout per skill and level. The matrix exercised 1,382 distinct adaptive configurations and 312 transfer renders. All seven full metadata schedules retained the nine source quotas, five memory intervals, 3,076 stretch windows and 100,007,936 charged positions. All restarted plans agreed for 100 steps from 47, 99, 304, 305, 2,442 and 2,443 and for the final step from 3,051. The no-feedback reference has 34,102 prerequisite slots. All-pass feedback ends with all 13 skills at the cap. Feedback-dependent rendered rows are sampled. The static schedule and its packed labels were checked in full.

## Corpus proof

The 5G builder copied 28 verified source, index and replay files. It rebuilt all workshops and books in a new directory. The schedule bytes match the parent without feedback. The adaptive plan now differs after repeated misses. Only the Symbols training text changed, in 2,191 windows. In the paired card examples the first card was requested 1,118 times and the second 1,073 times. The local recheck regenerated 1,318/1,318 book-bearing validation examples.

* All five providers were rechecked against source rows, transformations, token round trips, digests and local exclusion filters. Of 106,864 natural documents with 31,105,598 IDs, 2,882 remained reserved. The whole-family reservation occurs before packing. See the 5E split notes and split.json for rounding.
* The normalized text, exact token, 32-ID window and 0.8 word-trigram comparison reported zero flags across 193,792 unique normalized and token records with 1,922,459 validation span hashes. Repeated book strings were collapsed. The automated comparison does not decide semantic near copies or usage rights.
* Local replay verification checked the six allowed suites and the 53-chain filter. There were 363 eligible and ten reserved records, 25,194 occurrences, 69–70 per eligible record, 1,989,576 content IDs and a minimum recorded repeated-chain gap of 50,177. The external suite was not accessed to recreate any material.
* The archive had zero rejected rows, zero retries and 35 label redraws. Of 7,912 allocated memory action slots, all 7,444 observed binary decisions had timely support. Of 2,803 allocated naming events, 2,645 were answerable and 2,253 required the book. Each required answer had a legal copy and zero prior complete local mentions.
* The balanced previous-outcome challenge gave 7,444/14,888 correct responses and zero complete pairs. On the actual 14,462 independent remappings the previous-outcome shortcut scored 7,206. All 14,888 tab-only changes (11,138 causal and 3,750 prefix) changed only the intended station result and had sufficient support at the label.
* The full live loader pass replayed 97,664 windows at both batch sizes. It found 27,270/27,270 supported dependent events among 84,948 events. The budget sums to 96,342,349 content IDs, 390,656 registers and 3,274,931 padding positions. Each head gained 2,255 scored targets compared with 5F. The head counts are 94,022,829 / 93,755,946 / 93,489,063 / 93,222,180.
* Independent segment packing cost 19,238,561 additional tensor positions at width four and 20,048,084 at eight. Individual windows over 15% padding numbered 1,676. No entire microbatch exceeded that share. Contrastive positives were available in 578/24,416 batches of four and 737/12,208 batches of eight, with eligible batches in all five phases.

## Engineering and decision

On the RTX 3080, both eight-loop BF16 forward and disposable backward fixtures passed. Minimum reported fixture headroom was 7,911 MiB. The frozen check covered 24 real-data loss rows, 20 contrastive comparisons and four tail-isolation conditions. A synthetic, zero-step EMA export reproduced full-reader scores, generation and pointer behavior across local, retrieved and absent evidence. The initial file and model identity remained unchanged. Launcher inspections at four and eight returned the same first plan, zero updates and no run directory.

There is a practical cost to the expanded review. The fixed-level scenario requires 124,160 response trials including phase batteries. All passes project 338,240 including retention. Phase ranking adds up to 135,040 candidate scores in either scenario. A small frozen sample of 78 requests took 96.45 seconds under concurrent checks. It is not a reliable estimate of a full GPU run. Reserve review time and measure the first authorized review before extrapolating.

| Gate | Verdict | Evidence or open item |
|---|---|---|
| G1 budget and isolation | blocked | Counts and automated checks pass. Independent source rights, attribution, provenance and semantic review remain open. |
| G2 first action | pass | Timely active support at the binary target |
| G3 naming | pass | No required local answer and legal copies |
| G4 interventions | pass | Matched training examples and independent station edits |
| G5 remapping | pass | Balanced pairs at chance |
| G6 coverage | pass | Both layouts and all 39 cells |
| G7 adaptation | pass | Targeted omission controls, recovery practice, seven schedule simulations |
| G8 preparation reproducibility | pass | Release hashes, synthetic save and resume, EMA, frozen checks, zero updates |
| Independent release approval | blocked | Candidate only, separate reviewer digest required |
| Owner authorization | blocked | No update range authorized |
| Sustained capacity and trained restart | unverified | Need a separate owner decision for actual optimization |

**Next decision** — Independently review this exact release and the stricter probes. Try competing shortcut readers and fault injections, inspect source terms and replay history, and check representative examples in samples.md. Recheck identities and proofs after integration. The future owner may then consider updates 1–31 (1,015,808 charged positions) with a pause for capacity and restart review. No such run is authorized here.

## Reproduction

The initial broad suite had already loaded the earlier Symbols test when its overly broad pattern included a later unrelated sentence. The corrected test scopes both card extractions to the decision line and still requires two distinct owners and targets. The rerun passed 354 CPU tests with 16 deselected and two excluded training modules. The overlapping focused suite passed 137, with two deselected. GPU tests passed two with 35 deselected. Ruff and npm test passed. package.json only provides the scaffold test. No build or typecheck script is defined.

Use the dedicated checkout, the original local assets and **new output directories** for repeat runs. The build, overlap and freeze commands write files. Never aim them at a submitted candidate. Commands below show the paths used for this submission. The supplemental scripts under runs/check are ignored local tools with paths fixed to this review. Retarget copies before repeating. Collect the reports before running refinement. The independent comparison should check the resulting digests against a separate pin. Timings and checkout identity can change across runs.

```powershell
$py = "G:/dev-slm/.venv/Scripts/python.exe"
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$idx = 'runs/corpus_5g'
$old = 'G:/dev-slm-5f/runs/corpus_5f_review'
& $py -B -u -m dev_slm.data.phase5b $old $idx
& $py -B -u -m dev_slm.data.overlap $idx
& $py -B -u -m dev_slm.train.scenarios runs/check/feedback
& $py -B -m dev_slm.train.development plan --config configs/unified_2m_pilot.json --out runs/check/plan
& $py -B -u -m dev_slm.data.freeze $idx runs/check
& $py -B -u -m dev_slm.train.lessons5b $idx runs/check/matrix.json
& $py -B -u tests/diagnostic5d.py $idx runs/check/controls.json
& $py -B -u tests/audit5d.py $idx runs/check/teaching.json
& $py -B -u -m dev_slm.data.scorecard $old $idx runs/check/scorecard.json
& $py -B -u -m dev_slm.train.live5b $idx runs/check --workers 6
& $py -B -u -m dev_slm.train.pilot inspect --index $idx --root runs/no_launch --assets G:/dev-slm --size 4
& $py -B -u -m dev_slm.train.pilot inspect --index $idx --root runs/no_launch --assets G:/dev-slm --size 8
& $py -B -u -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --assets G:/dev-slm --index $idx --out runs/check/readiness
& $py -B -u -m dev_slm.train.frozen5b $idx G:/dev-slm runs/check/frozen.json
foreach ($k in @("identity","sources","split","retokenize","replay_scan","ambiguity","battery",
    "schedule","stalled_render","verify_lessons","promotions","optimizer","drift","recovery","smoke_gpu")) {
    & $py -B -u "runs/check/$k.py"
}
foreach ($j in 0..4) { & $py -B -u runs/check/tab_split.py $j }
& $py -B -m pytest tests/test_phase5g.py tests/test_phase5f.py tests/test_phase5e.py tests/test_phase5d.py tests/test_phase5c.py tests/test_phase5b.py tests/test_signal5b.py tests/test_pilot5b.py tests/test_corpus.py tests/test_development_integration.py tests/test_development_worlds.py tests/test_external_library.py tests/test_unified_2m.py -m 'not gpu'
& $py -B -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu
& $py -B -m pytest --ignore=tests/test_train.py --ignore=tests/test_teach_adapt.py -m 'not gpu' -k 'not live_entailment_lab and not full_checkpoint_eval_smoke_with_capped_items and not test_train_loop and not upgrade_training_cache_and_reload and not tier1_depth_extrapolation_r4_to_r12_and_bptt_grads and not matches_live_benchmark'
& $py -B -m ruff check .
npm test
& $py -B -u runs/check/verify.py
& $py -B -u -m dev_slm.train.refinement $idx runs/check $old
& $py -B -u runs/check/verify.py compare
```
