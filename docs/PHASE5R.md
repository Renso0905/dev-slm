# Phase 5R · Unified 2M training integration rehearsal

17 December 2026 · Issue 46 · **Architecture frozen. Phase 6 on hold.**

[Engine settings](../configs/phase5r_rehearsal.json) · [Verification report](../reports/unified_2m_phase5r.json) · [Regression tests](../tests/test_phase5r.py) · [5Q allocation](PHASE5Q.md)

**Recommendation.** Keep width eight with four accumulated microbatches as the primary configuration. Use strict deterministic GPU execution. Width four with eight accumulated microbatches is a separately measured fallback. Keep the chosen width fixed within a trajectory. Changing width can change contrastive negatives and the relative weights of microbatch losses.

The experiment used the pinned initialization on an RTX 3080. All 98 package files, the 5Q delivery implementation, model tensor fingerprint and initial checkpoint hash matched their reference values. The production checkpoint saw **zero optimizer steps**. The owner separately authorized four synthetic steps and then three more for the deterministic comparison. All seven ran on disposable copies. Their weights and optimizer checkpoints were discarded. No authorization remains.

## What the GPU test found

The first checkpoint restored its saved tensors and optimizer buffers exactly. Repeating the next update returned the same loss and different parameters. The maximum errors exceeded the comparison tolerance (absolute 1e-6, relative 1e-5). A separate gradient-only comparison used the same model, inputs and seed twice without a restore. It reproduced differences in 55 of 112 gradient tensors. This establishes that variation can occur before checkpointing. It does not isolate a single GPU kernel.

| Maximum absolute difference | Default execution | Strict deterministic execution |
| --- | ---: | ---: |
| Repeated clipped gradient, unchanged initialization | 4.693e-6 | 0 |
| Model weights after the repeated step | 2.440e-6 | 0 |
| Optimizer buffers after the repeated step | 4.520e-6 | 0 |
| Repeated step loss | 0 | 0 |

Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` **before starting Python**, enable PyTorch deterministic algorithms, enable cuDNN determinism and disable cuDNN benchmarking. The [strict path](../training5r/capacity.py) enforces these settings. The comparison used PyTorch 2.9.1+cu130 on this machine. Exact equality applies to this short same-device replay. It gives no long-run or cross-platform equivalence guarantee.

Both experiments exercised the actual [trainer loss](../dev_slm/train/trainer.py), independent segments, memory retrieval, prefix and causal masks, contrastive targets, BF16 autocast, FP32 parameters and hybrid optimizer. Each step charged 32 × 1,024 positions with eight loops. The first step used width eight. Steps two and three were uninterrupted and restored executions of the same width-four update. The default experiment also completed a fourth width-eight step. These deliberately repetitive synthetic probes needed gradient clipping every time. They cannot establish optimization stability on real lessons.

## Integration and recovery

- [Delivery](../training5r/stream.py) called the actual tentative sampler for every update of the 5Q no-feedback trajectory. It checked **97,664 windows, 100,007,936 positions, 93,984,049 next-token labels** and all three additional prediction heads. The independent ten-source ledger records 977 forward replay and 976 workshop windows. All 27,780 dependent observations had support. The controller's original replay address counter is kept separate from delivered totals.
- [End-to-end rehearsal](../training5r/integrated.py) passed the first seven consecutive updates through the frozen model and the journal. All ten sources appeared. After a checkpoint at update four, a speculative fifth forward and torn event were discarded. Restoring both cursors reproduced the fifth plan, allocation, reductions and loss exactly.
- [Checkpoint recovery](../training5r/recovery.py) replayed all 3,052 delivery records through a simulation journal, including 36 explicitly synthetic validation observations. All 45 restarts passed, including nine interrupted writes. The checkpoint binds the controller, family cursor, ten-source counters, manifest, model, optimizer, EMA and random states to a separately supplied digest. Restore verifies the committed journal before truncating an incomplete tail. The frozen run exercised the 610-update EMA schedule with unchanged weights. Only the short synthetic GPU experiment tested trained optimizer moments.
- [Frozen evaluation](../training5r/frozen.py) exercised the first replay, local workshop and book workshop update of each phase. The full ordinary monitor matched 1,845 documents, 555,242 targets and both population hashes. Its initial causal loss was 23.01066. This is a zero-step measurement. The synthetic checkpoint losses are unrelated.
- [Adaptive delivery](../training5r/feedback.py) reproduced the seven 5Q selection digests and 28 post-transition samples. Perfect synthetic passes yielded 26 promotions over 13 skills. Missing, provisional, alternating and failing feedback yielded none. Regression caused 31 reviews with a measured retention drop above five points. The controller assigned 6,021 recovery lessons on that trajectory. No learner demonstrated these behaviors.

The [aggregate ledger](../training5r/ledger.py) records windows, physical positions, labels by source, memory coverage, segment counts and contrastive opportunities. The [loss path](../training5r/kernel.py) records sequence loss, auxiliary losses, routing, gradient norms and eligible denominators. Skill reports retain exposure, difficulty, naming, wording and retention evidence. In future authorized development reviews, use the existing [development battery](../dev_slm/train/telemetry.py) for relational transfer, evidence changes, abstention and acquisition by demonstration count. Keep Benchmark V2 and all independent assessments outside the feedback loop. No benchmark or sealed material was accessed in 5R.

## Resource planning

| Strict synthetic probe | Width 8 | Width 4 |
| --- | ---: | ---: |
| Measured elapsed seconds per accumulated step | 7.58 | 11.88 |
| Physical positions per second | 4,324 | 2,759 |
| Peak PyTorch allocation | 1,253 MiB | 1,102 MiB |
| Same cost repeated 3,052 times | 6.43 h | 10.07 h |

The strict run peaked at 1,616 MiB reserved by PyTorch. Initial free memory minus peak reservation was 7,481 MiB. This measure excludes changes in other processes. The width-eight figure uses a single first step, and width four uses two executions of the same step. Data shapes, real gradients, auxiliary branches and loop depth can all change the cost.

The sum of measured loader times was 0.29 hours across workers. One ordinary validation pass took 74.47 seconds, or 0.74 hours if repeated 36 times. Estimated storage for the 37 scheduled snapshots and journal is 813 MB using measured frozen checkpoint sizes and the observed optimizer overhead. Allow extra space for temporary files, logs, failures and retained evaluation artifacts. **Total pilot duration is still unknown.** The [5H review workload](PHASE5H.md) varies substantially with promotion and retest outcomes. Time an authorized representative review before budgeting the whole experiment.

## Verification without optimization

The tracked scorecard is bound to the local measurements in the 5R worktree. Run these checks there. The verifier rechecks the files and does not invoke an optimizer. The tests use synthetic inputs and committed aggregate evidence.

```powershell
$py='G:/dev-slm/.venv/Scripts/python.exe'
$ck='G:/dev-slm/checkpoints/unified_2m/initial.pt'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if ($LASTEXITCODE) { throw 'Isolation check failed' }
& $py -B -m training5r.report runs/check5r $ck
& $py -B -m pytest tests/test_phase5r.py tests/test_phase5q.py tests/test_corpus.py
```

## Remaining release work

This adapter is held and separate from the nine-source pilot launch path. Real inputs are restricted to frozen forwards. It supplies no live launch identity or grant. A later release must connect an independently approved ten-source manifest and both cursors to the authorized entry point, enforce deterministic execution there, and verify the new release pins. The [5H incident](PHASE5H.md), source permissions, forward provenance, replay and retention decisions, and [benchmark limitations](PHASE5P.md) remain open. Independent review and separate owner authorization are still required before Phase 6.
