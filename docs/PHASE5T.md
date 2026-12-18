# Phase 5T · Final integration and readiness review

17 December 2026 · [Issue 46](https://github.com/Renso0905/dev-slm/issues/46) · **Frozen rehearsal passed. Live pilot blocked. Phase 6 on hold.**

[Scorecard](../reports/unified_2m_phase5t.json) · [Policy and pins](../configs/phase5t_review.json) · [Verification](../readiness5t/report.py) · [Tests](../tests/test_phase5t.py)

The review asks whether the chosen curriculum reaches the unchanged Unified 2M model, whether it survives interruption and whether evaluation stays separate from training. It provides no evidence of learned reasoning. No optimizer steps were taken in 5T. No external suite was opened, no private material was generated or reserved, and no approval, release or owner grant was issued.

## What was integrated

The [review contract](../readiness5t/contract.py) ties the [5P evidence](PHASE5P.md), [5Q allocation](PHASE5Q.md), [5R recovery](PHASE5R.md) and [5S public evaluation](PHASE5S.md) together. The verifier reproduced the three later reports from local evidence and verified the earlier provenance record. It checked all 98 package files, model tensors, initial checkpoint, tokenizer, pilot, source manifests, allocation, trace, ordinary monitor and evaluation policies. The 5S search and scoring code stays outside the learner and the controller.

The production pilot has nine source counters. Its 1,953 replay addresses now correspond to **977 forward replay and 976 workshop windows** in the held integration. Reporting all 1,953 as replay would misstate exposure. The rehearsal checks the ten delivered sources and restores the curriculum controller together with the workshop family cursor. The production launcher has no such release adapter. The 5J and 5L candidates refuse launch credentials.

| Fresh test | Result | Scope |
| --- | --- | --- |
| Local source census | 16 provider files, 106,864 documents, 99,759 families, 31,105,598 token IDs | Rehashed archives, compared ordered register rows and checked family splits. Content reconstruction was prior 5J work. |
| Full loader replay | 3,052 scheduled updates, 97,664 windows, 100,007,936 physical positions | No learner steps. All delivered rows matched the no-feedback trace. |
| [Independent target counts](../readiness5t/census.py) | 93,984,049 / 93,723,212 / 93,462,375 / 93,201,538 | Rebuilt from segment lengths, boundaries and masks. Matched every update and each source's next-token count. |
| Replay and workshop | 88 groups appeared 67 times and 146 appeared 68 times. 3,324 distinct workshop families | Training split only. Replay remains concentrated. |
| Controller and recovery | Seven scripted feedback paths matched. 45 restarts, including nine interruptions, preserved the full simulation journal | 36 synthetic validation observations. The seven disposable optimizer steps belong to earlier 5R evidence only. |
| [Strict GPU rehearsal](../readiness5t/boundary.py) | 31 committed forwards through 1,015,808 positions, then preview 32 twice | RTX 3080, microbatch eight, four microbatches per update. Gradients disabled, optimizer slots empty, weights unchanged. |
| Ordinary validation | 1,845 documents, 555,242 targets, loss 23.01066231048382 | One real measurement on the initial model matched 5R. Ordered items, tensor digest and target count were pinned. |
| Interrupted next event | Restored cursor 31, truncated the torn tail, reproduced the next delivery, state and forward metrics exactly | Same machine and software. The packet verifier independently reconstructed the committed journal bytes. |

All 13 negative checks rejected invalid operations. They cover three attempts to obtain a launch identity, a wrong checkpoint hash, a change to width, allocation, benchmark or permission, a mismatched cursor, partial and substituted monitors, movement of a target between two present sources, and committed journal damage. Exact row comparison applies to the no-feedback schedule. A future adaptive run needs equivalent checks against its actual decisions.

## Interpretation and decisions

1. **Independent data review.** Authenticate the original IDs, forward-only origin, deduplication and splits in [5J](PHASE5J.md), including the unit request pinned in the scorecard. The candidate contains 1,002 training units and 47 validation units. Intraverbal material has only one family per split. Review provider terms, attribution, privacy, flagged openings and near pairs. Inspect the [5H incident](PHASE5H.md) separately. The two 5H manifests differed in one audit entry and 52 files carried forward into 5J. Hash agreement cannot resolve the earlier access.
2. **Owner policy.** I recommend retaining the 977/976 split for this candidate and collecting more independently verified families before expanding replay. Retain the staged 1,024-family baseline, 64-family screen and five-point measured retention rule pending explicit acceptance of global blocking. The [sensitivity analysis](PHASE5P.md) found about 98.6% probability of at least one veto at a true five-point drop across 13 independent comparisons. Dependence changes this risk.
3. **Evaluation custody.** Independently lock the confirmation plan and criteria before training. Keep the public V2 benchmark as a research supplement with no promotion feedback or absolute pass threshold. Its scripted reader scored 436/436. The untrained model produced 436 empty answers and ranked 96/192 correctly. Fixed search delivered all required evidence in 16/16 same-month situations, but only 9/144 ambiguous prose cases. Explicit calendar intervals raised that separate diagnostic to 144/144. Search is supplied software. Test learned navigation and transfer separately under independent custody.
4. **Integrated release engineering.** Review the stacked changes in order, 5R then 5S then 5T. Recheck against clean merged main. A separately reviewed release must connect the ten-source manifest, both cursors, journal checks and strict deterministic runtime to the authorized entry point. Rebuild and recheck package-bound evidence whenever those inputs change. A signature cannot convert the held schemas into that release.
5. **Independent release decision and separate owner grant.** Review the new pins and budget before considering any pilot. The [5R estimates](PHASE5R.md) include 6.43 hours of synthetic compute at width eight, 0.29 hours of serial loading and 0.74 hours of validation. Skill reviews, phase batteries, assessments and retries are extra. No total pilot duration has been established.

## Reproduction

Use a clean checkout and the local evidence directories below. Obtain trusted hashes independently. Keep datasets, logs, checkpoints and individual responses outside Git. The parent revision was `09e96edbf556272b8aa0a17c1fa90640a8c70c5e`. The candidate fingerprint is `e7e10d26ec81aae3640e2f93cbbfcac5288e26d722e7ca025d773574e7db31d5`. The scorecard separates this from the digest of the local evidence capture.

```powershell
$ErrorActionPreference = 'Stop'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:RAYON_NUM_THREADS = '2'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
function Invoke-ReviewPython {
    & $py -B -u @args
    if ($LASTEXITCODE) { throw 'Review failed' }
}
Invoke-ReviewPython -c "import sys; assert sys.modules['entailment_lab'] is None"
$j = 'G:/dev-slm-5j/runs/corpus_5j'
$l = 'G:/dev-slm-5l/runs/workshop_5l'
$prior = 'G:/dev-slm-5p/runs/protocol5p'
$h = 'G:/dev-slm-5h/runs'
$q = 'G:/dev-slm-5q/runs/integrated5q'
$r = 'G:/dev-slm-5r/runs/check5r'
$s = 'G:/dev-slm-5s/runs/check5s/finalized'
$ck = 'G:/dev-slm/checkpoints/unified_2m/initial.pt'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$p = 'G:/dev-slm-5t/runs/check5t'
Invoke-ReviewPython -m pytest tests/test_phase5t.py
Invoke-ReviewPython -m readiness5t.report $j $l $prior $h $q $r $s $ck $tok $p
```

For a fresh same-host replay, first set the variables above, then use a new ignored directory. The GPU process needs deterministic CUDA settings before startup. The full recovery simulation uses the original 5R contract. The new 5T contract applies to the separate frozen boundary test.

```powershell
$p = 'runs/replica5t'
New-Item -ItemType Directory -Path $p
Invoke-ReviewPython -m training5r.stream $j $l $tok "$p/stream.json" --workers 5
Invoke-ReviewPython -m training5r.recovery $j $l $tok $ck $p
Invoke-ReviewPython -m training5r.feedback $j $l $tok "$p/feedback.json"
Invoke-ReviewPython -m readiness5t.census $j $l $prior $h $q $r $ck $tok "$p/census.json"
Invoke-ReviewPython -m readiness5t.boundary $j $l $tok $ck "$r/stream.json" "$p/boundary.json"
Invoke-ReviewPython -m readiness5t.report $j $l $prior $h $q $r $s $ck $tok $p --replica
```

Default verification checks the entire submitted packet. Replica mode verifies fresh evidence and compares all fields outside the run-specific evidence block, which contains raw file hashes, GPU time, memory and the temporary checkpoint hash. The temporary checkpoint is discarded. Exact replay depends on the software, hardware and journal line endings. A successful verification always reports a Phase 6 hold.
