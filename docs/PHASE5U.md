# Phase 5U · Production integration and owner review

18 December 2026 · [Issue 46](https://github.com/Renso0905/dev-slm/issues/46) · **Technical checks passed. Phase 6 on hold. No release issued.**

[Scorecard](../reports/unified_2m_phase5u.json) · [Held policy](../configs/phase5u.json) · [Production entry point](../release5u/driver.py) · [Tests](../tests/test_phase5u.py)

## Owner decision

**Keep the current architecture frozen.** The new path can deliver the ten-source curriculum, measure the frozen model and recover after interruption. The results establish that the data and execution paths agree. We still have no trained evidence that the learner can generalize new relations or navigate unfamiliar information.

| Decision for review | Recommendation | Reason |
| --- | --- | --- |
| Replay exposure | Retain 977 forward replay and 976 workshop windows for the candidate. Require new verifiable families before increasing replay. | Each of 234 training groups still appears 67 or 68 times. Only one intraverbal family is available on each side of the split. |
| Retention | Keep the staged 1,024-family baseline, 64-family screen and five-point measured cutoff for comparability. Explicitly decide whether to accept global blocking. | The [5P analysis](PHASE5P.md) estimated a 98.6% chance of at least one veto at a true five-point decline across 13 independent comparisons. Dependence changes this estimate. |
| Budget | Decide the resource ceiling separately. Keep the first proposed stop at 31. | Prior [5R estimates](PHASE5R.md) exclude skill reviews, phase batteries and retries. The new per-batch checks and recovery replay also have costs. No complete live runtime estimate exists. |
| Evaluation | Keep the locked confirmation protocol separate from public Benchmark V2. Require separate custody of unseen evaluation material. | The [5S benchmark](PHASE5S.md) uses fixed retrieval. It cannot establish learned navigation. The zero-step baseline gave 436 empty free responses. |

These recommendations remain pending. This document, the image and the scorecard convey no permission to train.

## Evidence from this run

| Audit | Observed result |
| --- | --- |
| Parent stack | Reverified the [5T packet](PHASE5T.md) and local evidence from the stacked implementation. The 98-file model package, pilot configuration and initial tensor fingerprint stayed fixed. |
| [Provenance reconstruction](../release5u/audit.py) | All 1,049 retained IDs matched the saved direct-unit trace and projection. Rebuilt 243 groups, with 1,002 units in 234 training groups and 47 units in nine validation groups. Of 1,806 IDs in the earlier request, 756 belonged to incomplete groups and one was a duplicate. |
| Natural text | Retokenized 106,864 indexed documents and matched all 31,105,598 token IDs at their recorded offsets. The earlier provider-to-document reconstruction remains [5J evidence](PHASE5J.md). |
| Split screen | No family crossed splits within the audited natural, forward or workshop collections. No exact text hash crossed splits in that combined screen. Workshop metadata covered 40,000 training and 1,000 validation examples. This screen cannot detect semantic paraphrases. |
| [Image build](../release5u/image.py) | Two builds produced the same seven file hashes and manifest. The local image totals 202,307,130 bytes including the manifest. Its training replay table contains only 234 training groups. The ordinary monitor has a separate table. |
| [Full delivery scan](../release5u/scan.py) | The two 3,052-update passes produced byte-identical delivery records. Every batch was checked against its observations for inputs, EOS, padding, register gaps and all four prediction label tensors. The ten-source trace matched 5T. |
| Budget | 97,664 windows, 100,007,936 physical positions and 93,984,049 next-token targets. The remaining heads scored 93,723,212, 93,462,375 and 93,201,538 targets. |
| [Recovery and adaptive challenges](../release5u/challenge.py) | 37 simulation snapshots including initialization. Recovered after torn appends at 31, 305 and 3,052. Replayed all 36 synthetic validation events and 610 EMA updates with unchanged weights. Seven scripted controller trajectories matched earlier selections. Four actual workshop batches per path were checked at 307, 766, 1,529 and 2,291. |
| [Frozen RTX 3080](../release5u/rehearse.py) | Ran the shared driver forward through 31 updates of the schedule. Ordinary validation matched 5T exactly at loss 23.01066231048382 over 555,242 targets in 1,845 documents. Restored both cursors at 31 and reproduced the complete next event at 32. No gradients or optimizer steps. |
| Refusals | The hold blocked start, resume and finalization. Restore rejected a stale pin, changed execution mode, image, width, plan, monitor and corrupted journal. The corrupted journal remained untouched on refusal. |

The [verifier](../release5u/report.py) reconstructs the expected simulation and frozen journal chains using the controller and prior measurements. A full no-feedback replay and sampled adaptive batches do not cover every possible future learned trajectory. The live optimizer, learned feedback, final export and actual owner-authorized execution remain unexercised in 5U. The seven prior synthetic steps belonged exclusively to 5R.

## How the integration works

The new entry point is separate from the legacy nine-source pilot. The [compiler](../release5u/image.py) reads held 5J and 5L assets without changing either schema. It builds a detached input image for training and monitoring. The image has no launch identity. The historical pilot still refuses review-only inputs. No launch command is part of verification.

1. The [policy](../release5u/policy.py) checks the pinned hold before opening a production run. The current [activation pin](../release5u/activation.py) permits no mutating command. A later reviewed deployment must separately bind the release and independent decision to the candidate. The owner grant binds the final clean integrated revision, environment, directories, plan, checkpoint, authorized range and decisions. The activation file is outside the stack digest to avoid a circular pin. The scorecard covers all 5U Python files including that file.
2. The controller retains its nine scheduling counters. [Delivery](../release5u/delivery.py) resolves the original 1,953 replay addresses into ten actual source totals. It checks target attribution against the current observations and the adaptive family selection before any optimization. The existing model, loss, optimizer, development reviews, retention logic and EMA are reused. Only development reviews can change the curriculum.
3. The [journal](../release5u/journal.py) binds deliveries, measurements, evaluation evidence, weights and previous event. [Checkpoint recovery](../release5u/storage.py) requires a separate trusted pin, reconstructs every committed plan, family choice and cumulative reduction, and checks model, optimizer, EMA and controller state before discarding a torn tail. Resume requires the exact next range. The driver enforces stops at 31 and each phase end. Finalization is a separate action with a paired delivery summary.

## Unresolved review items

- **Origin and split authentication.** The cross-check used saved local evidence at revision `a7dd79e2bf09bd1ab5987b7a672fb8886d88b904`. Independently authenticate the original-ID evidence and exclusions, including LRFFC 402 → 65 and the intraverbal family assignment. No external suite was opened.
- **Provider rights and privacy.** Inspect the five provider cards, release metadata, attribution obligations, samples, flagged openings and near pairs, including the satellite article pair. Exact token reproduction cannot establish permitted use. See [5I](PHASE5I.md) and [5J](PHASE5J.md).
- **5H incident.** Review the [indirect access disclosure](PHASE5H.md). The earlier preliminary run imported relation definitions and constructed suite items for exclusion. The two 5H manifests differed in one audit entry. Fifty-two entries carried forward to 5J. The prior incident still requires an explicit disposition.
- **Integration and custody.** Review 5R, 5S, 5T and 5U in order. Repeat verification against clean merged main, obtain the pins independently and lock the evaluation plan. No private assignments, reservations, benchmark feedback, independent sign-off or owner authorization were created. Code review and release approval remain separate.

## Reproduce the held checks

Run from the repository root on the original Windows host. The existing logs and data are local and ignored by Git. Keep the isolation guard active. No benchmark, launch or owner-grant command is needed.

```powershell
$ErrorActionPreference = 'Stop'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OMP_NUM_THREADS = '2'
$env:RAYON_NUM_THREADS = '2'
function Invoke-ReleaseCheck {
    & $py -B -u @args
    if ($LASTEXITCODE) { throw 'Check failed' }
}
Invoke-ReleaseCheck -c "import sys; assert sys.modules['entailment_lab'] is None"
$j = 'G:/dev-slm-5j/runs/corpus_5j'
$l = 'G:/dev-slm-5l/runs/workshop_5l'
$r = 'G:/dev-slm-5r/runs/check5r'
$t = 'G:/dev-slm-5t/runs/check5t'
$ck = 'G:/dev-slm/checkpoints/unified_2m/initial.pt'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$audit = 'G:/dev-slm-source5i/runs/provenance'
$request = 'G:/dev-slm-5i/runs/proof/unit_request.json'
$p = 'G:/dev-slm-5u/runs/check5u'
$tempTests = 'runs/tests5u-' + [guid]::NewGuid().ToString('N')
Invoke-ReleaseCheck -m pytest tests/test_phase5u.py --basetemp $tempTests
Invoke-ReleaseCheck -m release5u.report $p $t "$r/feedback.json"
```

For a new capture, first reverify the [5T evidence](PHASE5T.md) in the checkout. Then run the following in the same shell. The second scan takes the pinned image SHA-256 in place of a workshop directory. Both materializations must produce the same full records. The GPU challenge requires the same software and GPU for exact comparison. Use a fresh directory each time.

```powershell
$p = 'runs/recheck5u'
New-Item -ItemType Directory -Path $p
$pin = '368897bce83e9b3a51a604641b624c9aacded2b7d826454a54ebd5d9668cc3f8'
Invoke-ReleaseCheck -m release5u.audit $j $l $tok $request $audit "$p/audit.json"
Invoke-ReleaseCheck -m release5u.image $j $l $tok "$p/image"
Invoke-ReleaseCheck -m release5u.image $j $l $tok "$p/replica"
Invoke-ReleaseCheck -m release5u.scan $j $l $tok "$p/stream.json"
Invoke-ReleaseCheck -m release5u.scan "$p/image" $pin $tok "$p/compiled.json"
Invoke-ReleaseCheck -m release5u.challenge "$p/image" $tok $ck "$p/stream.json" "$r/feedback.json" "$p/challenge.json"
Invoke-ReleaseCheck -m release5u.rehearse "$p/image" $tok $ck "$p/stream.json" "$p/gpu.json"
Invoke-ReleaseCheck -m release5u.report $p $t "$r/feedback.json"
```

The stack digest is `5e7c6c9dd662b403b97525103e2de78586d1fafdf4b59d482dfafe650378cc3e`. The [scorecard](../reports/unified_2m_phase5u.json) lists the individual file hashes and the earlier incident record. Neither digest grants approval.
