# Unified 2M · Phase 5J replay rebuild

17 December 2026 · Issue 46 · **Hold Phase 6**

This is a local review candidate. Its [inventory](../runs/corpus_5j/replay/units.json) contains only direct forward units from complete matched groups. It has no launch identity. The [candidate reader](../dev_slm/data/corpus.py) rejects approval credentials for this schema. The earlier 5I input contract remains separate. Do not supply the incomplete audit projection or the new request as an approved inventory.

[Compact report](../reports/unified_2m_phase5j.json) · [Readiness](../runs/proof/readiness/readiness.md) · [Local technical evidence](../runs/proof/decision.json) · [New verification request](../runs/proof/unit_request.json)

## Which units survived

The [builder](../dev_slm/data/replay5j.py) used the saved [source audit](../../dev-slm-source5i/runs/provenance/REPORT.md) at revision `a7dd79e2bf09bd1ab5987b7a672fb8886d88b904`. It pins the exact request, projection and trace. It checks text and token counts, joins original units in order and verifies each complete group's historical hash and length before deduplication. It copied 52 pinned non-replay files from 5H. No historical replay texts, replay schedules, review credentials, overlap results or evaluation plans were copied. The external suite was neither opened nor run in this rebuild.

The previous 11-group quarantine of 82 entailment units remains in effect. Of the other 1,806 requested IDs, 119 incomplete groups account for 756 exclusions. These include 327 explicit pairs, 257 unresolved dependencies and 172 otherwise direct fragments. LRFFC 395, a duplicate of 49, is among those fragments. Removing LRFFC 402, a text and token duplicate of 65, leaves 1,049 unique units in 243 groups. The original 402 maps to 65 in the review inventory. No partial group supplied text to the new schedule.

Existing validation assignments were preserved wherever the group survived. Neither of the two complete intraverbal groups was previously reserved. I assigned the entire second family, `intraverbal-6`, to validation before packing. This split needs review. A single family on each side gives little evidence about generalization.

| Suite | Train units | Reserved units | Train groups | Reserved groups | First-head targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| VP | 164 | 8 | 21 | 1 | 294,617 |
| Sorting | 192 | 8 | 24 | 1 | 320,878 |
| Reading | 72 | 6 | 12 | 1 | 123,759 |
| Entailment | 119 | 3 | 119 | 3 | 145,009 |
| LRFFC | 449 | 16 | 57 | 2 | 1,046,467 |
| Intraverbal | 6 | 6 | 1 | 1 | 8,840 |
| **Total** | **1,002** | **47** | **234** | **9** | **1,939,570** |

## What the quota costs

The [replay census](../runs/proof/packing.json) reconciles the original IDs, split, schedule and actual four-head masks. The existing 2% rolling limit, 1,536-position chain separation, 129-token leading segment minimum and 1,020-token content ceiling still apply. All 1,953 slots filled with 1,013–1,020 content tokens each. There were 31,646 group appearances and 1,989,445 content tokens from 14,707 distinct training token positions.

Balanced appearances do not imply equal supervision. Each training group appears 135–136 times, versus 71–72 in the superseded 5I diagnostic. Only 47 groups are long enough to lead a window, all LRFFC. The [placement census](../runs/proof/placement.json) shows that all 525 prefix windows draw their leading group from that pool. For each prefix window the first prediction head skips 95 targets in the leading group. Groups therefore receive 97–136 appearances with all first-head targets scored. The six training intraverbal units come from just one group repeated 136 times.

**Recommendation.** Keep this as a feasibility result. Prefer more independently verified families before training. If supply stays fixed, compare a lower replay quota against the current one with the same total budget and explicit replacement sources. A quota change requires an owner decision and new schedule, masks, counts and evidence. Keep the existing retention rule pending an explicit policy decision. No performance benefit or trained retention is established here.

## Technical checks

The final check verified all 58 candidate files, 98 package files and 36 supporting JSON reports against their recorded hashes. The [readiness run](../runs/proof/readiness/readiness.json) used the rebuilt index and unchanged initialization on the local branch. Software, real-input batch materialization and CUDA checks at widths 4 and 8 passed. Real-data clearance and authorization remain blocked. Optimizer capacity is unverified. The frozen and scripted results below do not measure learned performance.

- The [overlap scan](../runs/corpus_5j/audit/cross.json) reported no flags. A separate [unit comparison](../runs/proof/unit_overlap.json) examined 47,094 cross-split replay pairs. It found no equal normalized texts, equal token sequences, whole-word containment or word-trigram Jaccard similarities of 0.8 or higher. These checks do not rule out semantic overlap.
- The [source reconstruction](../runs/proof/source_summary.json) verified all 106,864 selected natural-language documents and 31,105,598 token IDs from 16 local files across five providers. The row register hash matched the earlier one. Reproduction of content does not establish permission to use it.
- The [full loader](../runs/proof/live.json) checked all 97,664 windows at widths 4 and 8, covering 100,007,936 physical positions. The four head totals and source counts matched [accounting](../runs/proof/accounting.json). The [frozen diagnostic](../runs/proof/frozen.json) used zero updates.
- The [validation monitor](../runs/proof/monitor.json) covered 1,845 documents and 555,242 targets. It rejected a partial first measurement, equal-size duplication and reordering. The [synthetic rehearsal](../runs/proof/rehearsal.json) completed 44 restarts across 36 validation events.
- On 512 development worlds the [public solver](../runs/proof/goal_use.json) reached 512 joint successes. Question omission and length alone each reached zero. The [controls](../runs/proof/controls.json) and [promotion checks](../runs/proof/promotions.json) covered 39 cells and 55 scripted controller paths. The [lesson checks](../runs/proof/teaching.json) covered 2,496 pairs across all 39 cells. Retention calibration and all seven feedback scenarios ran again.
- The focused [CPU run](../runs/proof/regression.log) passed 172 tests with five deselections. Two [GPU tests](../runs/proof/gpu.log), Ruff and the npm scaffold passed. The selection omits confirmation, authorization and export paths and separates GPU tests. The package has no typecheck or build scripts.

### Candidate pins

| Local object | SHA-256 |
| --- | --- |
| [Review manifest](../runs/corpus_5j/manifest.json) | `8755b6fe285c77917a301de6cae01bf32c7064b7542263f1dad43ed69da4eec5` |
| Review inventory bytes | `0d5b89e1d696dae5df40497ae86749e49c54e56f39c838f535b263a10b320342` |
| Evaluation plan | `d127fdfa7bd007734fcf64f6b0c0749dbd93dbf35d43647ed65b86d12c1581eb` |
| Technical evidence | `253d11cd0f1b6fecc8ae2392e54f39f479e1340cfb07eca0bb1ef980ee2f2844` |

## Review boundary

1. Independently verify the new original-ID request, forward-only origin, deduplication and family assignments. Confirm provider permissions and attribution, the article opening and near-pair findings, and document a disposition for the earlier indirect access [incident](PHASE5H.md). The read-only audit and local digests provide technical evidence only.
2. Record the owner's exposure and retention decisions. Integrate the outstanding dependencies and rebuild with independently authenticated inputs under a separately reviewed release contract. This review-only schema cannot be promoted by adding a signature file. Rerun the checks against the integrated package and review its new pins.
3. Require independent release review and separate owner authorization before any pilot. No optimizer steps, live updates, sealed generation or reservation, external benchmark evaluation, approval or grant occurred.

## Reproduction

Use a fresh worktree at implementation `71097dfda68876ffbc9ea6984fad64d8e5e8ed9e` and new ignored output paths. The commands below use the recorded local inputs. The 5G index is only the historical workshop comparator. The 5H manifest pins the unchanged corpus files. The command named `live5b` is the CPU loader and collator replay. It never creates a learner.

```powershell
$ErrorActionPreference='Stop'
$py='G:/dev-slm/.venv/Scripts/python.exe'
$parent='G:/dev-slm-5h/runs/corpus_5h_final'
$audit='G:/dev-slm-source5i/runs/provenance'
$request='G:/dev-slm-5i/runs/proof/unit_request.json'
$idx='runs/recheck_corpus_5j'
$p='runs/recheck_proof'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if($LASTEXITCODE){throw 'isolation'}
& $py -B -m dev_slm.data.replay5j $parent $idx $request $audit $p
& $py -B -m dev_slm.data.overlap $idx
& $py -B -m dev_slm.data.freeze $idx $p --review-only --inventory-sha256 0d5b89e1d696dae5df40497ae86749e49c54e56f39c838f535b263a10b320342
& $py -B tests/audit5j.py $idx $p $request $audit
& $py -B tests/rehearsal5h.py $idx G:/dev-slm $p
& $py -B -m dev_slm.train.scenarios "$p/feedback"
& $py -B -m dev_slm.train.lessons5b $idx "$p/matrix.json"
& $py -B tests/promotions5h.py $idx $p
& $py -B tests/goal5h.py $idx "$p/goal_use.json"
& $py -B tests/calibrate5h.py "$p/calibration.json"
& $py -B tests/audit5d.py $idx "$p/teaching.json"
& $py -B -m dev_slm.data.scorecard G:/dev-slm-5g/runs/corpus_5g $idx "$p/scorecard.json"
& $py -B -m dev_slm.train.live5b $idx $p --workers 5
& $py -B -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --assets G:/dev-slm --index $idx --out "$p/readiness"
& $py -B -m dev_slm.train.frozen5b $idx G:/dev-slm "$p/frozen.json"
& $py -B -m pytest tests/test_phase5i.py tests/test_phase5c.py tests/test_phase5e.py tests/test_phase5f.py tests/test_unified_2m.py tests/test_phase5b.py tests/test_phase5d.py tests/test_phase5g.py tests/test_phase5h.py tests/test_review5h.py tests/test_development_integration.py tests/test_development_worlds.py tests/test_signal5b.py tests/test_source5i.py tests/test_phase5j.py -m "not gpu" -k "not plan_guard_does_not_generate_confirmation and not bad_feedback_and_drift and not owner_scope_and_fence and not export_only_recovery" --tb=short
& $py -B -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu --tb=short
& $py -B -m ruff check .
npm test
& $py -B -m dev_slm.train.refinement $idx $p $parent
```

The commands reproduce the primary technical checks. For the additional local evidence, the [transformation script](../runs/proof/sources.py) uses the same five provider reconstructions as 5I with the new index path. The [register script](../runs/proof/register.py) checks those counts and links to the new request. The [individual comparisons](../runs/proof/unitscan.py) take index and proof arguments. The [placement calculation](../runs/proof/placement.py) and [compact summary](../runs/proof/summary.py) use local paths. Retarget local input and output paths for any rerun. Preserve the original evidence. Technical report hashes vary with runtime measurements and the additional local artifacts.
