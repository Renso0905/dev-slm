# Phase 5Q · Integrated curriculum and final dataset allocation

17 December 2026 · Issue 46 · **Review candidate. Architecture frozen. Phase 6 on hold.**

[Allocation](../configs/phase5q_allocation.json) · [Scorecard](../reports/unified_2m_phase5q.json) · [Delivery code](../curriculum5q/delivery.py) · [Tests](../tests/test_phase5q.py)

The pilot is intended to test whether a small learner can read instructions, relate unfamiliar items and use information outside its weights. Keep the ordinary language and adaptive curriculum intact. Spend roughly half of the former replay allowance on new [5L experiences](PHASE5L.md), including changing records, requests for clarification, conflicts and consequences. The model, loss functions, retrieval policy, fixed validation population and skill promotion rules stay frozen.

## Allocation for review

I chose the [5P](PHASE5P.md) 977-window replay alternative because the existing forward collection has only 234 training groups. At the old allocation each appeared 135–136 times. The new allocation uses each group 67–68 times and preserves all six suites. Repetition remains substantial, especially for the single intraverbal training group. Additional independently verified material would be preferable before expanding replay.

| Delivered purpose | Windows | Next-token targets in the no-feedback run |
| --- | ---: | ---: |
| Natural English | 24,416 | 22,963,756 |
| Dialogue | 9,767 | 9,457,551 |
| Naming and discrimination | 9,766 | 9,412,580 |
| Relations | 14,650 | 14,223,881 |
| External evidence | 14,650 | 14,201,202 |
| Actions | 9,766 | 9,516,638 |
| Conventions | 7,813 | 7,568,789 |
| Abstraction | 4,883 | 4,741,480 |
| Forward replay | 977 | 969,871 |
| Workshop | 976 | 928,301 |
| **Total** | **97,664** | **93,984,049** |

The budget is 3,052 planned updates × 32 windows × 1,024 positions, or **100,007,936 physical positions**. The no-feedback schedule includes 96,303,569 content tokens, 390,656 register positions and 3,313,711 padding positions. It scores 41,398 fewer next-token targets than 5J. Replay is 1.0004% of windows, 1.0334% of content and 1.0320% of next-token targets. Use the physical budget for comparisons. Independent sequences also cost compute. The collator reports 119,539,495 positions at width eight and 118,813,234 at width four including extra segment passes. These counts do not predict GPU peak memory or elapsed time.

### How lessons are selected

1. The frozen controller plans 32 windows before any material is read. Its nine original counters still include 1,953 replay addresses. The separate 5Q ledger records **ten actual sources**. Future training telemetry must use the delivered ledger for source attribution.
2. Retain every other original replay address starting at the first. Move the first 977 whole balanced packs there in their original order. The [allocator](../curriculum5q/allocation.py) checks the rolling 2% ceiling, 1,536-position chain spacing, group membership and use counts. All 1,002 training units come from the pinned [5J](PHASE5J.md) projection. All 47 reserved units remain excluded. The local ledger records both the destination slot and original pack.
3. Use the other 976 windows for workshop lessons, distributed 97, 147, 244, 244 and 244 across the five phases. Keep the planned prefix layout, memory flag and all 61,528 adaptive slots. Each workshop observation matches a skill and difficulty actually delivered within the same update, including any prerequisite substitution. The selection favors underused eligible combinations and pack fit. No extra observation can promote a skill or satisfy a retention review.
4. Choose one reproducible variant per eligible family from the 20,000 training families. Never repeat a family within a trajectory. Leave all 1,000 reserved workshop texts out. At most one book appears per workshop window. Each trailing observation is an independent causal sequence with its own EOS, no memory, no cross-boundary labels and no new register block. The loader preserves other rows' independent segments in mixed batches.
5. The tentative update returns the original plan, actual source ledger, real prepared batches and a separate family cursor. Discard both tentative states after failure. Store the cursor with the controller digest and compare against a separately trusted snapshot digest on resume. The checks detect drift against that pin. They do not authenticate a replacement pin presented alongside altered data.

### Evidence and limits

- Two fresh [builds](../curriculum5q/build.py) matched byte for byte. Each exercised seven synthetic paths covering 3,052 updates apiece. They selected 3,308–3,336 workshop families. The no-feedback case used 3,324 families, 26 skill and difficulty combinations, and no level-two lessons. Synthetic passes used 3,331 families across all 39 combinations. The saved schedule describes the no-feedback path. Future choices depend on actual controller history. Family diversity does not establish template or semantic independence.
- The [full CPU replay](../curriculum5q/live.py) materialized every no-feedback window, checking 12,208 batches of eight and 24,416 of four. All four target totals agree with the ledger at both widths. The original eight non-replay sources retain their individual target counts. There were 24,416 prefix windows and 52,251 memory-enabled windows. All 27,780 dependent events had the required evidence. All 510 workshop book cases included the current location and a matched alternative. Evidence availability does not establish reasoning or learned navigation.
- The [promoted-path rehearsal](../curriculum5q/rehearse.py) independently regenerated and checked the 976 workshop rows, including all 510 book cases. At 22 update boundaries across all five phases the real tentative sampler matched the restored family selection, source charges, inputs and labels at both widths. This covers data continuation. A training journal, optimizer recovery, GPU capacity and all possible future feedback combinations remain untested here.
- The [verifier](../curriculum5q/report.py) matched the 58 parent files, 98 package files, workshop inventory, tokenizer and initial checkpoint. The monitor remains 1,845 documents and 555,242 targets with the same ordered and tensor digests. Neither parent candidate was modified. The current evidence uses the existing local forward projection and workshop catalog. No external benchmark, private generation, reservation, learner inference, optimizer step, approval or grant was used for 5Q.

## Decision before training

This is a held data interface. Its identity method rejects launch. It is separate from the live training entry point. Keep the original nine-source pilot pinned until a new release can commit both cursors and recover the ten-source ledger. A future integration should recheck hardware, optimizer capacity, resumability and package-bound evidence using the reviewed allocation. Keep the staged retention rule pending owner review.

Independent review still needs to address the [5H access incident](PHASE5H.md), forward provenance and exclusions, source permissions, privacy, near duplicates, and the remaining replay concentration. The owner should ratify the allocation and retention policy. Benchmark V2 still has the [crowded-catalog limitation](PHASE5P.md) and requires a separate evaluation decision and custody. Code review alone cannot approve the data, authorize training or open Phase 6.

## Reproduce on the local Windows host

Start in the repository root with the pinned inputs. Choose an unused output directory. All raw records, schedules and local evidence stay under ignored paths. The final command compares with the tracked scorecard. The optional `--write` flag on that command replaces the scorecard for a newly reviewed submission.

```powershell
$ErrorActionPreference='Stop'
$py='G:/dev-slm/.venv/Scripts/python.exe'
$j='G:/dev-slm-5j/runs/corpus_5j'
$l='G:/dev-slm-5l/runs/workshop_5l'
$tok='G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$ck='G:/dev-slm/checkpoints/unified_2m/initial.pt'
$p='runs/fresh5q'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:OMP_NUM_THREADS='2'
$env:RAYON_NUM_THREADS='2'
function Invoke-CurriculumCheck {
    & $py -B -u @args
    if ($LASTEXITCODE) { throw 'Curriculum verification failed' }
}
Invoke-CurriculumCheck -c "import sys; assert sys.modules['entailment_lab'] is None"
Invoke-CurriculumCheck -m pytest tests/test_phase5q.py
Invoke-CurriculumCheck -m curriculum5q.build $j $l "$p/candidate"
Invoke-CurriculumCheck -m curriculum5q.build $j $l "$p/replica"
Invoke-CurriculumCheck -m curriculum5q.live $j $l $tok "$p/live.json" --workers 5
Invoke-CurriculumCheck -m curriculum5q.rehearse $j $l $tok "$p/rehearsal.json"
Invoke-CurriculumCheck -m curriculum5q.report $j $l $tok $ck $p
```

The candidate manifest SHA-256 is `3cc5126e805a6be8c07b5723f86c12e5aef547fdeb979acc36505f634a6cc4e1`. Reviewers should obtain trusted pins independently. No dataset, weights or authorization are included in the repository.
