# Phase 5O · Benchmark V2 public revision

17 December 2026 · Issue 46 · **Phase 6 remains on hold.**

All four [5N findings](PHASE5N.md) have corresponding changes in the [public 5O evaluator](../benchmark5o/). The measured shortcuts now fail their paired tests. The frozen, untrained model still produces no usable free answers. This rehearsal supports technical review of the instrument. It leaves trained reasoning, independent navigation and discovery of an unfamiliar rule open.

[Verified scorecard](../reports/unified_2m_phase5o.json) · [Public design](PHASE5M_BLUEPRINT.md) · [Local 436-turn review](../runs/repair5o/results/review.md)

## What changed

| Test | 5N result | 5O result |
|---|---:|---:|
| Position and name-link reader, complete search sets | 12/16 | 0/16 |
| Same reader, complete supplied sets | 12/16 | 0/16 |
| Heading-only reader on the original five withholding and request conditions | 80/80 | 64/80 |
| Heading-only reader, both members correct in matched pairs | No matched denominator | 0/64 |
| Different order when only 20 foreign records change contents | 11/16 | 0/16 |
| Different displays for irrelevant-only and restricted-session cases | 8/16 | 0/16 |
| Candidate texts sharing five consecutive words | 5 | 0 |
| Prior lender/borrower role mappings detected | 129 | 129 |

### 1. Require the relation

The [revised forms](../benchmark5o/forms.py) vary the direction of teaching independently in the original and parallel statements. For example, changing “Lee taught Kay” to “Lee learned from Kay” reverses the roles with both names in place. Changing it to “Kay learned from Lee” preserves the roles. The test also distinguishes choosing from refusing one of two services, and hearing from missing one of two reports.

The [challenge suite](../benchmark5o/audit.py) checked 128 combinations of argument order, voice, branch and irrelevant edit in the analogy cases. All 96 meaning-preserving voice rewrites retained the correct result. A position rule now fails 48 of those individual rewrites and passes zero complete crossed groups. All 12 older controls also pass zero search sets and zero supplied sets. Some controls still answer individual questions correctly. The goal is to require the full pattern of responses.

Each of the four perspective cases has a three-way check. The actor's answer must change when what they heard changes. It must stay fixed when the actual weather changes outside their knowledge. All four scripted triples passed. The 960 wording interventions and role crossings reuse public assignments. They cannot increase the independent sample size.

### 2. Require the missing fact or actual disagreement

The reader gets a publication and month. A section can exist but contain only a different month's information. The right request identifies the missing section. An outdated fact can agree with or contradict its replacement. The restoration prompt includes the reader's actual prior reply and the same corrective fact regardless of its success.

For each situation, compare conflict with agreement and with an irrelevant duplicate, then compare missing evidence with complete and harmlessly outdated evidence. These four pairs share the prompt, visible record identities, headings, order and total source-token count within each pair after search and deduplication. A second account has distinct wording so it survives exact deduplication. The scripted control solved all 64 pairs. The heading-only heuristic still succeeds where empty evidence or a repeated heading happens to indicate the right answer. Require both members of each pair and report clarification plus resolution separately.

### 3. Restrict search before ranking

[ScopedLibrary](../benchmark5o/access.py) builds a disposable full-text index from the live authorized rows before computing BM25. It maps hits back to the original catalog and rechecks the revision. Packing still validates the source rows. Both supplied and retrieved paths use the scoped manager. The change applies to the 5O benchmark. The historical library and training package stay unchanged.

The [isolation tests](../benchmark5o/isolation.py) saw identical deliveries in all 32 foreign-catalog additions. All 16 equal-row-count content comparisons preserved visible order and packed IDs. Session, world, edition, grant, time, expiry and obsolete versions were exercised. Foreign and stale packs were rejected. All 40 physical source deletions lost support. Reversing the *permitted* catalog still changed order in 6/16 cases with zero lost support. This sensitivity and the cost of rebuilding an index deserve further study at larger scale.

### 4. Separate practice, combination and unknown novelty

The [exposure screen](../benchmark5o/exposure.py) and [scorer](../benchmark5o/score.py) keep three interpretations separate.

- The 80 core analogy turns use a relationship practiced in the proposed curriculum. The two scans reproduced 129 related 5J loan passages, 64 with opposing voices. This bucket includes the associated control turns.
- The other 240 core turns have unverified structural exposure. The 64 light probes test combining an equality decision with an evidence-based answer. Matching lights keep the answer. Different lights require the other possible result. The general corpus contains an explicit explanation of equality through XNOR. The instruction supplies the rule.
- Independently unfamiliar performance stays null. That claim requires independent lineage and structural review and a future authorized assessment. The checkpoint itself had zero training exposure.

Two scans agreed over 360,575 units and 111,204,185 token positions in the pinned 5J and 5L candidate material, including repeated passages. The screen considered 253 normalized public units and 10,064 distinct 32-ID windows. It found no exact unit, token match, shared five-word or 32-ID span, high word-trigram similarity, eligible containment or matching linked-predicate pattern under the implemented checks. The broader two-input heuristic flagged 46 contexts in 43 texts. Those are retained as possible relatives. The explicit equality example rules out treating equality alone as new. No exhaustive paraphrase or graph-independence clearance follows.

## The final denominator

| Block | Responses | Scripted reader | Initial Unified 2M |
|---|---:|---:|---:|
| Revised core, 20 per situation | 320 | 320 | 0 |
| Agreement, harmless omission and irrelevant duplicate | 48 | 48 | 0 |
| Independent change to actual weather | 4 | 4 | 0 |
| All four light combinations per situation | 64 | 64 | 0 |
| **Total** | **436** | **436** | **0** |

The 16 situations remain the unit of interpretation. The primary core score requires six correct search responses with evidence. The script completed 16/16 and the initial model completed 0/16. The scorer also requires all four light combinations and the unmodified answer for the combined-rule outcome. The script completed 16/16, the checkpoint 0/16. Use `complete_design` for the final light results. The separate ranker selected the same option throughout each situation, giving 96/192 correct. All 436 free replies decoded to empty text and counted as invalid. These measurements cannot establish how a trained learner will behave.

**Recorded design correction.** The first 404 responses included two light assignments per situation. An evaluator-side diagnostic could predict the answer branch from the left light alone on 24/32 turns. The [supplement](../benchmark5o/factorial.py) added exactly the 32 missing combinations on the same frozen checkpoint. No earlier response was dropped or rescored in its favor. Each single light now predicts the branch on 32/64 turns. The full crossing was added after inspecting public results, so it is exploratory. The supplementary run was separate and ordered by situation. Each response used fresh state. The initial 404-turn report is superseded by the files under `results`.

Before capture, six duplicate-report variants displaced a necessary rule and one pair changed order. The revision uses a shorter repeated contest rule and keeps the relevant names and predicates balanced. All required observations fit in the final deliveries. Neither the historical 5M nor 5N evidence was modified.

## Reproduction

The original [5N report](../reports/unified_2m_phase5n.json) reproduced at its recorded SHA-256 first. Implementation commit `d753e1a343bf38c433137717d6c8314a39f9eecf` then reproduced the new scorecard and row review from an indexed checkout. The audit SHA-256 is `0a5d0a8e0f9c35d01ee547a7f76099700724c986a846acded163240b2a65fc93`. The selected CPU regression passed 251 tests with five deselections across GPU and out-of-scope paths. Ruff and the npm scaffold passed. CUDA inference ran separately on the RTX 3080. The two model loops took 449.06 and 33.45 seconds. Peak PyTorch allocation was 26.51 MiB. Timings include overlapping local CPU work.

The second [text reader](../benchmark5o/reader.py) uses the 5N interpreter and receives displayed text. Both readers agreed with the keys on all 436 replies. Other checks covered 480 premise omissions with opposite completions, 1,152 orientation combinations, 160 paired edits, 32 matched goal pairs and 192 display reversals. A copied 296-turn prefix resumed across a repair boundary and reproduced all 404 initial scripted records except timing. The supplement is a separate hash-bound capture. Identity, tamper, incomplete panel, timeout, invalid answer and unsupported guess checks passed.

To verify existing evidence from the 5O worktree, use the pinned captures and unchanged external-suite guard. The recovery test uses a temporary copy.

```powershell
$ErrorActionPreference='Stop'
$py='G:/dev-slm/.venv/Scripts/python.exe'
$p='runs/repair5o'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if($LASTEXITCODE){throw 'isolation'}
$tok='G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$ck='G:/dev-slm/checkpoints/unified_2m/initial.pt'
$old='G:/dev-slm-5m/runs/public_v2b'
& $py -B -m benchmark5o.report $p $tok c3929c02418ed54460e62bb3e053d3bee3d9692479bb9a63e04951d44205159d 48172334475eb89a3e61c460f89f9f4046ec5d09b27936cc281e18e8afa2173b a1512bdb9059e1a8beab86102a3c8f1398cfb1b92fb04603e66170e7ffb55f14
& $py -B -m pytest tests/test_phase5o.py tests/test_phase5n.py tests/test_benchmark_v2.py tests/test_phase5m_blueprint.py
```

For new captures use a fresh ignored directory. The recorder permits the scripted control and the pinned zero-step checkpoint. Keep the independently recorded digests of each new response log and supplement. Timing changes their bytes. Pass those three new digests to the report command above with `--write` once and omit the switch for comparison.

```powershell
$p='runs/repair5o_reproduction'
New-Item -ItemType Directory "$p/full1","$p/full2","$p/results"
& $py -B -m challenge5n.report G:/dev-slm-5n/runs/challenge5n $old $tok 00f31cccab1cd35eb04e8467ba969679639af8034957cbc1b583d695f1f42a27 *> "$p/baseline.log"
if ($LASTEXITCODE) { throw 'Baseline replay failed' }
& $py -B -m benchmark5o.record $tok "$p/reference"
if ($LASTEXITCODE) { throw 'Reference failed' }
& $py -B -m benchmark5o.record $tok "$p/initial" --initial $ck --device cuda
if ($LASTEXITCODE) { throw 'Capture failed' }
& $py -B -m benchmark5o.factorial $p $tok $ck
if ($LASTEXITCODE) { throw 'Supplement failed' }
foreach ($folder in 'full1','full2') {
    & $py -B -m benchmark5o.exposure $tok G:/dev-slm-5j/runs/corpus_5j G:/dev-slm-5l/runs/workshop_5l "$p/$folder"
    if ($LASTEXITCODE) { throw 'Exposure scan failed' }
}
```

**Disposition.** The tested corrections are ready for independent technical review. I implemented the revision and ran the challenge checks. Independent release approval remains outstanding. The panel remains public and retired from training and confirmation. One example per cell cannot support a within-cell uncertainty estimate. The next review should examine remaining structural exposure, larger-catalog isolation and cost, preregistration, and the earlier incident. No private material, training step, release authorization or Phase 6 launch occurred.
