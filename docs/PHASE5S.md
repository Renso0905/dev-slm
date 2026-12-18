# Phase 5S · Benchmark V2 and bounded retrieval

17 December 2026 · Issue 46 · **Public protocol finalized for review. Architecture frozen. Phase 6 on hold.**

[Protocol](../configs/phase5s.json) · [Final search pins](../configs/phase5s_final.json) · [Verified scorecard](../reports/unified_2m_phase5s.json) · [Public evaluator](../benchmark5s/final.py) · [Tests](../tests/test_phase5s.py)

The research question is whether a frozen learner can read instructions, combine new information, and change its answer when the relevant facts or goal change. Benchmark V2 separates a failure to find the records from a failure to reason with them. Search here is fixed software. The learner never chooses its own searches.

### What changed

The [5P investigation](PHASE5P.md) found that earlier hits could consume the reader's space before a necessary link was retrieved. The new [search](../benchmark5s/linked.py) uses the publication, section headings and subject terms in the visible question. It builds a separate index over records the reader may currently access. Rare words shared by the question and a document help select the next section. Terms from the leading record can then retrieve another link.

Each lookup returns at most eight candidates. The [packer](../benchmark5s/search.py) can replace earlier choices, prioritizing coverage of distinct requested sections and then distinctive or connected records. It packs only complete spans. A final lookup can include unmarked alternatives from another publication. The four-call and 96-source-token limits apply to the final delivery process. Indexing reads the permitted catalog and costs time. The reader receives only the prompt and the packed evidence. Search has no expected answers, alternative answers, hidden links, required keys, or sibling identifiers.

For example, a request may name a person. A receipt connects the person to a parcel, a dispatch notice connects the parcel to a vehicle, and an arrival notice identifies the vehicle's destination. The reader still needs to combine the records. An alternative destination under a different publication should leave the answer unchanged.

This implementation applies to the benchmark. The historical evaluator, training retrieval, 5Q allocation, model and 5R optimizer settings remain unchanged. The 98-file package fingerprint and zero-step checkpoint were checked again. There were zero optimizer steps, no external benchmark access, no private generation or reservation and no authorization.

## Results

**Public panel.** All 436 turns were captured separately for a text-only script and the pinned zero-step checkpoint. A second text interpreter checked the expected responses. Both use only the rendered evidence for their answers. The model generated freely before the separate two-choice ranking diagnostic. The recorded delivery, trace, authorization scope and token packing were reconstructed on replay.

| Result | Scripted reference | Frozen initialization |
| --- | ---: | ---: |
| Correct free responses | 436/436 | 0/436 |
| All six fixed-search turns correct with support | 16/16 | 0/16 |
| All six supplied turns correct with support | 16/16 | 0/16 |
| Two-choice ranking, diagnostic only | — | 96/192 |

The frozen model returned 436 empty free replies. Forced ranking was at chance. During repair, each reader sees its own last reply. The length-only control therefore changed credit on seven repair turns, scoring 107/320 with scripted history and 106/320 with frozen-model history. It completed zero six-turn sets in both cases. All other control totals matched.

The 16 situations contain 320 original turns and 116 intervention probes. The primary unit is one situation. All six fixed-search replies must be correct with complete current support. The six turns cover the original question, a paraphrase, a new goal, an edited fact, an edited rule and an irrelevant change. Each has a matched supplied-evidence comparison. Local reading, direct lookup, abstention, clarification, restoration, contradiction, stale information, perspective and rule-combination checks remain separate. A missing answer, malformed reply or timeout earns no credit. A retrieval miss stays in the denominator, including a lucky correct guess. A missing record of an attempt, scope breach, missing supplied proof or unresolved oracle disagreement invalidates the run.

**Retrieval only.** A complete set below means all needed records reached the reader across all six turns. It does not measure whether the model answered correctly. The same public interventions and tokenizer were used in both columns.

| Permitted shelf | Previous fixed library | Final linked lookup |
| --- | ---: | ---: |
| Original | 16/16 | 16/16 |
| Same publication, notices first | 6/16 | 16/16 |
| Same publication, notices last | 6/16 | 16/16 |
| Same publication and sections | 4/16 | 16/16 |
| Same publication, sections and month | 4/16 | 16/16 |

All 512 checks in the final [pressure test](../benchmark5s/pressure.py) had full support. This includes the five 96-turn conditions and 16 base questions at each of 256 and 2,048 unrelated additions. The same-month condition needed record replacement on 96/96 turns. Goal edits left all six-turn groups' original and changed-goal pools identical. The larger catalog still has indexing cost. Its median final-policy end-to-end time was 633 ms per turn excluding inference.

### What the first solution missed

The first revision balanced headings but did not follow the subject. I used the competing-chain failures to design the linked policy. The follow-up compared all three policies and rotated the requested subject across every chain in 12 additional public catalogs. Each rotated name was three letters, with the same wording, filing format and date for every chain. The 144 rotations are related probes across 12 catalogs. Do not count them as 144 independent families.

| Additional public support probes | Previous | Heading coverage | Subject-linked |
| --- | ---: | ---: | ---: |
| Repeated notices | 2/24 | 24/24 | 24/24 |
| Varied notices | 2/24 | 24/24 | 24/24 |
| Five competing chains | 3/24 | 20/24 | 24/24 |
| Twelve competing chains | 0/24 | 4/24 | 24/24 |
| Rotate through every subject | 1/144 | 2/144 | 144/144 |

The [follow-up](../benchmark5s/crowd.py) preserved the public reader inputs in all 436 comparisons. It also passed 960 foreign-record comparisons and 240 reversed-catalog comparisons. Both search variants rejected stale reads, altered packed IDs and unauthorized scopes. Retrieval results repeated with identical non-timing traces.

**Calendar limit.** When the *same* subject occurred in twelve months with otherwise indistinguishable headings, the linked reader received the full proof only 9/144 times. Five misses came from candidate selection alone, 35 from packing alone and 95 from both. For catalogs with explicit single-year monthly validity, the separate [calendar adapter](../benchmark5s/limits.py) derives the requested month and each record's active interval before indexing. That intervention achieved 144/144. It declines ambiguous dates and pre-existing validity restrictions. Keep the intervention separate from the main benchmark, where the learner must notice obsolete facts. The 9/144 result remains the prose-only limit. No general claim about unstructured documents or calendar reasoning follows.

## Safeguards and limits

- The [challenge](../benchmark5s/challenge.py) exercises 14 shortcut readers. None completed a fixed or supplied six-turn set. The header-only control completed zero of 64 matched pairs. The checks also cover 480 necessary-link interventions, 1,152 orientation checks, four perspective triples, and both changes in signal and changes in evidence.
- Physical removal of each of 40 required spans triggered missing support. With a deliberately correct search answer for every situation, the unsupported primary score fell to 0/16 and the raw score remained 16/16. Invalid and timeout mutations retained all 436 trials. Resume after 386 public script responses reproduced all non-timing fields, including the actual prior reply on the clarification turn.
- Two [exposure scans](../benchmark5s/exposure.py) covered 360,575 candidate units and 111,204,185 token positions from 5J and 5L. They checked the final scripted delivery, including 9,320 distinct 32-token spans. The defined direct overlap screen found no flags. The broader screen retained 43 possible relatives, 129 known role examples and one explicit equality example. The 80 core analogy turns use related practice. Structural novelty elsewhere remains unverified. The extra retrieval stress material has no learner score.
- This is a public development panel with one family per cell. It receives no confidence interval and contributes no private test families. The software author ran these checks. Independent review, exposure adjudication and custody remain outstanding. No evidence here establishes trained performance.

## Independent study design

The [analysis](../benchmark5s/analysis.py) accepts anonymous indicators. The planned main comparison has four domains, each with 16 cells and eight independent graph families per cell. Keep every sibling together. Reject common ancestry, missing control rows and failed technical audits. Use 10,000 paired within-cell bootstrap draws, equal domain weights and a new maximum over all 14 controls on each draw. Report the worst domain, raw and supported completion, both access paths and their paired difference. Require the 95% interval for the raw gap to lie above zero before claiming an advantage over the tested shortcuts. Selective responses to relevant and irrelevant changes and a valid audit are also necessary. There is no absolute pass threshold or training gate.

The planned 21,120 automated responses comprise 10,240 core turns, 3,712 intervention probes and 7,168 diagnostics. The 6,144 rankings are separate. Foundation and relational diagnostics report complete families. Acquisition checks use both orders at 0, 1, 2, 4, 8 and 16 demonstrations. The descriptive criterion is the first dose from two onward with at least 80% action accuracy sustained through every later dose. The analysis was exercised on synthetic indicators only. No independent items exist in this submission.

The measured public rate projects to 6.59 GPU-hours including ranking, or 8.24 with 25% planning margin. Variation in answer length, indexing and hardware can change this estimate. No budget is approved.

## Local verification

From this checkout, use the retained local evidence and separately trusted pins. The first commands are read-only with respect to the evidence. The optional full reproduction writes a new ignored folder and runs only public cases with the zero-step initialization. Never point it at the external benchmark.

```powershell
$py='G:/dev-slm/.venv/Scripts/python.exe'
$tok='G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$ck='G:/dev-slm/checkpoints/unified_2m/initial.pt'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:OMP_NUM_THREADS='2'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if ($LASTEXITCODE) { throw 'Isolation failed' }
& $py -B -m pytest tests/test_phase5s.py
& $py -B -m benchmark5s.report runs/check5s/finalized $tok $ck
# Optional fresh public reproduction
& $py -B -m benchmark5s.run $tok $ck G:/dev-slm-5j/runs/corpus_5j G:/dev-slm-5l/runs/workshop_5l runs/fresh5s
```

The public protocol is a research supplement. Keep it outside training feedback, checkpoint selection and the independent assessment. A private study still requires independent authorship, an exposure audit, a committed final checkpoint and separate custody. The earlier 5H incident, data permissions, release and owner decisions remain open. Phase 6 stays on hold.
