# Phase 5P · Protocol and readiness review

17 December 2026 · Issue 46 · **Hold Phase 6. Keep the V2 protocol open.**

**Recommendation.** Use Benchmark V2 as a research supplement. The small public test is reproducible and a larger study looks affordable with small catalogs. The current search system loses evidence when several documents share the same filing details. Resolve that problem or narrow the intended claim before freezing an independent assessment. Preserve the existing curriculum controller, development metric and legacy reporting separately.

[Proposed protocol](../configs/phase5p_review.json) · [Technical scorecard](../reports/unified_2m_phase5p.json) · [Search diagnosis](../reports/unified_2m_phase5p_diagnosis.json) · [Reproduction tools](../protocol5p/)

## A result that matters for the hypothesis

A learner cannot reason from a record it never received. We therefore measured **whether all required evidence reached the reader together**, using the real 5O index and token packing. Each number below counts situations that had full support across all six related turns. Every search had the same four-call, 96-source-ID budget.

| Permitted catalog | Current question | Add visible section names | Add sections and month |
|---|---:|---:|---:|
| Original public catalog | 16/16 | 16/16 | 16/16 |
| 12 notices under the same publication, inserted first | 6/16 | 16/16 | 16/16 |
| Same notices, inserted last | 6/16 | 16/16 | 16/16 |
| 12 notices also sharing the section names | 4/16 | 5/16 | 16/16 |
| Notices also sharing the month | **4/16** | **4/16** | **4/16** |

The comparison used 1,440 search reads per pass. The alternative queries were exploratory and used only information visible in the user prompt. They did not replace the official policy. The last two cases use synthetic staff notices outside the reader's normal grammar. We report evidence availability alone for them. They have no learner score. The added month cue recovered evidence when notices were undated but increased the number of required links absent from candidate lists from 30 to 54 in the hardest condition. There is no basis here for adopting it universally.

In the last row the current policy missed support on 72 of 96 turns. [Candidate tracing](../tests/diagnose5p.py) found 48 cases where all needed records were candidates but at least one was left out of the final window, six where all missing records never became candidates, and 18 with both problems. The required records alone fit within 96 IDs every time. The current [search code](../dev_slm/memory/library.py) limits candidates and packs each call's top records into the remaining budget. Decisions early in a search can leave too little room for a later link.

**Next technical experiment.** Compare the fixed policy against a policy that keeps a small working set of candidates and can replace redundant records as new evidence arrives. Measure missing candidates and packing failures separately. Keep the same budgets, scoped index, matched goals, dates, unmarked distractors and unanswerable controls. Test new public material before selecting a policy. Never use private keys or required-record labels to choose the reader's inputs. This is a test of fixed retrieval. Learned search remains a separate study.

More unrelated material alone did little damage. All 16 base questions retained support after adding 256 and 2,048 unrelated entries. For 2,048 additions the median indexed read took about 126 ms. Publication, indexing, search and packing together took about 612 ms per case on the first pass and 617 ms on the second. These figures exclude model inference. In 640 foreign-catalog comparisons per pass, the authorized rankings, candidate traces and packed IDs stayed identical. Scope isolation held even where competing **permitted** records caused misses.

## Proposed analysis before any private assignment

1. **Keep the family intact.** Four independently authored domains each have 16 operation, depth and surface cells with eight independent families per cell. All siblings, orderings and editions of one graph travel together. Do not count public mutations or additional turns as new families. If graphs share an ancestor, stop and redesign the sample or cluster at that ancestor.
2. **Balance nuisance cues.** The [design check](../protocol5p/analysis.py) shows how eight replicates can balance every pair among six binary presentation factors. It covers all 64 patterns when pooled across 16 domain by depth by surface cells for one operation. Eight replicates cannot realize the entire six-factor crossing within one cell. Use complete public mutation checks for higher-order interactions and have the custodian verify the actual design separately.
3. **Score supported completion first.** Require all six fixed-search free answers to be correct with active support. Keep misses, timeouts and invalid replies in the denominator. Show raw search, supported supply, both together, every base/edit pair, full information handling, perspective triples, all four signal cases plus anchor, and false abstention among answerable turns. Publish cost separately. A ranker never rescues an invalid reply.
4. **Predeclare the comparison.** Report the equal-domain mean, worst domain and paired fixed-minus-supplied difference. Resample whole families within cells 10,000 times. In every draw select the largest macro raw score across 14 locked shortcut controls. Require the lower endpoint of the two-sided 95% percentile interval for the paired raw gap to exceed zero before claiming evidence beyond those shortcuts. Also require a valid audit and selective responses to relevant versus irrelevant changes. If only supply succeeds, restrict the conclusion to reasoning with supplied information.
5. **Protect the denominator.** Require complete logs, zero scope breaches, zero unresolved oracle disagreements and support on the supplied path. Invalid evidence handling stops the report. Ordinary retrieval misses are scored failures. [5O's public fixture](../benchmark5o/score.py) currently stops on a retrieval miss. A future private evaluator must separate that fixture check from scoring before lock. The new pressure checks preserve all misses.
6. **Keep claims limited.** No absolute usefulness, deployment or training threshold follows from an untrained model and a scripted reader. The public panel has only one example per cell. Its scores receive no confidence interval. The 512-family analysis in the report uses synthetic binary outcomes solely to verify the estimator. No private assignment was made.

## Compute and workload decision

| Component | Proposed responses |
|---|---:|
| 512 families × 20 original turns | 10,240 |
| Seven 5O probes for each family | 3,584 |
| Reality change in 128 perspective cases | 128 |
| Foundation, relational and acquisition diagnostics | 7,168 |
| **Total automated** | **21,120** |

The [original blueprint](PHASE5M_BLUEPRINT.md) estimated 17,408. The expanded proposal adds 3,712 turns. The optional 256 explanation responses remain separate. The 6,144 two-choice ranking diagnostics are charged for compute only. The extra diagnostic panels are prospective.

The 436-turn 5O timings imply **6.33 GPU-hours** at the mean response rate including ranking. Adding a 25% planning margin gives **7.91 hours**. Substituting the observed 95th-percentile response latency for every response gives **9.07 hours** including margin. Charging the observed 2,048-entry setup difference on all non-local core turns instead gives **10.73 hours** including margin. These planning scenarios use observed timings and do not estimate statistical bounds. They exclude training and human review. A proposed 10-hour single-GPU envelope looks plausible for small catalogs. The owner has approved no budget. Measure a representative large-catalog mix before committing to it.

## Pilot readiness is a separate decision

| Record | What was checked | Outstanding decision |
|---|---|---|
| 5H isolation incident | The two pinned manifests match on 56/57 file digests. Only the evaluation plan differs. 52 entries match the 5J manifest. | Independent reviewer to assess the preliminary filter import and item-construction helper, exposure and remediation. The manifest comparison cannot prove absence of influence. |
| [5J forward replay](PHASE5J.md) | Reconstructed the 1,049 retained units from the saved trace and projection, checked all 1,953 replay slots and masks, and matched the 1,845-document, 555,242-target monitor. | Authenticate the **5J** original-ID request, exclusions, duplicate and split assignments independently. Review provider use, attribution, privacy, the article openings and the near pair. |
| Replay and retention | 234 training groups appear 135–136 times each. Only one intraverbal group is available per split. The staged rule uses a 1,024-family baseline and a 64-family screen. | Prefer additional verified families. If unavailable, cost a 977-window alternative near 1% with explicit replacement sources before deciding. Preserve the current staged five-point rule pending owner review of global blocking. |
| [5K](PHASE5K.md) and [5L](PHASE5L.md) | The capability design matched. The workshop verifier reconstructed 40,000 training and 1,000 validation observations with 59,996 external book records. | Decide on offline-only exclusion or explicit integration. Integration needs new schedules, boundaries, labels, accounting, recovery and loader evidence. |
| [5O public rehearsal](PHASE5O.md) | The frozen logs replayed byte for byte. The scripted reader scored 436/436. The zero-step checkpoint scored 0/436 free and 96/192 ranked. No new GPU inference was needed. | Independent custody, exposure and semantic review, sampling and search policy. The earlier 129 role examples, 43 possible related texts and explicit equality example still preclude an unrestricted novelty claim. |
| Integrated release | Verified 58 candidate files, 98 package files and 36 supporting reports. The 5J record has software and hardware passes, blocked data and authorization, and unverified optimizer capacity. | Build and recheck a separate release after dependencies and decisions are settled. Require independent approval and separate owner authorization. The review-only schema cannot be authorized by attaching a grant. |

The 5J sensitivity model estimated a 27.8% single-comparison veto probability at a true five-point decline, and 98.6% for at least one veto among 13 **independent** comparisons. Dependence changes that estimate. The threshold applies to measured rates. No retention or replay settings changed here.

## Reproduction and limits

Implementation `f988ac2a10cb74589a0efa67e3e63db8182b3fb2` reviews the 5O tree at `f3658ddab316224a12537358ff045005bccc7dec`. The technical evidence fingerprint is `756edc446189e6a1cb77a2221f5e5529f712c4dbe5e8ba0628cffe67d4da8f78`. It binds the review packet and supporting files. It does not identify an authorized release. Timing affects new fingerprints. The incident comparison reads local manifests. Source reconstruction uses existing forward-only evidence. The external benchmark was neither opened nor executed.

From this worktree, verify the original evidence, then optionally create a fresh public run at an unused path. The runner calls only public and offline checks. It leaves the supplied worktrees untouched. Preserve output digests separately.

```powershell
$py='G:/dev-slm/.venv/Scripts/python.exe'
$tok='G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='2'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -m protocol5p.report runs/protocol5p G:/
& $py -B -m pytest tests/test_phase5p.py
& $py -B -u -m protocol5p.run runs/fresh5p G:/
if ($LASTEXITCODE) { throw 'Review failed' }
& $py -B tests/diagnose5p.py runs/fresh5p $tok
```

A second end-to-end run in a fresh directory reproduced the response review, source checks, non-timing search results, candidate diagnosis and statistical example. Its large-catalog estimate was 10.87 hours. The selected CPU regression passed 263 tests with five deselections for GPU and out-of-scope paths. Ruff and the npm scaffold passed. The technical review has no independent release authority. No private generation, optimizer update, live pilot, approval, grant or Phase 6 action occurred.
