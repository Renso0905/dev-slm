# Phase 5L · Learning from observations and external records

Issue 46 · **Hold Phase 6** · Local experience generator `workshop-5l.3`

The [5K specification](PHASE5K.md) asks whether a learner can use information outside its weights. This implementation supplies experiences for that investigation. The learner would see ordinary language, events, instructions, corrections, attempted actions and their observable consequences. A separate book can hold the one fact that changes between otherwise identical situations.

[Technical report](../reports/unified_2m_phase5l.json) · [Local manifest](../runs/workshop_5l/manifest.json) · [234 training examples with records](../runs/workshop_5l/samples.md) · [Per-row lineage](../runs/workshop_5l/lineage.jsonl)

**Scope.** This is an offline review candidate. The existing pilot, 5J corpus, model, training objectives, evaluation protocol and 5K criteria are unchanged. No project optimization, external benchmark access, confirmation generation or reservation, approval or grant occurred. Do not mix these experiences into the 5J inventory. No real learner has used them.

## What the experience looks like

In one session a person brings a supply request to a desk. They distinguish the group's code from another group's ticket, find the current directory and collect the materials from the indicated bin. An activity follows. In a matched second account, the two directory entries exchange bin assignments. The visible request stays the same and the name used in the observable collection event changes. The reader sees no label identifying which entry is correct.

Other visitors can find a slip with sufficient information and skip the directory. A person with two indistinguishable folders requests the missing name and files the document once it is supplied. Someone facing two equally dated notices holds the document for review. These are observed behaviors. The present software still chooses retrieval terms, calls and packing. The observations cannot establish that a learner can plan a search, express uncertainty or reason independently.

### Experience supply

The [activities](../tools/experience5l/lessons.py) and [generator](../tools/experience5l/generator.py) cover the thirteen controller skills at three difficulty levels. I used the provisional total of 40,000 training observations and assigned each skill to one category for accounting. The adaptive controller retains its existing allocation. The level controls the challenge within a scene. It does not represent an observed developmental stage.

| Focus | Controller skills | Training texts | Paired families |
|---|---|---:|---:|
| Identity and labels | Symbols, naming | 5,000 | 2,500 |
| Categorization and association | Discrimination, arbitrary | 5,000 | 2,500 |
| Relations | Inverse, composition | 8,000 | 4,000 |
| Sequence, space and measurement | Observable | 5,000 | 2,500 |
| New operations | Acquisition | 5,000 | 2,500 |
| Memory and changing links | Network | 4,000 | 2,000 |
| Actions and consequences | Function, context | 4,000 | 2,000 |
| Mixed abstraction | Analogy, perspective | 4,000 | 2,000 |
| **Total** | **39 skill and level combinations** | **40,000** | **20,000** |

I allocated 2,000 observations each to analogy and perspective and 4,000 to network. Memory occurs throughout the catalog. The separate [field reports](../tools/experience5l/visits.py) reserve 500 whole families, or 1,000 texts. Every skill and level and each eligible source pool has at least a 2% family reservation. The reports use their own narrative form and invented labels. They are reserved reading material with no associated memory books. Their genre difference is a possible split cue. Keep them separate from the fixed English monitor and from all future independent tests.

- **Relations.** Observe a single direction or multiple adjacent facts. Reorder links and include forks, missing observations and differences that do not license transitivity. Never append the derived endpoint as a training solution.
- **Consequences.** Show a paired or reversed signal convention and an observed result at one anchor. A later rewire can change that result. Leave the action on the related signal unpracticed.
- **Learning new rules.** Observe 8, 4 or 2 independent moves on a numbered track. Local words can encode forward steps, scaling or backward steps. Randomize which word appears first. No composed answer is supplied.
- **Communication.** Include naming, swaps, labels with common prefixes, role changes and differences in who saw a move. Mix requests with descriptions and logs. These authored templates cannot substitute for the ordinary English and dialogue sources.

### How much is distinct

All 41,000 texts and token sequences are distinct. Each training family has two deliberately similar variants. All 20,000 training pairs exceed the 0.8 word-trigram similarity screen within their family. The catalog gives 20,000 paired situations built from 39 training template IDs, with shared sentence patterns and six information conditions. Do not count them as 40,000 independent situations or 20,000 distinct reasoning structures. Neither lexical overlap checks nor family identifiers establish semantic independence.

In 5,039 pairs the changed variable is the external assignment. The catalog checks identical local prefixes, exchanged destinations and exact agreement in the remaining text. The other 14,961 pairs change a skill variable such as owner, signal consequence or observer while holding the book fixed. Siblings are separated by 20,000 training observations in the catalog. Future presentations need their own spacing and exposure audit.

## Interfaces and isolation

- [Catalog](../tools/experience5l/catalog.py) deterministically derives the family seed from version, experiment seed, stream, split, skill, level and index. Assignment polarity and record order are separate from the scoring of any learner. The catalog and on-demand controller streams use distinct seed namespaces.
- The local language streams contain only `text`. The lineage file binds source, template, family, edit, layout, skill, difficulty, generator, seed, token length, hashes and four target counts. The book sidecar stores scoped record versions. Join lineage and books by world in manifest order. Filter lineage by split before pairing it by line with the corresponding language stream. Never concatenate sidecars, labels or private support identifiers into the text.
- `for_window(window, tokenizer)` renders a single *delivered* adaptive slot into the existing observation type. It consumes the controller's skill, difficulty, source, layout, memory flag and window ID. It rejects reserved, fixed and replay slots. Disabled memory uses self-contained filing scenes. This adapter is for offline checks only. It does not install itself in the trainer or override guidance, remediation or intervention audits. Existing instructional event annotations would need a separate integration pass.
- The generator takes no benchmark, evaluation prompt, teacher answer or old replay inventory as input. It uses the project's pinned tokenizer and local leakage filter. The audit compares the new training observations and book text against both reserved partitions, and the 5J training inputs against the new reservations. The latter comparison uses the local 5J candidate only.

## Verification and limitations

The [mask and retrieval audit](../runs/evidence_5l/physical.json) ran the real collator over every training observation in its assigned layout. All four prediction-head totals matched the independently calculated counts. In 19,998 book-based rows the complete active support and a competing entry were visible in the correct chunk, covering 71,057 location target IDs. The check rejected stale or foreign records at the decision point. It also checked the mask on each location. This establishes that evidence is available for learning.

| Information condition | Training texts | Active location first among two visible candidates |
|---|---:|---:|
| Local directions | 6,664 | No book |
| Clarification and follow-through | 6,670 | No book |
| Equally dated conflicting directions | 6,668 | No book |
| Directory lookup | 6,666 | 3,302 (49.53%) |
| Superseding edition | 6,668 | 3,400 (50.99%) |
| Follow a reference | 6,664 | 3,252 (48.80%) |

The first prototype reused long passages across the split. I changed validation to a separate genre. Another prototype used wording and retrieval cues that favored the active location. The current records match in form, and the direct and revised conditions mention both ticket codes. Both revision candidates have equal version histories. A reader that always takes the first visible location would now get 9,954 of 19,998 correct (49.77%). This tests one position heuristic. The records still fit in a small pool, and familiar sentence structure, repeated tokens and lexical matching can supply other cues. Following a reference can happen in one packed read. No result here demonstrates autonomous navigation.

The [overlap check](../runs/evidence_5l/cross.json) found no cross-split flags using normalized text, equal token sequences, 32-token spans and word-trigram Jaccard similarity at least 0.8. Repeated records within a book collection are counted once for this comparison. The final 59,996 book records include 40,074 distinct normalized texts. The generator also screened text and records with the local 53-chain rules. Semantic overlap, independent provenance, pedagogy and the appropriateness of the templates still require review.

The controller check exercised all 3,052 metadata updates under synthetic passing feedback. It counted 61,528 adaptive opportunities and rendered the first instance of each of 252 observed combinations of skill, level, source, layout and memory access twice. All 39 cells appeared. This is a sample of possible adaptive lessons. The full 40,000-row catalog check covers a different stream.

The repeat build compared the files byte for byte. The selected [CPU regression suite](../runs/evidence_5l/regression.log) passed 217 tests, including 23 for 5L, with five deselected. The selection separates GPU work and omits confirmation, authorization and export cases. Ruff, the 5K design and evidence checks, and the npm scaffold passed. No new GPU check or trained readiness claim is part of 5L.

### Compute and repetition

The train partition has 12,944,707 content IDs and 12,010,287 scored first-head targets under its diagnostic standalone layouts. The 199–527 ID stories leave 68.01% padding when each consumes an entire 1,024-position window. The candidate is too expensive to use that way.

The [length simulation](../tools/budget5l.py) uses the size of the prior 1,953-window allocation and its aggregate 525 prefix windows as a comparator. It selects one member of each of 7,161 different local families from 10,001 available families without books. It fits 651 triples and 1,302 quartets with isolated segment accounting. The estimate is 885–1,020 content IDs per window, 2.35% padding and 1,895,102 first-head targets. The older 5J replay allocation carried 1,939,570 targets. All 39 cells occur, with unequal representation because selection favors length. No schedule was emitted.

The estimate excludes all memory-based rows. It does not establish that multiple scoped books can share a window or that replacement is allowed. The existing collator accepts separate segments only for selected existing sources. A later integration would need to preserve boundaries, avoid false source labels, check effective targets, and rerun loader and recovery evidence. The original 5J exposure of 135–136 repetitions per eligible group remains unchanged.

**Recommendation for 5M.** Preserve these as training-only templates. Develop independent sources and structures for the new evaluation. Include changed premises at a fixed request, irrelevant edits, targeted clarification and missing evidence. Hide source order cues. Report direct lookup, relation transfer and learned search separately. Keep the previous incident and source review, integration, replay allocation, retention policy and independent authorization decisions open.

## Reproduction

Implementation `7277e0445fcbbad5e67caa054bdc325395016626`. Use a fresh ignored directory. The only handoff manifest is `b2011f11be5ca50a8ca86a006882850e71957b42dee8199b3c649870fa6f09bd`. The local directories `runs/experiences_5l` and `runs/catalog_5l` are superseded prototypes. The builder refuses to overwrite prior directories. Generation requires the pinned local tokenizer. Only the separate cross-corpus comparison reads the earlier 5J candidate.

```powershell
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$py='G:/dev-slm/.venv/Scripts/python.exe'
$tok='G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$idx='runs/recheck_workshop_5l'
$p='runs/recheck_evidence_5l'
$pin='b2011f11be5ca50a8ca86a006882850e71957b42dee8199b3c649870fa6f09bd'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if ($LASTEXITCODE) {throw 'Missing isolation hook'}
New-Item -ItemType Directory $p | Out-Null
& $py -B -u -m tools.experience5l.catalog $tok $idx
if ((Get-FileHash "$idx/manifest.json").Hash.ToLowerInvariant() -ne $pin) {throw 'Unexpected candidate'}
& $py -B -u -m tools.experience5l.catalog $tok $idx --verify *> "$p/verify.log"
& $py -B -u -m tools.check5l $tok $idx "$p/physical.json" --manifest $pin
& $py -B -u -m tools.cross5l $tok $idx G:/dev-slm-5j/runs/corpus_5j "$p/cross.json" --manifest $pin
& $py -B -u -m tools.budget5l $idx "$p/budget.json" --manifest $pin
& $py -B -u -m pytest tests/test_phase5i.py tests/test_phase5c.py tests/test_phase5e.py tests/test_phase5f.py tests/test_unified_2m.py tests/test_phase5b.py tests/test_phase5d.py tests/test_phase5g.py tests/test_phase5h.py tests/test_review5h.py tests/test_development_integration.py tests/test_development_worlds.py tests/test_signal5b.py tests/test_source5i.py tests/test_phase5j.py tests/test_phase5k.py tests/test_phase5l.py -m "not gpu" -k "not plan_guard_does_not_generate_confirmation and not bad_feedback_and_drift and not owner_scope_and_fence and not export_only_recovery" --tb=short *> "$p/regression.log"
& $py -B -m ruff check .
& $py -B -m tools.phase5k --proof G:/dev-slm-5j/runs/proof
npm test
```

Use [report5l](../tools/report5l.py) with the original evidence directory to check the tracked report. Its `--write` option regenerates the report from the supplied proof. Rerun timings in the regression log affect evidence hashes. Preserve the original evidence for review.
