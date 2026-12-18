# Phase 5N · Benchmark V2 challenge audit

17 December 2026 · Issue 46 · **Revise the public benchmark before expanding it. Keep Phase 6 on hold.**

The [5M rehearsal](PHASE5M.md) is reproducible. Its strongest limitation is what a correct response can mean. A reader can match two teaching roles by position, or recognize a purported conflict by counting headings, without understanding the relevant distinction. The zero-step model earned no free-response credit. These challenges measure weaknesses in the test itself.

[Audit scorecard](../reports/unified_2m_phase5n.json) · [Audit implementation](../challenge5n/) · [Original plan](PHASE5M_BLUEPRINT.md)

## Scope of independence

The review used a separate Issue 46 worktree based on `c4298ee105449b490979f009aeba4e4ec90fe1dc`. The new [interpreter](../challenge5n/reader.py) reads the fenced observations in the public review without importing the generator, answer function, scorer or model. The [probe](../challenge5n/probes.py) commits its answers in memory before reading the expected-answer column. The replay, retrieval and mutation checks deliberately exercise the submitted implementation.

I implemented both 5M and this audit. This provides a separate technical check. Independent reviewer sign-off, external custody, provenance and incident review remain open. The checked version is `public-16-v2`. The original 5M code, model, curriculum, candidate files and reports are unchanged. No training, external benchmark access, private generation, reservation, grant or approval occurred.

## Findings that affect interpretation

### 1. A shortcut completed 12/16 search sets and 12/16 supplied sets

The original 12 controls each completed zero sets. The new reader follows name-to-name links, assumes the analogy statements use opposite voices and treats every contest table as matching. It uses valid relational chaining for transit and reports, and it gets all four analogy situations right by position. It fails all four contest situations. Its 12 successes do not imply that 12 problems require no reasoning. They show how little additional evidence this panel supplies for perspective-taking and role understanding.

For example, “Lee taught Kay” and “Matt learned from Kim” place the two students at opposite ends of their statements. Rewrite the second as “Kim taught Matt” and Matt is still the student. The positional rule now selects Kim. All **96/96** such single-statement rewrites broke the shortcut. The text interpreter preserved the answer throughout.

A [crossed wording test](../challenge5n/cross.py) recast the same public assignments with four settings, reversed display orders and both voice alignments. Across 960 text interventions the interpreter preserved the expected result. The positional rule completed 32/32 opposed-voice analogy groups and 0/32 same-voice groups. These are transformations of known observations. They supply no new independent samples or model scores. An independent author must still cross settings and operations in the future panel.

**Repair.** Cross both voices, argument order, branch and irrelevant-edit subtype independently within each replicated cell. Include cases where following names alone leads to the wrong answer. For perspective, vary what an actor witnessed while holding the actual event fixed, then vary reality while holding the actor's information fixed. Require selective response to both. Keep this shortcut as a control.

### 2. The headings reveal when to withhold or ask for information

A reader given only the publication title, expected section names and displayed headings got **80/80** responses right across empty, irrelevant, inaccessible, conflict and missing-section conditions. It could identify a gap by set difference and call any repeated heading a conflict. On 16 agreeing duplicate controls it falsely reported conflict 16 times. This result excludes the restored-answer turn.

**Repair.** Pair agreeing and contradictory reports with identical visible headings, record counts and source order. Keep a section present while varying whether its content supplies the needed fact. Add harmless omissions and irrelevant duplicates. Accept a request only when it identifies the actual missing information. Check matching after real retrieval and deduplication.

### 3. Foreign records can affect permitted result order

The [library](../dev_slm/memory/library.py) filters which rows may be returned. Ranking uses BM25 statistics from the shared full-text index. The [paired audit](../challenge5n/isolation.py) held the query and permitted catalog fixed while varying a disposable second session.

| Comparison | Changed display order | Changed record set | Lost required evidence |
|---|---:|---:|---:|
| Original scope case vs the same permitted rows without the other session | 0/16 | 0/16 | Inapplicable |
| Add 20 foreign records containing a topic term | 7/16 | 0/16 | 0/16 |
| Add 20 foreign records with a neutral title | 7/16 | 0/16 | 0/16 |
| Compare those two equal-row-count additions | 11/16 | 0/16 | 0/16 |
| Filter before building the index, both additions vs baseline | 0/32 | 0/32 | 0/32 |

No denied record was returned or packed. The order effect is consistent with shared ranking statistics. The test measured no effect on learner answers. Separately, 8/16 original decoy and scope comparisons used different visible orders. Removing only denied records while keeping live insertion order fixed reproduced all 16 original scope cases exactly. Reversing the permitted catalog changed six base displays and lost no required evidence.

**Repair.** Compute ranking statistics over the authorized live snapshot. Match the permitted catalog and insertion order for decoy and scope pairs. Enforce identical visible IDs, order, packed tokens and support under irrelevant changes outside scope. The prefiltered fixture demonstrated the desired behavior. Production isolation across grants, versions, sessions and time still needs implementation and review.

### 4. Prior curriculum contains closely related analogy practice

The [exposure screen](../challenge5n/exposure.py) read hash-verified 5J candidate texts, forward replay, generated training and validation windows, and books, plus 5L workshop texts and books. Two runs agreed across 360,575 units and 111,204,185 token positions. Counts include repeated material. The test used 173 distinct public question and record units, and 7,017 distinct 32-ID windows from prompts and packed records.

No whole normalized unit, full token sequence, 32-ID span, containment with a shared word trigram, word-trigram Jaccard at least 0.8 or exact linked-predicate pattern matched. Of 1,245 units sharing a trigram, five shared a five-word sequence. All five were 5J training texts containing “the same role as Ben” in loan situations. A [targeted second scan](../challenge5n/structure.py) verified 129 training passages with the corresponding lender/borrower role mapping. Of these, 64 used opposite grammatical voices. All five flagged texts exhibited that structure.

This is evidence of related planned practice. The frozen checkpoint saw zero training tokens. Future claims should distinguish transferring a practiced role relationship to new vocabulary from discovering a new relationship. The screen covers the specified local candidates and a focused structural check. It does not exhaust paraphrases, graph isomorphisms, prior development history or external exposure. A separate custodian still needs to review those sources and the prior access incident.

## Reliability and precision

| Check | Result |
|---|---|
| Fresh captures compared with 5M | 320/320 per engine identical except timing, including raw replies, diagnostic choices, delivery digests and route weights |
| Independent text interpretation | 320/320 expected responses |
| Counterfactuals | 160 paired edits, 192 display reversals and 1,152 binary orientation combinations consistent |
| Omitted premises | 480/480 targeted requests and opposite compatible completions, 40/40 physical source deletions removed support |
| Omitted query or books | Even the best deterministic lookup by displayed book and query length is bounded by 80/96 per access mode. Question alone is bounded by 64/96. Both fail at least one sibling in every group. |
| Failure handling | Unpinned, wrong-device, altered, duplicate, noncontiguous and already-complete resumes rejected. A 222-turn prefix resumed immediately before restoration and matched all 320 scripted rows except timing. |
| Scorer changes on disposable marks | Unsupported correct guesses reduced supported completion to zero. Timeouts, ambiguous replies and failed repairs stayed in the denominator. Duplicate or missing turns invalidated scoring. |
| Boundary checks | 16 fresh resets, stale and foreign pack rejection, session, time, grant, world and edition filters passed |
| GPU | RTX 3080, 362.39 seconds for the process, 24.81 MiB peak PyTorch allocation. Median free turn 1.047 seconds, 95th percentile 1.178 seconds. Other local CPU work overlapped. |
| Model | Original zero-step checkpoint, 0/320 free, 96/192 separately ranked, zero optimizer steps. Scripted control 320/320. |

There is one public family per cell. Resampling it within the cell yields no estimate of variation. For planning only, 512 independent families give a worst-case approximate 95% half-width of 4.33 percentage points. If groups of eight share within-group correlation 0.25, the design effect is 2.75, effective size about 186 and half-width 7.18 points. This sensitivity calculation estimates no actual correlation. Plan around independent graph families and retain all siblings together.

## Reproduction and next decision

Audit implementation `5b0c07d571bbbd263ec95a1f4a5fa22a0df916c5`. The JSON pins both scorecards, fresh logs, supporting evidence including completion sidecars, and code hashes. The audit report SHA-256 is `cc66d8741ba01596ac8249bd5b8f7479611905e8eeee2f3d5419a91db704ab24`. The selected CPU regression passed 243 tests with five deselections for GPU and out-of-scope paths. Ruff and the npm scaffold check passed. A separate CUDA inference replay measured the frozen checkpoint. No training or release gates ran.

From the 5N worktree, verify existing local evidence with the following commands. The audit comparison uses a temporary copy for its scripted recovery test.

```powershell
$ErrorActionPreference='Stop'
$py='G:/dev-slm/.venv/Scripts/python.exe'
$p='runs/challenge5n'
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
& $py -B -m challenge5n.report $p $old $tok 00f31cccab1cd35eb04e8467ba969679639af8034957cbc1b583d695f1f42a27
& $py -B -m pytest tests/test_phase5n.py tests/test_benchmark_v2.py tests/test_phase5m_blueprint.py
```

For new evidence, use an unused directory. The recorder verifies the old scorecard first. A fresh timed capture has a new digest. Retain its printed aggregate digest from `repeat/aggregate.log` separately, then use it in place of the original digest above with `--write` once. Subsequent comparisons omit that switch. The flag investigation is specific to the observed loan examples and the fixed public population. New matches require review.

```powershell
$p='runs/challenge5n_reproduction'
$j='G:/dev-slm-5j/runs/corpus_5j'
$l='G:/dev-slm-5l/runs/workshop_5l'
& $py -B -m challenge5n.reproduce "$p/repeat" $old $tok $ck
if ($LASTEXITCODE) { throw 'Capture failed' }
New-Item -ItemType Directory "$p/rescan"
foreach ($target in $p,"$p/rescan") {
    & $py -B -m challenge5n.exposure $tok $j $l $target
    if ($LASTEXITCODE) { throw 'Exposure screen failed' }
    & $py -B -m challenge5n.structure $target $j $l
    if ($LASTEXITCODE) { throw 'Structural audit failed' }
}
Get-Content "$p/repeat/aggregate.log" -First 1
```

**Recommended next step.** Issue a new public revision covering the four findings, rerun the controls and obtain independent review before commissioning private material. Keep this public panel retired from training and confirmation. Hold Phase 6 and any pilot authorization separately.
