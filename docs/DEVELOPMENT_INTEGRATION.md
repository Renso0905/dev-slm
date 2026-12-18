# Unified 2M development and readiness

The [Phase 5H record](PHASE5H.md) covers the current v9 candidate and the proposed review protocol.
Use its commands and exclusions for the current zero-update preflight. Phase 6 remains on hold.

The [Phase 5F record](PHASE5F.md) covers the v7 corpus, numerical state validation, matched reviews and both live batch sizes. See [Phase 5E](PHASE5E.md) for the preserved v6 parent and [Phase 5D](PHASE5D.md) for separately authorized export recovery.
The [Phase 5B record](PHASE5B.md) covers the v3 candidate and the separate bounded pilot interface.
Only inspection and frozen checks have been exercised against this release.

Issue #42 implements phases 1–4 on the unified tier and scoped books in #41.
The planning and preflight tools below cannot start optimization. Use a fresh ignored
output directory each time. Neither preflight nor the workbench can authorize a pilot.

## Reproduce locally

From the repository root on Windows, use the existing Python environment. On a
clean checkout create a Python 3.12 virtual environment and install the repository
with its dev extras. A GPU check requires a compatible CUDA build of PyTorch.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '2'
& $py -m dev_slm.train.development plan --config configs/unified_2m_pilot.json --out runs/build_plan
& $py -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --out runs/build_audit
& $py -m dev_slm.train.telemetry --out runs/build_dashboard
& $py -m dev_slm.ui --host 127.0.0.1
```

Open [the simulation](http://127.0.0.1:7860/#development/build_dashboard) or
[the frozen check](http://127.0.0.1:7860/#development/build_audit).
The simulation contains invented results, including a promotion and a 20-family
provisional observation. Select a skill rate or metric to see its history in input
positions. An em dash means unavailable. A displayed zero was recorded.
The dashboard reads a bounded event log and allowlisted aggregates every 15 seconds
while active. It flags a five-minute gap, skips a torn tail, and warns on bad interior
events. Diagnostic traces and answer strings have no endpoint. The older playground,
search and scorecards retain their own interfaces.

For an isolated tree add `--assets G:\dev-slm` to readiness to locate the
original checkpoint, shards and stores. It hashes these assets and uses immutable
read-only SQLite for the reference inventory. Missing files block dependent checks.
The planner needs no artifacts, Torch import or optimizer. Audit exit code 1 signals a
failed check. Read the separate verdicts in `readiness.md` or `readiness.json`
even on exit code 0. A blocked or unverified prerequisite cannot confer readiness.
The scorecard in `frozen.json` is a four-world execution check, with controls.
Candidate validation reads the precommitted plan without consuming a reservation or generating sealed worlds.

Use the import block and CPU selection in [the 5H reproduction notes](PHASE5H.md#reproduction-notes).
Legacy tests include training, reservation and indirect benchmark vocabulary helpers.
For a focused check in that isolated environment use the following selection.

```powershell
& $py -m pytest tests/test_phase5h.py tests/test_review5h.py -m "not gpu"
& $py -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu
& $py -m ruff check .
```

The two GPU tests operate on
throwaway tensors. The audit separately measures BF16 autocast forward and
checkpointed backward on a disposable replica at depth 8 and 1,024 positions, using
4 and 8 rows of both layouts. Peaks are allocator bytes, with a 512 MiB minimum
headroom check. They exclude an optimizer update, live accumulation and sustained load.

## Planning and review

`plan.json` records source totals, phase edges, independent memory allocation,
depth histogram, redistributed buckets and a rolling digest. The proposed trajectory
has 3,052 updates, 32 rows per update, 100,007,936 physical positions, 52,251 search
opportunities and 24,416 prefix rows. Update 31 is a stability checkpoint.
The deficits are integer numerators with denominator 97,664. Per-window replay stays
at or below 2%. The five adaptive shares are scheduled across generated windows.
An empty bucket adds prerequisite practice within the same primary purpose.
Stable stream hashes and a tentative cursor make planning independent of worker order.

`development_review.cases` uses development books exclusively. Two overlapping
skills rotate every 100 updates. All 13 participate at each phase end, when a
separate broad diagnostic uses 16 families per domain. One review ticket combines
coincident milestones. For each selected skill the two forms reuse 64 fresh family
addresses. Rephrasings share the family denominator. The evaluator retains the
answers privately and sends counts, numeric slices and snapshot identity. Each
condition reports a Wilson interval. The principal scorecard uses the established
10,000 paired world resamples within domains. A distinct deterministic stream measures
each retention baseline. The proposed 5H rule measures 1,024 baseline families,
screens 64 fresh families and adds 960 independent families when the screen
falls more than five points. Keep the screen in the pooled comparison.
The primary criterion now requires both normal retrieval and fixed-order goal
contrasts on each world. Report each rate separately. Eligibility requires both complete-set denominators and
every mastered retention probe. Two eligible passes at 80% names, 70% wording
and at most five points lost advance one increment. Two eligible misses add practice.
Missing observations preserve the streak. Promotion does not imply research success.

A phase battery runs after the targeted review without changing the decision.
The forecast extrapolates observed CPU trial latency to the rotating schedule plus
five broad diagnostics. Actual throughput, extra retention and baseline probes,
prompt length, ranking and validation costs will vary. The adaptive feedback path
has been checked on synthetic outcomes and a tiny frozen review. A complete
64-family review at every difficulty has been run with scripted controls.
Full model review timing remains unverified.

## Required source proof

The mixed V8K manifests give aggregate shares and split sizes. They cannot identify
the actual documents or replay in a sampled window. Both historical books remain in
the reference partition. No shard, pinned row, private journal or evaluation output
is admitted by default. The original integration audit used English, dialogue and replay fixtures.
Phase 5H replays the packed reference archive independently of those fixtures. Generated rows are fresh observations. Never train from
`trials.jsonl`, answer arrays, hidden graph closure or a generated solution.

For an authorized rebuild, retain the original releases, split by document, family,
seed group and template before rendering, reserve ordinary English validation first,
and write a separate content-addressed directory. Never rewrite the existing shards.
Pin an independently reviewed approval ledger. The reviewer must establish the
source rights and split, pure filtered prose or forward-only WPC origin and absence
of embedded replay, suite questions, inverse/derived labels and scored material.
A digest verifies identity only. It cannot establish those facts.

* `tokenizer.json` must match the pinned 8K file. Store the release as
  `<dataset_sha256>.source`, little-endian uint16 IDs as `<file_sha256>.bin`
  and original UTF-8 text as `<text_sha256>.txt`.
* `documents.jsonl` contains one `development_sources.Document` per line, validation
  first and in fixed sampling order within purpose. Schema is `development-document-v1`,
  filter version `53-v1`. The fields are source, purpose, dataset_sha256, file_sha256,
  text_sha256, tokenizer_sha256, document, family, seed_group, template, split,
  offset in IDs, usable ID count, replay, schema and filter_version.
* `approved.json` contains schema, index_sha256 of the literal JSONL and documents,
  an array of dataset_sha256, document, source, purpose, text_sha256, split and use.
  Use `filtered_prose` for english or dialogue and `forward_only` for replay
  with source `wpc_forward`. Only the latter may have replay true.
* Pass `--index <directory> --approval-sha256 <reviewed-ledger-digest>` to readiness.
  The gate verifies bytes and re-encoding, the project's 53 chains, split ownership,
  normalized and token equality, shared 32-ID validation spans and word-trigram
  Jaccard overlap of at least 0.8. It rejects repeated in-row chain occurrences and
  requires a conservative minimum 1,536 positions between windows of a chain.
  These checks are conservative and do not prove semantic novelty.

The initial adapter takes one distinct document of at least 1,020 content IDs per
external window, scoring the last 1,020 plus four registers with an EOS target.
An earlier passage of the same approved prose can supply up to 96 original IDs
when it round-trips exactly. Short WPC fragments cannot simply be joined across
independent documents. If suitable coherent forward-only records do not exist,
the fixed quota remains blocked. The full index's host memory and load time are
unverified. The audit inventories current files without building such a release.

## Isolation and recovery

A row contains one scope. The first 96 positions form the visible prefix in
prefix mode. Both layouts insert registers before position 100. Padding, thinking
boundaries and lookahead are masked per head. Each causal read sees only a previous
chunk, with no read at position zero. The prefix read may see its visible prefix.
Record selection uses lexical and linked retrieval with at most four calls.
A whole row fails if an identical record is in its window. No future label ranks
candidates. Source IDs include scope, edition, UID, document and offset. The existing
pointer enforces contiguous offsets, version and special-ID boundaries. Only
unambiguous single-record naming observations qualify as contrastive positives.

`development_runtime.setup` verifies the exact scratch state before optimizer
and cooldown EMA construction. `prepared_update` builds the CPU microbatches.
`trainer.development_loss` is shared with the frozen and disposable checks.
`advance` is a future single-update library boundary with explicit authorization,
a reviewed index, matching state digest, revision and counters.
Use only `python -m dev_slm.train.pilot inspect` for launcher checks during preparation.
Specify the candidate with `--index`, an unused `--root`, the original `--assets`
and `--size 4` or `--size 8`. Check zero updates and no new run directory.
Any later execution requires the integrated clean revision, rechecked identities,
independent release approval and a separate owner grant bound to that environment
and range. Pause at 31 and every phase boundary for a new decision.

The runtime logs a committed cursor per update and measures metrics every 25.
It converts to zero-based scheduling once, clips finite gradients before a future
step and clamps the unified null bias only afterwards. Validation uses fixed
held-out causal vocabulary loss. Unmeasured assisted validation remains blank.
A failure records `failure.json` and prevents another update. Restore a trusted
local resume object via its atomic digest pointer, fence outstanding work and
rewind events to the last committed checkpoint. Recovery includes Python, NumPy,
Torch and CUDA RNGs, optimizer, EMA, sampler, retention, stream offsets and cost
counters. Each live journal entry binds its own target reductions and a digest
of all counters. Recompute the totals and validation minimum through the
selected cursor before loading a trusted checkpoint. Phase pointers, step zero and final EMA are separate. The dry replay
compares 100 plans after 47, 99, 304 and 305 including mask recipes and source
addresses. Trained numerical equivalence is unverified. The old trainer and
evaluation harness are unchanged in behavior.
