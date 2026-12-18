# Unified 2M · Phase 5I implementation and review handoff

17 December 2026 · [Issue 46](https://github.com/Renso0905/dev-slm/issues/46) · **Hold Phase 6**

The [blueprint](PHASE5I_BLUEPRINT.md) is implemented through the local preparation and diagnostic stages. The outstanding input is a separately authenticated, per-unit export of the permitted word-prediction field. No new corpus release, approval, owner grant or training run exists. The 5H submission and earlier worktrees remain intact.

The [compact evidence](../reports/unified_2m_phase5i.json) describes local tests of implementation `c2e263286b763f8f6b84c0be2d7bcc2c3e0be365`, based on `2a606da6073034a59797f196f19719eebceaab89`. Local proofs are in `G:/dev-slm-5i/runs/proof`. This branch includes outstanding 5G and 5H changes. Integration and revalidation are pending. The architecture, optimizer, tokenizer, initialization, training objectives, budget and quotas are unchanged.

## G1 · Replay quarantine

[Forward admission](../dev_slm/data/forward_replay.py) excludes the 82 original entailment units in groups 362 through 372, including their 26 legitimate forward statements. This conservative choice removes every mixed group. The old grouped file must match its recorded hash. The remaining ordered group digest binds text, identities, tokenization, families and splits. The permitted relational forms are the 122 direct edges from the repository's static 53-chain definitions. No warm-up exception applies.

The [builder](../dev_slm/data/phase5b.py) now inherits only verified sources and index files from the pinned 5G parent. It requires the external inventory digest and exact reconstruction of every remaining group from separately supplied units. The loader checks the unit file, group digest and deterministic schedule. Freeze, scorecard and evidence aggregation repeat the relevant checks. Legacy v9 releases cannot enter the v10 loader. The independent decision for v10 must cover the inventory hash in its manifest.

| Local diagnostic, inherited split | Observed |
| --- | ---: |
| Groups after quarantine | 352 training and 10 reserved |
| Separate original unit IDs required | 1,806 |
| Windows checked with collator masks | 1,953 |
| Occurrences | 25,049 |
| Content IDs | 1,989,575 |
| Uses per eligible group | 71 to 72 |

The [diagnostic](../tests/audit5i.py) recomputed all four head counts per replay window and checked them against the real collator. See the [per-suite accounting](../runs/proof/packing.json). The old split still meets the 2% minimum per suite by group count and excludes whole families. This is an in-memory packing experiment. Original source identity, split appropriateness and permission remain for independent review. A split or inventory change needs a new reviewed plan and tests. Do not override the group digest or fill deficits by duplication.

### What the source reviewer needs to supply

Use the [unit request](../runs/proof/unit_request.json) to locate the requested IDs in a separately authenticated offline source. This request contains group metadata and hashes only. It is deliberately incompatible with the required input. Do not treat the inherited replay file or reconstructed segments as upstream proof.

Provide a local JSON file and the SHA-256 of its literal bytes through a separate trusted channel. The top-level fields are `schema` = `forward-units-v1`, `revision` = `a7dd79e2bf09bd1ab5987b7a672fb8886d88b904`, `field` = `word_prediction_corpus` and `units`, an array. Each row requires the following fields.

| Fields | Meaning |
| --- | --- |
| suite, id | Original suite key and integer source index, unique together. One row for each requested original ID. |
| text, sha256, n | Original unit, SHA-256 of its UTF-8 bytes and exact tokenizer length before grouping. |
| chain, family, split | Verified chain key or null, family and split. Check these against the requested group and its reservation. |
| use | The independently verified use must be `forward_only`. |

Do not access the external suite for this handoff. If an independently verifiable source cannot be supplied or any unit fails review, report the shortfall. Reconsider the replay design with the research owner.

## G8 · Validation and recovery

[Reference construction](../dev_slm/data/validation.py) reads the verified index independently of the mutable validation list and checks the token stream against the original indexed text. It hashes length-delimited names, truncated IDs, actual inputs and labels. The runtime checks register placement, EOS and ignored positions. The journal binds the count and monitor digest before append for the live contract, checks stability across the prefix and checks the trusted expectation at checkpoint publication and restoration.

The [monitor test](../runs/proof/monitor.json) reproduced 1,845 documents and 555,242 targets. It rejected a partial first measurement, a same-size duplicate and a reordered traversal. The test used sentinel loss computation. The earlier 100-to-one fixture now rejects at 100 and leaves the pointer at 31. The [rehearsal](../runs/proof/rehearsal.json) used the 5H row lengths and accounting, the verified monitor, synthetic history and the untrained initial file. It restored 44 times across 36 validation events. Trained numerical equivalence remains unknown.

## G6 and G7 · Evaluation and policy

The 5i.1 evaluation uses equal-length goal verbs with matching manual text. Lock uses open and close, Wheel uses turn and stop. The static future-domain vocabulary also pairs weave and unroll, lift and drop, whistle and hush. These are plan changes only. No sealed worlds were created or reserved. The training domains and generation seed stream are unchanged. Do not pool scores across 5h.1 and 5i.1.

The [goal controls](../runs/proof/goal_use.json) completed 512 of 512 joint development worlds with the public solver and zero with either question omission or length alone. All 2,048 fixed pairs matched in packed evidence and prompt length. Another 12,288 paired checks covered both review wordings at all three levels. The 39 skill cells and 55 scheduled controller paths matched the earlier results. These tests use scripted readers.

Only a complete 1,024-family baseline can establish a new mastered level. Short or missing required samples leave the decision provisional and preserve the streak. Restore rejects malformed and duplicate baselines. The earlier compact synthetic tests now supply full staged counts. The original exact five-point comparison is still tested separately with integer ratios.

### Recommendation to the owner

**Keep the global rule for now.** The [paired simulation](../tests/policy5i.py) tested the proposed dependency rule without connecting it to the live controller. It used 1,024 paired panels in each of 63 trajectory conditions over all 35 review dates. Retention changed starting at 2,300 for one review or persistently. Fresh and baseline draws used 95% success throughout, with the two phrasings sharing successes. The stress test changes retest probabilities only. The fixed-panel analysis also covers one, 13 and 32 comparisons over three retests.

For a persistent six-point drop in Inverse and 50% shared draws, mean unrelated blocks fell from 9.46 to 0.01 per trajectory. Mean retest cost rose from 51,706 to 51,775 families. Acquisition was reached in 55.96% of trajectories under each policy. Across the entire grid there was no improvement in the proportion reaching Acquisition and 24 conditions used more retest families under the alternative. The experiment compares sampling counts. It did not time trained reviews or establish the real correlation structure. See [all paired outcomes](../runs/proof/policy.json) for the approximate 95% intervals on differences.

There were no preapproved limits for accepting extra cost or delay. The comparison is exploratory. The ten-point and three-skill escalation rules are simulation settings. No owner decision was inferred. Record the owner's explicit policy choice and tolerance for increased replay frequency before freezing a release.

## Source register and incident

The [source inventory](../runs/proof/source_summary.json) identifies 16 source files. The [local row register](../runs/proof/source_register.jsonl) maps 106,864 selected documents to provider file hashes, source rows, raw and cleaned digests, families, splits and token ranges. The five prior reconstruction scans were rerun with output retargeted to this worktree. All 31,105,598 token IDs matched and no scan reported an issue. The [transformation script](../runs/proof/sources.py) and the [source review](../../dev-slm-review5h/runs/check/REVIEW.md) provide the supporting methods and notice links.

| Provider | Attribution and outstanding disposition |
| --- | --- |
| SimpleStories | Finke et al. Confirm the dataset-specific MIT copyright and permission notice. |
| SODA | Kim et al. Keep the CC BY 4.0 notice and document selection, dialogue extraction and speaker formatting. |
| Taskmaster-2 | Retain the six Google authors in the original CC BY 4.0 notice. Record role normalization and omitted annotations. |
| TinyStories | Verify CDLA-Sharing 1.0 treatment of training, modified text and any sharing separately. |
| Simple English Wikipedia | Retain article URLs, history and excerpt changes. Resolve snapshot-specific licensing, the 3.0 and 4.0 references and exceptions. |

All intended uses remain subject to independent review. Reassess the satellite pair, article openings, privacy, incidental task overlap and validation splits on the rebuilt candidate. The source register does not grant permission.

The [earlier incident](PHASE5H.md) involved indirect imports and suite-item construction in the superseded preliminary run. The 56 matching non-plan files and equal control tables narrow the known impact. They cannot resolve prior access or its influence. The checked-in [isolation hook](../tests/isolated5i/sitecustomize.py) blocks Python imports and recognized external-suite paths. A synthetic audit event and a spawned worker verified the hook. It covers Python processes that load the hook. It cannot enforce isolation across the operating system. Preserve the prior logs and seek an independent written disposition.

## Next gate

The [fixture readiness report](../runs/proof/readiness/readiness.md) was deliberately run without a release index. No real-data clearance follows from the software or hardware checks. There were no project optimizer steps, live updates, external benchmark runs, grants or approvals.

After source and policy decisions, integrate the dependency chain, then use fresh output directories. The builder requires both `--inventory` and `--inventory-sha256`. Freeze also requires `--inventory-sha256`. Use the same reviewer-held pin. Repeat overlap, all 97,664 loader windows at both widths, all counterfactuals, recovery, frozen batches, calibrated reviews and the proof aggregation on the exact integrated tree. The old 5H plan and approval schema are incompatible. Obtain an independent release decision and rerun real-data readiness before seeking separate owner authorization. Updates 1 through 31 are the maximum proposed first range, with a pause before 32.

## Reproduce the preparation checks

The targeted suite passed 166 CPU tests and two disposable GPU tests. The CPU selection excludes the confirmation lock, authorization and export cases and the GPU tests. Ruff and the npm scaffold passed. There is no build or typecheck script in this package. A previous draft test incorrectly split a synthetic chain between training and validation. The guard rejected it. The corrected positive fixture uses two distinct families and the negative fixture retains the forged split.

Run from a clean worktree at the implementation revision. Use a fresh ignored proof directory and a separate tokenizer-only input so these scripted results cannot be mistaken for release-bound evidence. The example assumes the original Windows paths. The review hook must load in every Python worker.

```powershell
$ErrorActionPreference = 'Stop'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$idx = 'G:/dev-slm-5h/runs/corpus_5h_final'
$p = 'runs/recheck5i'
$env:PYTHONPATH = (Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:OMP_NUM_THREADS='2'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if ($LASTEXITCODE) { throw 'Missing isolation hook' }
New-Item -ItemType Directory "$p/input/index" | Out-Null
Copy-Item -LiteralPath "$idx/index/tokenizer.json" -Destination "$p/input/index"
Copy-Item -LiteralPath G:/dev-slm-5h/runs/check_h/accounting.json -Destination $p
& $py -B -m pytest tests/test_phase5i.py tests/test_phase5c.py tests/test_phase5e.py tests/test_phase5f.py tests/test_unified_2m.py tests/test_phase5b.py tests/test_phase5d.py tests/test_phase5g.py tests/test_phase5h.py tests/test_review5h.py tests/test_development_integration.py tests/test_development_worlds.py tests/test_signal5b.py -m "not gpu" -k "not plan_guard_does_not_generate_confirmation and not bad_feedback_and_drift and not owner_scope_and_fence and not export_only_recovery" --tb=short
& $py -B -m pytest tests/test_unified_2m.py tests/test_development_integration.py -m gpu --tb=short
& $py -B tests/audit5i.py $idx $p
& $py -B tests/rehearsal5h.py $idx G:/dev-slm $p
& $py -B tests/goal5h.py "$p/input" "$p/goal_use.json"
& $py -B tests/promotions5h.py "$p/input" $p
& $py -B tests/calibrate5h.py "$p/calibration.json"
& $py -B tests/policy5i.py "$p/policy.json"
& $py -B -m dev_slm.train.scenarios "$p/feedback"
& $py -B -m dev_slm.train.readiness --assets G:/dev-slm --out "$p/readiness"
& $py -B -m ruff check .
npm test
```

For the five source transformations, copy the local 5H proof script `runs/check_h/sources.py` to the fresh proof directory, change its output prefix from `runs/check_h/` to that directory and run it there from the worktree root. Then run `tests/sources5i.py` with the same index and proof arguments as the audit. It verifies the five reported counts, parent and worker isolation, and generates the register and request. The [local aggregation script](../runs/proof/aggregate.py) binds 34 artifacts under the original proof path. Its hashes identify this run only.
