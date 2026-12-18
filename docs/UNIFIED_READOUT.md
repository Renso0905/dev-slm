# Unified 2M readout candidate

Issue 46 · Based on merged Phase 5U at `2826594` · **Held for independent review, zero optimizer updates.**

[Candidate and measurements](../reports/unified_2m_readout.json) · [Model](../dev_slm_readout/model.py) · [Readers](../dev_slm_readout/reader.py) · [Initial pilot](../pilot_readout.py) · [Tests](../tests/test_readout.py)

## Changes

- The new tier is `M3-2M-UNIFIED-READOUT`. The vocabulary table remains shared. The new 256-to-64 output projection has its own 16,384 weights in the AdamW decay group. The seed reproduces all common backbone tensors from scratch. There are 1,985,320 inference and 2,100,008 total parameters.
- Use `dev_slm_readout.model.load` for this tier and the `LibraryReader` or `RecursiveReader` in `dev_slm_readout.reader`. The prefix query averages visible prompt positions and excludes the four registers. They remain available to the answer decoder. The original package and its historical checkpoint loader still target the original tier.
- The new pilot writes loss components and routing statistics to each journal event. Independent segments contribute according to next-token target count. The four microbatches have equal weight. MTP includes its 0.2 coefficient. For four or more loops, multiply sequence plus MTP by 0.7 and midpoint loss by 0.3. Add 0.02 times JEPA and 0.1 times InfoNCE. Missing terms contribute zero. Eligible counts for each router mean cover scored positions where that route was available in a pointer call. The three denominators can differ.

## Evidence

On the same 1,845 ordinary validation documents and 555,242 targets, the original [frozen rehearsal](PHASE5U.md) measured 23.01066 and the revised initialization measured 9.16771. Uniform loss is about 9.01. These are starting losses. Learning speed, final performance and generalization remain unmeasured.

The deterministic RTX 3080 rehearsal verified 31 deliveries and 955,597 next-token targets against the prior delivery trace. It checked the unchanged model digest and reconciled the recorded loss terms. A separate eight-loop synthetic backward pass used four batches of eight, 32,768 positions and all auxiliary terms. Every trainable parameter received a finite gradient. Peak allocated memory excludes initialized optimizer moments. No live update or trained recovery was attempted.

## Reproduction on this host

Use a fresh output folder for each rehearsal. The local checkpoint and input files stay outside Git.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:OMP_NUM_THREADS = '3'
$env:RAYON_NUM_THREADS = '2'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$ck = 'checkpoints/unified_readout/initial.pt'
if (!(Test-Path -LiteralPath $ck)) {
    & $py -B -c "from pathlib import Path; from dev_slm_readout.model import initialize; print(initialize(Path('$ck'),Path('$tok')))"
}
& $py -B -m pytest -o addopts="" -q tests/test_readout.py tests/test_unified_2m.py tests/test_phase5r.py tests/test_phase5t.py tests/test_phase5u.py
& $py -B -m dev_slm_readout.rehearse G:/dev-slm-5u/runs/check5u $tok $ck runs/repeat-readout31
```

## Before starting

The pilot accepts only a release bound to the revised model, implementation and input image. Its first range ends by update 31. A later continuation needs integration with the revised readers for development reviews and EMA export. The old pilot must never receive this checkpoint.

The [5U review items](PHASE5U.md#unresolved-review-items) remain open. The project requires independent review of source provenance, rights, privacy, split and exposure evidence, the 5H incident, evaluation isolation and recovery. The owner decisions cover the 977/976 replay and workshop allocation, retention rule and budget. The production entry point requires an integrated revision, independently reviewed deployment policy, matching release and review hashes and a bounded owner grant. The candidate report grants no permission. No benchmark, private evaluation or external suite was used here.
