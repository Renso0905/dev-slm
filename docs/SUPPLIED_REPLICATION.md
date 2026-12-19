# Phase 1B · Matched initialization seeds with supplied evidence

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Phase 1](SUPPLIED_EVIDENCE.md) · [Evaluation](../dev_slm_liquid/supplied_replication.py) · [Scorecard](../reports/supplied_phase1b.json)

**The original gap did not recur in any of the four fresh pairs.** Both models consistently learned the individual lookups. Only the original Unified checkpoint followed all six ownership assignments in each world. The evidence points to unreliable acquisition of composition under this curriculum across both configurations. It cannot establish an architecture ranking or isolate a cause.

## Results

Each entry gives **Unified / BACA v3 D** counts. The last column counts worlds where the response stayed fixed across all six assignments, even though the correct color varied.

| Initialization | Base out of 120 | Both correct out of 120 | Balanced ownership out of 720 | Constant out of 120 |
| --- | ---: | ---: | ---: | ---: |
| 1701 replay | 120 / 48 | 120 / 0 | 720 / 239 | 0 / 118 |
| 1702 | 44 / 47 | 0 / 0 | 240 / 238 | 119 / 118 |
| 1703 | 37 / 43 | 0 / 0 | 240 / 240 | 117 / 120 |
| 1704 | 49 / 48 | 0 / 1 | 241 / 241 | 119 / 119 |
| 1705 | 42 / 37 | 0 / 0 | 241 / 240 | 117 / 119 |

Across **fresh pairs only**, balanced accuracy was 962/2,880 (33.40%) for U and 959/2,880 (33.30%) for D. The mean paired difference (U minus D) was +0.10 percentage points with a sample standard deviation of 0.13 points across four seeds. Base accuracy was 172/480 (35.83%) and 175/480 (36.46%), a paired difference of −0.63 points with a sample standard deviation of 3.99 points. Including the historical seed raises mean base accuracy to 48.67% and 37.17%, respectively. That apparent advantage depends on the single original U trajectory.

| Other checks across seeds 1702–1705 | Unified | BACA v3 D |
| --- | ---: | ---: |
| Direct ownership | 480/480 | 480/480 |
| Direct color | 480/480 | 480/480 |
| Guided, correct intermediate and final answer | 1,440/1,440 | 1,440/1,440 |
| All supported edits correct in a world | 0/480 | 0/480 |
| Answer changed after relevant ownership swap | 3/480 | 2/480 |
| Answer changed after unrelated color swap | 261/480 | 273/480 |
| Paraphrased request | 176/480 | 164/480 |
| Unfamiliar intermediate nouns | 172/480 | 159/480 |
| Direct ownership with unfamiliar nouns | 24/480 | 29/480 |
| Direct color with unfamiliar nouns | 169/480 | 177/480 |
| Abstained with missing ownership | 0/480 | 0/480 |
| Abstained with missing color | 0/480 | 0/480 |
| Abstained with the evidence pool disabled | 480/480 | 454/480 |

Removing D's liquid prompt state changed two of 480 fresh base answers. One change gained a correct answer and one lost a correct answer. This intervention measures dependence at inference. It cannot tell us how the branch affected optimization. All eight fresh runs ended with a last-100-update mean loss between 0.4567 and 0.4577. The original U run ended at 0.0811.

## Design

Does the single-request composition gap in the original seed recur when only initialization varies? We fixed the four additional seeds before training. Seed 1701 is a replay of the two historical checkpoints and is reported separately from the new pairs. No weights or optimizer state carry over between runs.

The independent variable within each pair is the existing U or v3 D configuration. Across pairs only the initialization seed changes. Each pair shares all 112 backbone tensors at initialization. D initializes its additional branch with the existing seed offset. The evaluator checks distinct initial backbone fingerprints across seeds, the original scorecard replay, and matching stream digests and budgets against Phase 1. The run uses the original optimizer, schedule, tokenizer, four Core passes, supplied records and greedy decoding. MESU is off. No catalog search or benchmark trials are involved.

Each model receives 1,200 updates of 24 examples, with 283,200 input positions, 950,400 evidence tokens and 57,600 scored tokens. The original two-token continuation comprises the answer and newline. All runs use the same 120 development worlds.

## Measurements

* **Base** is the original free response to a single person-to-color request. **Both correct** requires success on the original and its ownership swap. **All supported** requires the original and all five supported edits to be correct in the same world.
* **Balanced ownership** evaluates all six assignments of the three objects to the three people. The prompt, owner positions, color facts and record order stay fixed. Each possible target color is correct twice. A fixed in-pool color earns 240/720. These are repeated measurements of the original 120 worlds. The scorecard separates correct responses, worlds with six correct responses and worlds with one constant non-null response.
* **Guided** sums three two-call conditions, using each model's own first prediction as the second query's noun. The evaluator supplies the plan. **No Liquid** removes the prompt state only during evaluation.
* The same vocabulary and templates recur across seeds. The experiment measures sensitivity to initialization on one fixed training stream. The small number of seeds and repeated development worlds limit generalization.

## Reproduction

From the experiment checkout, use a new root directory and report path. The replay reads the original snapshots. Each fresh pair gets an exclusive output directory, and the evaluator creates the report exclusively.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
$root = 'checkpoints/supplied/phase1b-repeat'
foreach ($s in 1702..1705) {
    & $py -m dev_slm_liquid.supplied $tok "$root/$s" --init-seed $s
    if ($LASTEXITCODE) { throw "Training failed for seed $s" }
}
& $py -m dev_slm_liquid.supplied_replication $tok checkpoints/supplied/run1 $root reports/supplied_phase1b_repeat.json
```

The CLI default remains seed 1701. The evaluator recreates each step-zero control from the seed in its own checkpoint. A new CUDA training trajectory can vary numerically even with a fixed seed.
