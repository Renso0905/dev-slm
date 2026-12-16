# M11 capacity sweep, controls and small models

These historical runs used the original cue generator at `9af538d`. The [corrected comparison](M11_CUE_FIX.md) explains the one-link opposition error. Use a fresh run directory for version 2 and avoid pairing either version with the other's training logs.

**Keep M10b as the reference.** None of the four mixed capacities improved overall accuracy over the matched 10M baseline. The conventional dense control had the highest total, but its five-answer lead is uncertain. At 2M, the 50% model gained four answers over its random-initialization baseline. Neither comparison establishes reliable improvement in two-link reasoning.

## 10M continuation

All rows use seed 1701. The [scorecard](../reports/m11_sweep.json) contains the paired estimates, per-loop traces and branch-off diagnostics. Scores below are correct answers. The intervals are paired differences in percentage points relative to M10b.

| Model | Mutual /702 | Combinatorial /750 | Overall /1,452 | Isolated /1,332 | Overall change [95% interval] | Peak GB |
|---|---:|---:|---:|---:|---:|---:|
| M10b, 0% | 350 | 202 | 552 | 520 | Reference | 4.74 |
| Mixed 25% | 348 | 203 | 551 | 520 | −0.07 [−0.69, +0.56] | 5.52 |
| Mixed 50% | 346 | 200 | 546 | 515 | −0.41 [−0.99, +0.14] | 6.10 |
| Mixed 75% | 336 | 204 | 540 | 510 | −0.83 [−2.21, +0.40] | 6.64 |
| Mixed 100% | 338 | 209 | 547 | 516 | −0.34 [−1.81, +1.05] | 7.18 |
| Static 50% | 347 | 197 | 544 | 513 | −0.55 [−1.31, +0.20] | 6.18 |
| Quad-only 50% | 349 | 202 | 551 | 521 | −0.07 [−0.69, +0.62] | 5.89 |
| Dense control | 345 | 212 | 557 | 529 | +0.34 [−1.61, +2.34] | 5.02 |

All eight models passed zero mastery gates. The 100% mixed model's seven extra combinatorial answers include three two-hop and four three-hop answers. The corresponding combinatorial interval spans −0.69 to +2.52 points. Its loss of 12 mutual answers outweighed that gain. All four mixed capacities used more memory than M10b.

### Did context-dependent cooperation help?

At 50% capacity, the mixed model gained two answers over static gates and lost five to Quad-only groups and eleven to the dense branch. The paired intervals for all three overall differences include zero. Gates varied with the input in the mixed model. Static gates showed exactly zero variation across prompts on every pass.

| Complete cue pairs /32 | One-link opposition | Balanced two-link opposition | One-link temporal | Two-link temporal |
|---|---:|---:|---:|---:|
| M10b | 14 | 1 | 5 | 0 |
| Mixed 25% | 15 | 1 | 5 | 1 |
| Mixed 50%, 75%, 100%, static and Quad-only (each) | 14 | 1 | 5 | 0 |
| Dense control | 21 | 6 | 1 | 1 |
| Dense branch disabled after training | 23 | 3 | 1 | 0 |

The dense result warrants a repeat. Its six complete balanced opposition pairs fell to three when the branch was disabled. On the simpler two-opposition prompt without a balancing fact it scored **zero** complete pairs. No 10M condition solved more than one of the 16 complete groups in any link-switching test. Performance remains sensitive to phrasing and evidence.

One difference deserves a closer test. At the last prompt position on pass eight, the dense branch's residual RMS was 0.249 versus 0.0157 for mixed 50%, about 16 times larger at identical parameter count. Thus the branches differed in how strongly they changed the shared state. This observation alone cannot explain the accuracy difference. Replicate the dense result and compare branches with similar residual scales before investing in larger groups.

## 2M from random initialization

| Model | Parameters | Mutual /702 | Combinatorial /750 | Overall /1,452 | Isolated /1,332 | Validation loss |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1,969,412 | 116 | 114 | 230 (15.84%) | 215 | 3.8084 |
| Mixed 50% | 1,983,412 | 116 | 118 | 234 (16.12%) | 219 | 3.8037 |

The common weights had identical hashes and initial validation loss (23.5187 nats). The mixed model fixed 21 answers and lost 17, for a net change of +0.28 percentage points [−0.95, +1.36]. Both solved 3/32 balanced two-link pairs and zero complete link-switch groups across all four conditions. Disabling the mixed branch reduced one-link opposition from 16 to 14 complete pairs, compared with 17 for the separately trained baseline. The model used the branch, but this short scratch run offers little evidence of better transfer.

## Design and limits

The 10M comparison reuses the [M11 pilot](M11.md) and its M10b reference. Six additional continuations used the same Stage 2 checkpoint, seed 1701, diverse bound curriculum, 512 updates, 1,572,864 scored targets, optimizer and learning-rate schedule. The new branch alone used 10× the base learning rate. The percentage describes eligible SwiGLU dimensions. The independent projection remains active even at 100%.

The static and dense controls match the 50% mixed model's parameter count. Static gates use a constant input, so their values can change during learning but stay fixed across prompts at inference. The dense control adds an ordinary SiLU bottleneck. The Quad-only control matches eligible width and has a different edge and parameter count. The sweep varies both capacity and compute. It cannot identify the best allocation at a fixed wall-time budget.

The 2M pair uses the same 8,192-token vocabulary, 256 hidden channels, four query heads, two KV heads, a 320-channel feedforward layer and rank-8 LoRA. The cooperative variant has 160 Singles, 28 Duals, 14 Quads and 6 Octos. Both runs start from the same random base weights. The source digest covers the common state before the zero-output branch is attached. Both models rebuild their own initial and final memory keys from the same frozen observations. Neither loads a pretrained checkpoint. Both use the same 512-step curriculum and a peak learning rate of 0.001 for all parameters. This measures early learning at a small budget. The two model sizes differ in training history, width and learning rate, so a direct comparison between them cannot isolate the effect of initialization.

Within each size, the comparison verifies the source digest, window plan, budget, generated text and memory packing, evaluation protocol and ordered trial IDs. Model-dependent retrieval can diverge. The checkpoint and key hashes must match the source files. Mode B has no supplied premises or session history. Paired 95% intervals resample entire chains 5,000 times. They describe chain variation in one seed, with no multiple-comparison correction. Treat small differences as exploratory.

The fixed-evidence tests use 16 worlds with unfamiliar labels. For cue switching, a complete pair requires both questions correct for the same evidence. For link switching, a complete group requires all four variants correct. The branch-off diagnostic uses the trained weights and recomputes the inputs without the added branch. It tests dependence at inference. The separately trained baseline tests the effect of the whole training intervention.

## Reproduction

Use the local artifacts described in [M11](M11.md), including the M10b Mode B record, the pilot and the eager reference diagnostics. Run new conditions from the repository root in PowerShell. Each run and evaluation requires a fresh output directory. Skip completed conditions when reusing artifacts. The scorecard generator refuses to overwrite an existing file.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$py = '.\.venv\Scripts\python.exe'
$root = 'runs/m11_sweep_1701'
foreach ($spec in 'p25 dynamic 25','p75 dynamic 75','p100 dynamic 100','static static 50','quad quad 50','dense dense 50','small0 dynamic 0','small50 dynamic 50') {
    $arm, $mode, $pct = $spec.Split(' ')
    $run = "$root/$arm"
    $init = @()
    $ref = @('--reference-run','runs/m10b_10m_v8k_cue_diverse_bound','--reference-log','runs/m10b_comparison/cue_div_bound.json')
    if ($arm -like 'small*') {
        $init = @('--scratch-2m')
        $ref = @()
        if ($arm -eq 'small50') {
            $ref = @('--reference-run',"$root/small0",'--reference-log',"$root/small0-eval/candidate.json")
        }
    }
    & $py -B -m dev_slm.train.continuation --curriculum cue_diverse_bound --scn-mode $mode --scn-percent $pct --output $run @init
    if ($LASTEXITCODE) { throw "Training failed for $arm" }
    & $py -B -m dev_slm.eval.m11 --run $run --output "$run-eval" --mode-b @ref
    if ($LASTEXITCODE) { throw "Evaluation failed for $arm" }
}
& $py -B -m dev_slm.eval.m11_sweep --root $root --output "$root/scorecard.json"
```
