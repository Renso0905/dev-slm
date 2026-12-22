# Bi-Liquid BACA v6.3 — 3M (Matcher Study)

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Preflight measurements](BI_LIQUID_V63_PREFLIGHT.md) · [Pinned streams and starts](../reports/bi_liquid_v63_matcher.json) · [Runner](../dev_slm_liquid/v63_rescue.py) · [Report](../dev_slm_liquid/v63_rescue_report.py)

## Which checkpoints went to 6M?

The [6M continuation study](BI_LIQUID_V63_EXPANSION.md) follows all six 3M controls. Standard training gave the highest totals on both conditional reasoning panels. The temperature arm also cleared the attention criterion on every seed, but solved nine fewer primary groups and 71 fewer reorders.

| 3M training arm | Above 40% at both stages /6 | Primary /72 | Reordered /576 | Strict wheels /864 |
|---|---:|---:|---:|---:|
| Control | 6 | 63 | 506 | 834 |
| Optimizer | 4 | 44 | 350 | 840 |
| Temperature | 6 | 54 | 435 | 831 |

## Question and scope

Can the matcher reliably target relevant evidence during format practice and retain that ability during mixed story practice? This experiment trains only the shared Core and matcher under the 3M cap. The inherited reader, vocabulary, Prelude, Coda and memory remain frozen. The default remains [Bi-Liquid BACA v6.0 — 6M (Balanced)](BI_LIQUID_V6_BALANCED.md). The external benchmark remains sealed.

The experiment is also called matcher rescue. In the local results, `control`, `optimizer` and `temperature` identify the three arms of this 3M study. The [6M control from v6.2](BI_LIQUID_V62.md) belongs to a separate comparison.

Each row below uses one archived wheel parent and a fresh matcher and game seed. Each seed gets all three fits. Their order rotates to distribute first, second and third positions evenly.

| Parent | Seed | First | Second | Third |
|---|---|---|---|---|
| 1701 | 6301 | Control | Optimizer | Temperature |
| 1702 | 6303 | Optimizer | Temperature | Control |
| 1703 | 6305 | Temperature | Control | Optimizer |
| 1701 | 6302 | Optimizer | Temperature | Control |
| 1702 | 6304 | Temperature | Control | Optimizer |
| 1703 | 6306 | Control | Optimizer | Temperature |

The paired design compares each intervention to the control under the same seed. Reader lineage and wheel weights vary together. The six training seeds share three parent lineages. Report every seed, including unsuccessful runs.

- **Control** uses a fixed scale of 6 and fused AdamW with peak learning rate 0.001 and decay 0.01.
- **Optimizer** changes only the matcher and scalar write projections to peak rate 0.002 and zero decay.
- **Temperature** learns the softmax scale from 6 with a floor of 6, peak rate 0.001 and zero decay on that scalar. The other parameters keep the control settings.

All fits train for four passes with full backpropagation, BF16 autocast and gradient clipping at 1.0. Each stage starts a fresh optimizer with 24 warmup and 96 cooldown steps. The same filtered story slice serves every fit. The training loss uses the next token of each forward observation. No diagnostic answers enter the loss.

| Stage | Updates | Cumulative | Story windows per batch |
|---|---:|---:|---:|
| Rehearsal | 2,304 | 2,304 | 0 |
| Agreement | 768 | 3,072 | 0 |
| Mixed formats | 768 | 3,840 | 0 |
| Balanced | 768 | 4,608 | 16 |

Each update has 32 windows × 59 targets. Each fit has 8,699,904 targets. The 18 fits have 156,598,272 targets. No checkpoint selection or early stopping enters the comparison.

## Measurements and gates

Before training and every 96 updates, score the same 384 paired prompts across four wordings on the preflight monitor. Record final-query attention on matching outcomes, other outcomes and all remaining positions, the local feature cosine gap, game and story attention entropy, four cue-case margins, correct and opposite words, complete groups, scale and projection norms. Gradient norms are separate FP32 probes on fixed game and story batches, computed with autograd.grad after the training gradients have been cleared. The story gradient probe uses the first balanced story batch. It measures sensitivity on a fixed sample, not generalization. The stage log loss is the mean over the last 96 updates.

1. **Emergence** requires more than 40% matching attention at update 3,840 for all six seeds of the same arm.
2. **Persistence** requires more than 40% again at 4,608 for those same seeds. An earlier excursion above the threshold is reported separately.
3. **Reasoning** compares final aggregates with the paired control on the historical four-wording groups (/72) and v6.2 reordered groups (/576). The report flags retention if both totals meet or exceed control. Report per-parent tradeoffs and strict wheel pairs (/864) as well. A gate result alone does not promote a model.
4. **Integrity** requires the pinned parent and stream hashes, identical shared initialization, immutable protected weights and successful live memory checks before and after the balanced-stage midpoint revision. Stage checkpoints are reloaded before continuing. The final scorer evaluates the last model at four passes and checks its fingerprint again.

## Reproduction

Use the same pinned tokenizer, filtered cache, frozen v4.9 bundles and trained wheel checkpoint directories as in the preflight. The output directory must be local and unused for a new experiment.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/rescue-repeat'
python -u -m dev_slm_liquid.v63_rescue $tokenizer $cache $v49 $wheels $out
python -m dev_slm_liquid.v63_rescue_report $out "$out/summary.json"
```

Each seed/arm subdirectory contains initial diagnostics, four Core snapshots and stage traces. A result.json is written only after the final evaluation. The reporting command requires the full set of 18 results. It preserves the stage endpoints and attention curves, with full intermediate diagnostics available in the local stage files. If interrupted, keep the partial fit directory separately before using `--resume`. The runner reuses completed results and starts any unfinished fit from the pinned initial state. Never run two writers in the same directory.
