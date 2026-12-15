# Stage 3 • Memory-aware continuation of the 10M checkpoint

**Keep Stage 2 as the reference model.** The continued checkpoint did not improve either entailment score. Extra training with the older memory system showed a similar drop. No fresh model was trained.

## Paired results

All three checkpoints used the same M4–M6 inference policy on the same 1,452 Mode B trials. Session access was disabled. The 48-chain column excludes the five chains with known cross-suite overlap.

| Checkpoint | Mutual, 702 trials | Combinatorial, 750 trials | Overall, 53 chains | Isolated, 48 chains |
|---|---:|---:|---:|---:|
| Stage 2 | 146 (20.80%) | 140 (18.67%) | 286/1,452 (19.70%) | 272/1,332 (20.42%) |
| Continued control | 130 (18.52%) | 134 (17.87%) | 264/1,452 (18.18%) | 249/1,332 (18.69%) |
| Continued with M4–M7 | 130 (18.52%) | 133 (17.73%) | 263/1,452 (18.11%) | 249/1,332 (18.69%) |

Relative to Stage 2, the integrated run gained 48 correct answers and lost 71. The largest net declines were in temporal relations (31 to 21 correct) and comparisons (46 to 39). Two-hop accuracy fell from 128/654 to 121/654. Three-hop accuracy stayed at 12/96. No model passed a mastery gate.

| Difference in percentage points | Observed | Paired 95% interval |
|---|---:|---:|
| Integrated vs Stage 2, mutual | −2.28 | −4.57 to −0.14 |
| Integrated vs Stage 2, combinatorial | −0.93 | −3.44 to +1.69 |
| Integrated vs Stage 2, overall | −1.58 | −3.41 to +0.07 |
| Integrated vs continued control, overall | −0.07 | −0.42 to +0.28 |

The intervals resample chains 5,000 times, preserving repeated trials. One initialization and one continuation seed cannot measure training-seed variation. The two matched continuations differed on the correctness of only nine answers. The data do not establish that M4–M7 caused the decline.

The first read, before any M6 follow-up, also fell from 285 to 264 correct. This rules out recursive follow-up as the sole explanation. The [paired scorecard](../reports/stage3_entailment.json) includes direct and recursive results, item counts, intervals, paired wins and losses, and source hashes.

## What changed

- The model configuration now saves the memory policy and call limit. The workbench, full evaluation and interactive CLI use the shared reader factory in `dev_slm/architecture.py`. Older checkpoints retain the legacy default. Session storage requires an explicit path or session name.
- The integrated training path uses M4 graph retrieval and M5 joint encoding of original observations. Retrieval starts from 48 visible tokens. Exact source episodes contained in the sampled window are excluded. No evaluation items or target labels enter the training process.
- On one row every fourth update, the M6 child search follows a candidate bridge. The model compares evidence using the likelihood of eight already visible prefix tokens. It accepted 62 of 128 expansions. Source selection is outside autograd. The language model receives gradients through the selected evidence and the subsequent predictions.
- On 1,024 rows, the M7 field condensed 640 preceding tokens into 512 cached positions. The cache is detached at the training boundary and kept independent for each row. The control uses the most recent 512 positions on those rows. Training never opens a session database.
- The control uses legacy two-hop retrieval without graph binding or recursive verification. Both arms use memory on three out of four updates. The integrated arm jointly encoded 2,029 source groups. Each arm regenerated its own dense keys after training. The original store and source run were preserved.

## Training protocol and limitations

Both runs started from `runs/m3_10m_v8k_stage2_100m/checkpoint_final.pt` with fresh optimizer states. Each sampled the same 4,096 non-overlapping windows from the existing Stage 2 **training** shards with seed 1701. This was a short repeat-exposure experiment. No new corpus was introduced.

Each of 512 updates used eight rows, a 64-token visible prefix, four registers, 384 next-token targets per row, and a sampled depth of four to eight core passes. This gives 1,572,864 scored targets per arm, excluding context and search computation. The objective was prefix-conditioned next-token cross-entropy, with no task-specific loss. Both used the repository's hybrid optimizer, a peak learning rate of 0.00006, warmup and cosine cooldown. The comparison matches target count and optimizer schedule. Compute costs differ. Neither final checkpoint was selected by benchmark results.

On the same 64 validation windows with memory off, loss dropped from 1.6404 to 1.6022 for the integrated model and 1.6021 for the control. This check is local to this experiment. The historical Stage 2 validation code samples differently.

## Additional controls

- [Binding test](../reports/stage3_binding.json) • When both possible endpoints were present, joint reading scored 133/256, compared with 127/256 before training. It solved every swap in only 2/64 groups. Reliable relational binding remains unproven.
- [Session test](../reports/stage3_context.json) • After 17,062 streamed tokens, the field held 550 of 584 live positions. Exact replay recovered all 20 source observations, with 16/20 answers correct versus 15/20 before training. All 20 predictions matched after reopening. The correction test retrieved the active record. This small factual recall test provides no evidence of improved entailment.

## Use and reproduce

Run PowerShell in the repository root. Use the continued checkpoint explicitly.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m dev_slm.eval.interact --run m7_10m_v8k_stage3 --prompt "Question: Which month comes before July?`nAnswer:" --choice June --choice October --choice April
```

The CLI smoke test returned April on this question, even after two follow-up searches. June is correct. The trace is useful for inspecting that failure. Add `--session demo` for persistent M7 context. Only `--observe` records a turn. The original checkpoint remains available under `m3_10m_v8k_stage2_100m`.

The following commands describe the exact run layout. Training refuses to overwrite an existing directory. Use the evaluation commands alone when the two continued checkpoints are present.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$py = '.\.venv\Scripts\python.exe'
& $py -B -m dev_slm.train.continuation --output runs/m7_10m_v8k_stage3
& $py -B -m dev_slm.train.continuation --control --output runs/m3_10m_v8k_stage3_control
& $py -B -m dev_slm.eval.continuation --output runs/stage3_comparison
& $py -B -m dev_slm.eval.binding_probe --run runs/m7_10m_v8k_stage3 --output runs/stage3_comparison/binding.json
& $py -B -m dev_slm.eval.context_probe --run runs/m7_10m_v8k_stage3 --output runs/stage3_comparison/context.json
```

The evaluation fixes seed 42, three trials per edge, four MET demonstrations, eight loops, 96 memory tokens, four calls maximum and no supplied premises. It verifies trial order, source checkpoint, training window plan and tokenizer/store hashes. The external harness stays read-only. Per-item logs and large artifacts stay under the ignored `runs/` directory.
