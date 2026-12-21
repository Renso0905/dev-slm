# Bi-Liquid BACA v6.3 · Audit of 6M variants and their 3M parents

**Keep v6.0 — 6M (Balanced) as the default.** v6.2 — 6M (Variable Depth) with half input gain reached 175/288 reordered groups at four passes and retained all 432 wheel pairs at two. Neither setting cleared both language thresholds. The earliest saved evidence of the seed split is in game-only practice, before the first mixed story batch.

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.2 study](BI_LIQUID_V62.md) · [Replay and cosine scores](../reports/bi_liquid_v63_audit.json) · [Checkpoint traces](../reports/bi_liquid_v63_trace.json) · [Gradient and timing data](../reports/bi_liquid_v63_controls.json)

## Does half-gain add to variable depth?

All rows use the three saved seeds 1701, 1702 and 1703. Gain multiplies the added **input** residual after Prelude and before the Core. The output block runs unchanged. No optimizer steps were taken. We replayed the historical four-wording panel and the eight v6.2 demonstration permutations. These are exploratory comparisons on reused panels.

| Weights | Passes | Gain | Groups /36 | Reordered /288 | Wheels /432 | Fresh accuracy | NLL | Reserve accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v6.0 — 6M (Balanced) | 4 | 1 | 14 | 117 | 420 | 45.27% | 2.741 | 37.61% |
| v6.0 — 6M (Balanced) | 4 | ½ | 22 | 162 | 420 | 44.42% | 2.790 | 36.80% |
| v6.2 — 6M (Control) | 4 | 1 | 14 | 110 | 391 | 45.35% | 2.740 | 37.45% |
| v6.2 — 6M (Control) | 4 | ½ | 20 | 158 | 426 | 44.49% | 2.790 | 36.60% |
| v6.2 — 6M (Control) | 2 | 1 | 8 | 63 | 390 | 43.76% | 2.849 | 35.80% |
| v6.2 — 6M (Control) | 2 | ½ | 15 | 114 | 428 | 42.35% | 2.935 | 34.41% |
| v6.2 — 6M (Variable Depth) | 4 | 1 | 17 | 134 | 413 | 45.17% | 2.755 | 37.26% |
| v6.2 — 6M (Variable Depth) | 4 | ½ | **22** | **175** | 426 | 44.32% | 2.807 | 36.53% |
| v6.2 — 6M (Variable Depth) | 2 | 1 | 17 | 137 | 418 | 45.00% | 2.762 | 37.24% |
| v6.2 — 6M (Variable Depth) | 2 | ½ | 21 | 171 | **432** | 44.19% | 2.817 | 36.33% |

At four passes, halving gain on Variable Depth added five groups, 41 reordered groups and 13 wheel pairs. Against v6.0 — 6M (Balanced) at half gain, the reordered gain of 13 came from **0 / +15 / −2** across seeds. Both models reached 22 groups but swapped two group identities on 1702. Two passes with half gain gained nine reorders over original half gain, at the cost of one primary group. At two passes and half gain, Variable Depth beat the matched fixed-depth control by six groups, 57 reorders and four wheels. Seed 1701 still solved zero primary groups and zero reorders throughout.

The language gate requires 21,873 correct predictions out of 49,152 (44.5%) and NLL ≤2.80. Half gain with four passes fell 87 hits short and two passes fell 153 short. Even the narrow control at half gain fell seven hits short. The combination improves some decisions but cannot establish where the information was learned. On the matched four-pass control, half gain alone recovered 35 wheel pairs. A single evaluation setting can obscure the effect of training.

## Why the control moved from 420 to 391

We reproduced both sets of wheel scores through the same CPU scorer, including each panel count. All lost strict pairs involved wrong words. Requiring the newline removed zero additional pairs in either control. The three seeds lost 17, 14 and 0 pairs and gained 0, 2 and 0. Net changes by panel were −12 clean, −4 delay and −13 majority. The reordered changes by seed were 0, +7 and −14.

1. **Data and optimization.** We verified the same #93 source fingerprints, regenerated the same mixed stream hashes and checked 2,899,968 targets per fit. The code uses the same fused AdamW, 0.001 peak rate, 24/96 warmup and cooldown, 0.01 decay, clipping at 1.0 and BF16 autocast. The control callback supplies four passes throughout. The v6.1 equal-width replay ended at the original 6M fingerprint for all three seeds.
2. **Initialization.** The [v6.2 protocol](BACA_V62_PROTOCOL.md) shrank the step MLP from 1,280 to 1,278 to stay below the entry cap. Reconstructing both initial fingerprints exposed a second consequence. The first linear layer draws its bias after its weight. Removing two rows of 576 weights moved the random draw for every one of the 1,022 shared expansion biases. All other overlapping coordinates matched. The original 256 units were copied and new outgoing weights were zero, so these changed biases were initially invisible to prediction.
3. **First backward pass.** On the first mixed batch of every seed, wrapping the original width in the v6.2 control code gave bitwise identical hidden states and gradients. At width 1,278 hidden states still matched, but both step weight gradients differed on shared coordinates. Copying just the wider model's overlapping biases into the narrow model removed the outgoing projection gradient discrepancy (norm 0.0061–0.0075). The first layer's gradient difference remained (0.00046–0.00053). This isolates an initial divergence before AdamW runs. Assigning a specific number of final wheel losses to bias initialization versus width-dependent arithmetic would require matched retraining.

Use **391** for the matched four-pass schedule comparison (+22 wheels, +24 reordered). Use **420** for deployment comparisons (−7 wheels, +17 reordered). Keep width, expansion tensors and schedule fixed except for the factor under test. The original and narrow references should remain distinct.

## Where seed 1701 separated

![Matching evidence, other outcomes, game and story entropy, matcher and write norms across the direct ancestors](BI_LIQUID_V63_TRACE.svg)

Each cell is mean final-query probability on the three matching outcomes in 384 prompts. Uniform attention gives 3/63 or 4.76%. The trained wheel Core had no matcher. Init reconstructs the exact random projection added to that Core. Short context and rehearsal both began there. Only rehearsal fed agreement.

| Stage | Updates from matcher init | 1701 | 1702 | 1703 |
|---|---:|---:|---:|---:|
| Wheel Core + new matcher | 0 | 14.69% | 17.15% | 15.21% |
| Short context, separate branch | 768 | 0.72% | 20.19% | 17.33% |
| Rehearsal | 2,304 | 2.41% | 19.82% | 19.67% |
| Agreement | 3,072 | 2.99% | 24.65% | 25.07% |
| Mixed formats | 3,840 | 6.87% | 56.28% | 50.55% |
| v5.9 — 3M (Balanced) · #93 | 4,608 | 6.76% | 53.64% | 53.37% |

By rehearsal the gap was already about 17 percentage points. The largest increase for both successful seeds was **during formats**, at +31.63 and +25.48 points over 768 updates versus +3.88 for 1701. No saved stage shows 1701 above 40%. Sparse snapshots cannot exclude a transient peak or locate an exact transition step. A random matcher can attend to outcome positions without distinguishing cue combinations. At #93, 1701 assigned 6.76% to three matching outcomes and 19.86% to nine others, almost equal per position.

The #93 matcher norms were 5.26 / 5.23 / 5.56. Game-probe matcher gradient norms were 0.0119 / 0.1469 / 0.2089. These are fresh FP32 next-token gradients on one fixed 32-window game batch, with a separate same-size story probe. Historical optimizer gradients were unavailable. The scorecard also records write norms, both probe gradients, final-position entropy in nats at matched length 63, per-case margins against the opposite answer and error counts. We rechecked fingerprints after every probe.

## Are the held-out cues indistinguishable?

The game stream never targeted *hot*, *cold*, *summer* or *winter*. The actual mixed continuation contained **343, 343, 83 and 54** story targets respectively on every seed. Suppression of a never-targeted token cannot by itself explain this test. The expected answers are wheel symbols.

Mean cosine over distinct within-set pairs, averaged across seeds. Each row compares eight practiced cues (28 pairs) with four held-out cues (6 pairs). For contextual vectors we substitute each candidate at the first query cue slot following the same 96 source prefixes, then average within each prefix.

| Weights | Frozen E₀ | Trained E₁ | Combined embedding | Prelude | After input block |
|---|---:|---:|---:|---:|---:|
| v6.0 — 6M (Balanced) | .195 / .214 | .213 / .123 | .547 / .610 | .528 / .576 | .514 / .569 |
| v6.2 — 6M (Control) | .195 / .214 | .214 / .122 | .547 / .610 | .528 / .576 | .516 / .568 |
| v6.2 — 6M (Variable Depth) | .195 / .214 | .212 / .125 | .547 / .609 | .527 / .576 | .494 / .525 |

Held-out E₁ rows were less similar on average. The modest contextual gap was present before the input block and varied by seed. These small panels give no clear evidence of a shared collapsed direction. They cannot establish that the rule circuit uses the available distinctions.

On paired single-wording trials, every setting scored **0/36** complete groups for new cues, BXA and BAX separately. Variable Depth with four passes and half gain answered 234/288 familiar words, 75/288 new-cue words, 99/288 BXA and 116/288 BAX. On 1702 the matching attention was 54.1% for familiar cues, 34.6% for new cues and **66.4% for BAX**. Even strong targeting can coexist with complete-group failure. Measure what the values encode and how they are read out before attributing the whole failure to key alignment.

## RTX 3080 latency

| Passes | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| Full gain, ms per prediction | 8.31 | 8.50 | 9.08 | 9.61 | 10.21 |
| Full gain, predictions/s | 120.3 | 117.6 | 110.1 | 104.1 | 98.0 |

The two-pass gain over four was 6.8% end to end. Half gain measured 116.6 and 109.1 predictions/s at two and four passes. These are existing variable-depth weights, eager FP32, batch one, a fixed 63-token prefix, full recomputation and greedy next-token selection on device. After ten warmups per depth we rotated depths, timing synchronized blocks of 32 calls. We report the median across seeds of each seed's median of five blocks (two for half gain). Timing excludes tokenization, host transfer and sampling. Cache-based generation may differ.

## Training plan after the audit

These are proposed paired experiments. This audit did not train a v6.3 model. Preserve the external benchmark seal, frozen memory checks, model entry cap and identical next-token budgets. Keep training examples independent of the evaluation prompts. Report individual seeds and complete groups alongside attention.

1. **Start at matcher initialization.** Pair the unchanged rehearsal → agreement → formats path with 2× learning rate and zero decay on match/write only. Add a separate temperature arm with a positive scale floored at 6. Preserve the same initial scale and record the learned scale. Probe every 96 updates on a disjoint game panel, including both-axis selectivity, margins and gradient norms. Test >40% matching mass on every seed **after formats** and retention through #93. The retrospective rehearsal stage is already 100% games. A 75/25 warm-up would introduce stories earlier, so test it separately at the mixed stage with a compensating schedule to preserve exposure.
2. **Separate training seeds from reader seeds.** Six new matcher and data seeds can be paired two per archived wheel parent. Report the three parent clusters. Six independent end-to-end seeds would require new upstream readers, wheel fits and verification. The existing bundle loader and archived reference checks recognize three lineages. Do not relabel those checkpoints.
3. **Compare fixed and variable depth at one width.** Reuse identical expansion tensors. Shuffle 512 updates each at 2, 4 and 6 passes. Test the proposed skip multiplier √(2N) and outgoing initialization multiplier 1/√(8N) with N=6 in a separate initialization experiment. Scaling an already learned step projection changes the inherited function, and the newly widened outgoing columns start at zero. Record initial logits and greedy agreement, and avoid treating a rescaled warm start as a schedule-only control. Score 1/2/4/6/8 passes, two and four at half gain, and matched RTX 3080 timings. Require no eight-pass regression and ≥418/432 equivalent wheels, then apply the stricter default gates.
4. **Test binding before combining interventions.** On paired surfaces measure the change in scalar writes and the final margin when swapping only demonstrated outcomes between twins at evaluation. Separately test consistent cue relabeling on 25–50% of game windows with approximately 1,000 distinct atomic story tokens and 100 disjoint evaluation identities. Reserve BXA/BAX and the evaluation cue set. Restrict order jitter to training orders, vary spacing by 0–2 neutral tokens, and preserve total targets. Compare the retained shifted head with a zero-contribution four-value content head, checking exact step-zero predictions and a live gradient into the new branch. Account for all added parameters in a width-matched control. Treat E₁ cosine regularization and a frozen-input skip as separate ablations given the weak collapse evidence. Require nonzero complete groups on both transfer axes, story accuracy near 45% and wheel retention near 420/432 on untouched panels.

The v6.2 independent key projection copied the existing matcher, extra write channels copied the original write, and feedback began at zero. Their disappointing endpoints do not by themselves show a cold start. Check early drift on matched training batches.

## Reproduce the audit

Run from the repository root in the project's CUDA Python environment. The positional inputs are the verified tokenizer, filtered cache and checkpoint directories in the order shown. Use the #90 through #93 fit JSON files alongside the Core snapshots. Choose unused destination filenames. The scorers refuse to overwrite a prior result.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$inputsV63 = @($tokenizer, $cache, $v49, $wheels, $contextTransfer, $interactions, $formats, $balanced, $six, $v62)
python -u -m dev_slm_liquid.v63_audit @inputsV63 checkpoints/replay.json
python -u -m dev_slm_liquid.v63_controls @inputsV63 checkpoints/controls.json
python -u -m dev_slm_liquid.v63_trace @inputsV63 checkpoints/trace.json
python -m pytest -m "not gpu" tests/test_liquid_v63.py
```

The timing samples depend on system load. The two reference widths, historical panel hashes, endpoint fingerprints, prior parent diagnostics and repeated score identities serve as replay checks. These internal results do not measure external entailment.
