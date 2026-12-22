# Bi-Liquid BACA v6.8C — Do AdamW moments carry the evidence response?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Rehearsal windows](BI_LIQUID_V68B.md) · [Training](../dev_slm_liquid/v68c_train.py) · [Evaluation](../dev_slm_liquid/v68c_eval.py) · [Scorecard](../reports/bi_liquid_v68c.json)

**6302 developed the response with 6301's optimizer moments. Giving 6302's moments to 6301 did not reproduce it.** With the same batches and the same source of moments, the outcome depended strongly on the weights entering update 1,345. Inherited moments affected timing and magnitude. Clearing all moments had a large effect on the size of the first updates, complicating its interpretation.

![First recurrent layer response across four AdamW interventions for both seeds](BI_LIQUID_V68C.svg)

## Experiment

The [previous comparison](BI_LIQUID_V68B.md) varied updates 1,345–1,440 and then restored each seed's own stream. Here **all eight continuations received the same ordered batches for the entire 960 updates**. We used stream 680201, the earlier independent window followed by its own continuation. Both seeds share frozen reader 1701.

We reconstructed both runs to update 1,344, checked every archived 96-update loss block and checkpoint fingerprint, then copied the recipient weights and changed only the optimizer moments. Both preserved arms replicated the earlier independent runs exactly through 1,440, including all 25 window fingerprints, block loss and evaluation controls. The labels and corrected reads entered only the frozen evaluation.

| Arm | First moment and second raw moment at the fork |
|---|---|
| Preserved | Both recipients kept all their own averages |
| Cleared | Zeroed both averages for all 20 trainable Core tensors |
| Exchanged | Copied the sibling's averages for all 20 tensors, matched by parameter name and shape |
| First layer cleared | Zeroed both averages for the weight and bias of the first linear layer inside the recurrent update, preserving the other 18 tensors' moments |

AdamW counters stayed at 1,344. All arms used the same random states, absolute warmup and decay schedule, learning rates, clipping, depth, weight decay and causal next-token loss. Each continuation saw 1,812,480 targets. Each complete trajectory including its prefix saw 4,349,952. Replaying each prefix only once yielded 19,574,784 actual training targets. The scorecard includes hashes of both moment tensors together for each parameter, window and suffix hashes, loss blocks and checkpoint fingerprints.

## Results on the reserved panel

Each of 300 groups requires eight full-vocabulary greedy answers. Native uses learned attention. Corrected supplies only the three matching demonstration locations at the last read. Agreement measures whether the mean matching write has the sign preferred under forced unit reads.

| Seed | Moments | First-layer D at 1,536 | At 2,304 | Corrected groups at 1,536 → peak → end | End agreement | End native groups |
|---|---|---:|---:|---:|---:|---:|
| 6301 | Preserved | -0.008 | -0.058 | 0 → 0 → 0 | 45.6% | 0 |
| 6301 | Exchanged | -0.016 | -0.027 | 0 → 0 → 0 | 50.0% | 0 |
| 6301 | All cleared | 0.007 | 0.010 | 0 → 0 → 0 | 49.8% | 0 |
| 6301 | First layer cleared | -0.026 | 0.147 | 0 → 8 → 6 | 51.0% | 1 |
| 6302 | Preserved | 1.421 | 1.536 | 37 → 58 → 9 | 70.6% | 0 |
| 6302 | Exchanged | 0.496 | 1.283 | 3 → 26 → 7 | 65.4% | 1 |
| 6302 | All cleared | -0.071 | 0.002 | 0 → 0 → 0 | 54.2% | 0 |
| 6302 | First layer cleared | 0.839 | 1.785 | 3 → 48 → 12 | 66.2% | 0 |

**First-layer D** swaps the sampled layer into its seed's frozen 1,344 model. The question features, prefix, scalar evidence and remaining parameters stay fixed. For the correct-versus-opposite logit margin M and supplied scalar c, D averages (M(c) − M(−c)) / 2. A larger positive value means the read favors the correct direction more strongly. It is possible to improve this contrast while another word still wins. We sampled every four updates through 1,440, then every 96 through 2,304.

## What the interventions establish

### Holding the source of moments fixed

The preserved and exchanged arms complete a two-by-two comparison. We can hold the source of optimizer moments fixed and change only the starting weights, or do the reverse. Both seeds have the same frozen reader. With either source of moments, 6302's weights led to a stronger evidence response by 1,536.

| Starting weights | Moment source | Full corrected D at 1,536 | Full corrected D at 2,304 | Signed response to unit reads at 2,304 |
|---|---|---:|---:|---:|
| 6301 | 6301 | −0.016 | −0.221 | −0.548 |
| 6301 | 6302 | −0.057 | −0.041 | −0.218 |
| 6302 | 6301 | 0.752 | 1.773 | 3.618 |
| 6302 | 6302 | 2.653 | 2.003 | 3.418 |

Full corrected D uses each current model's own evidence. At 1,536 the average difference from changing the starting weights from 6301 to 6302 was +1.739 logit units. The corresponding change of moment source averaged +0.930. By 2,304 those contrasts were +2.019 and +0.206. These are descriptive averages of two paired differences each. The early moment effect was concentrated in the 6302 recipient, where keeping its own moments raised D by 1.901 at 1,536. The 6301 recipient gained no corrected groups from either source across the entire trace.

The unit-read check supplies +1 and −1 independent of writes and orients the margin difference afterward. The same separation appears under this control. The negative-forward convention was selected from prior observations of 6302, so a negative value may indicate reversed interpretation.

### Clearing moments

- **All Core moments.** Neither seed solved any corrected groups across the sampled checkpoints. For 6302 the first 96 updates had mean loss 2.544 versus 2.422 with preserved moments. The final block was still worse at 2.393 versus 2.206.
- **Only the first recurrent linear layer.** For 6302 the isolated layer response lagged at 1,536 and recovered by the end. Corrected groups peaked at 48 at 1,632 versus 58 with all moments preserved. This specific layer's inherited averages were dispensable for a strong response under these conditions.
- **A partial change in 6301.** Clearing just that layer's averages produced the first sampled corrected groups at 2,016 and a peak of eight at 2,112. Its endpoint agreement was 51.0% and first-layer D was 0.147. On the reassigned cue panel it ended at four groups versus zero in the preserved arm. This limited effect deserves replication.

On the reassigned panel, 6302 ended with 13 corrected groups when preserved, six when exchanged, zero when fully cleared and eight when only the first layer was cleared. This panel reuses the earlier grammar and targets. The native scores in the main table show how little of the diagnostic capability was available with learned attention.

## Size of the first updates

The absolute learning-rate schedule stayed fixed. Clearing both moving averages while retaining AdamW's step counter changes how it scales gradients. The table gives the Frobenius norm of the change to the first linear layer's weight matrix from 1,344 to 1,348, before any scoring decision.

| Seed | Preserved | Exchanged | All cleared | First layer cleared |
|---|---:|---:|---:|---:|
| 6301 | 0.229 | 0.279 | 2.678 | 2.898 |
| 6302 | 0.218 | 0.274 | 2.749 | 2.769 |

Zeroing the averages changed the effective update size substantially. A failure after clearing cannot establish that the erased moments encoded a specific solution. Exchange also changes the relationship between each local gradient and its accumulated scale.

## Limits and next test

The shared continuation eliminates the seed-specific follow-up streams in v6.8B. This still involves only two starting histories, one reader and a single continuation stream. The weights reflect all earlier training. There is no proof of a particular pre-1,344 example or an initialization rule that reliably produces the effect. The isolated layer could also become less compatible with the fixed background as training continues.

A useful next comparison would clear only AdamW's first moment while preserving the second moment, then test a second-moment intervention with the initial update size matched to the preserved control. Track both update norms and the same response measures. This would help separate the value of accumulated gradient direction from the effect of changing the scale of updates. Use earlier matched forks to date the weight dependence once that comparison is resolved.

Keep **Bi-Liquid BACA v6.0 — 6M (Balanced)** as the default. No promotion or expansion follows from these diagnostic interventions.

## Reproduction

Use a fresh output directory and the original CUDA environment, tokenizer, v4.9 reader root, wheel directory, rescue controls, archived rehearsal snapshots and filtered story cache. The training command reconstructs both starts and runs all eight branches. The evaluator uses the function-preserving expansion, four passes and input gain 0.625.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v68c-repeat'
python -u -m dev_slm_liquid.v68c_train $tokenizer $root $wheels $rescue $replay $out
python -u -m dev_slm_liquid.v68c_eval $tokenizer $root $rescue $replay $cache $out "$out/results.json"
python -m pytest -q tests/test_liquid_v68c.py
```

In each trace, `first` and `recurrence` use the early background. `D` uses the current model's corrected read. At 1,440, 1,536 and 2,304, `receiver` holds only the earlier evidence fixed, `restore_first` additionally reinstates the earlier first layer, and `fc` changes only the columns multiplying question features by evidence in the early model. `unit` reports responses to identical ±1 reads, oriented after scoring by the prior negative-forward convention. `reassigned` uses the v6.8A rearrangement at 1,440 and 2,304.
