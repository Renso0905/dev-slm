# Bi-Liquid BACA v6.8B — What triggers 6302's recurrent evidence response?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Receiver localization](BI_LIQUID_V68.md) · [Training](../dev_slm_liquid/v68b_train.py) · [Full trace](../reports/bi_liquid_v68b.json)

**The state entering update 1,345 strongly influenced what the model learned from the next 96 batches.** The original 6302 window accelerated evidence use in 6302. It could be replaced without preventing the later response. Giving those exact batches to 6301 produced no comparable response. Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.

![First-layer response during and after the intervention](BI_LIQUID_V68B.svg)

## Controlled intervention

We recreated both reader-1701 rehearsals from their pinned wheel and matcher starts. At update 1,344 we copied the model, fused AdamW state including moments and step counters, and CPU and CUDA random states. We used the original absolute learning-rate schedule, four passes, gradient clipping and causal next-token loss. Only the 3M Core trained. No evaluation labels, forced reads or cue locations entered training.

| Arm | Updates 1,345 through 1,440 |
|---|---|
| Original | Recipient's historical batches |
| Exchanged | Other seed's historical batches at the same steps |
| Reordered | Same whole batches in a shared within-type permutation, seed 680202. Of 96 batches, 94 moved. |
| Independent | Identical newly generated window for both recipients, stream seed 680201 |

Every window contained 64 conditional game batches and 32 review batches, preserving each third review position and every opposite pair. Each recipient resumed its original 864 batches after the window. The later sequence was the same across arms within a seed and differed between seeds.

Every branch had 960 updates of 32 sequences with 59 targets each, or 1,812,480 continuation targets including 181,248 in the intervention. Each trajectory saw 4,349,952 targets including the common start. Sharing each prefix once yielded 19,574,784 actual training targets. All 24 historical loss blocks and common checkpoint fingerprints matched in both original runs. The 6302 original also matched all archived fine snapshots. We evaluated all eight runs every four updates from 1,344 through 1,440, then every 96 through 2,304.

## What the first layer learned

For a correct-versus-opposite logit margin M, D is the mean of (M(c) − M(−c)) / 2. The corrected scalar c uses the three matching demonstrations. A positive value means that the scalar helps choose the right direction. **First-layer D** replaces only the first linear layer in the shared four-pass recurrent update of the 1,344 recipient, keeping that seed's earlier evidence, question features, prefix and remaining weights fixed. It measures the functional change this layer carries into a common background. It does not measure the full model's accuracy.

| Seed | Window | First-layer D at 1,440 | At 1,536 | At 2,304 | Corrected groups at 1,440 → 1,536 → 2,304 | End agreement | Native groups at end |
|---|---|---:|---:|---:|---:|---:|---:|
| 6301 | Original | -0.006 | -0.012 | 0.029 | 0 → 0 → 6 | 54.2% | 0 |
| 6301 | Exchanged | -0.006 | -0.012 | -0.025 | 0 → 0 → 0 | 51.9% | 0 |
| 6301 | Reordered | -0.009 | -0.012 | -0.051 | 0 → 0 → 4 | 61.5% | 0 |
| 6301 | Independent | -0.002 | -0.014 | -0.020 | 0 → 0 → 2 | 56.6% | 0 |
| 6302 | Original | 1.047 | 1.649 | 1.606 | 15 → 56 → 18 | 74.5% | 1 |
| 6302 | Exchanged | 0.465 | 1.507 | 1.636 | 0 → 50 → 9 | 70.6% | 1 |
| 6302 | Reordered | 0.656 | 1.445 | 1.756 | 2 → 37 → 9 | 69.0% | 1 |
| 6302 | Independent | 0.276 | 1.479 | 1.660 | 0 → 44 → 12 | 71.3% | 2 |

Each group requires eight full-vocabulary greedy answers. The panel has 300 groups, 1,200 opposite pairs and 2,400 questions. Agreement compares the mean write sign with the preferred sign under forced +1 and −1 reads. Native results use ordinary attention. The last three columns score the intact recipient with its own weights and writes. At 1,536 the 6302 arms solved 0–6 groups natively, compared with 37–56 corrected.

- **Timing depends on order.** The reorder comparison holds every example fixed. Reordering 6302's batches lowered the first-layer response at 1,440 from 1.047 to 0.656. Replacing those batches with 6301's or the common new stream lowered it further. These are effects of the tested sequences. A single permutation cannot identify a generally optimal order.
- **Identical inputs produce different learning.** At 1,440 the three direct comparisons match both recipients on the exact same ordered window. The difference in first-layer D between recipients was 1.053 on the 6302 window, 0.471 on the 6301 window and 0.278 on the new window, always favoring 6302. Their pre-window values were 0.162 and 0.009. Even 6301's exchanged arm ordered 100% of opposite writes correctly at the switch, while agreement reached only 50.7%.
- **The initial gap narrows within 6302.** The exchanged run went from zero corrected groups at 1,440 to 50 at 1,536 after 96 common follow-up batches. All four 6302 runs developed a large first-layer response. Their endpoint totals still ranged from 9 to 18 corrected groups. Corrected performance and native retrieval remain separate limitations.

## Why this points to a difference in interpretation

The v6.8A first layer takes the hidden state, local features and features multiplied by the scalar. We compared changes to the last of these weight blocks from 1,344 to 1,440 in the common initialization coordinates. Across different histories receiving exactly the same batches, cosines were 0.039, 0.061 and 0.070. Within the same history, changing the batches or their order gave cosines of 0.422–0.732 against its original change. This descriptive comparison includes inherited optimizer momentum and any basis drift.

**Identical read magnitudes.** In an [exploratory control](../reports/bi_liquid_v68b_unit.json), each prompt received +1 and −1 regardless of its actual writes. We oriented the difference after inference according to the previously observed negative-forward convention. With only the first layer changed at 1,440, this signed response was +0.600 to +1.763 for 6302 and −0.117 to −0.085 for 6301. By 1,536 all four 6302 values were at least +2.476. Differences in write magnitude alone cannot explain this separation. A negative score can indicate another convention.

**An exception worth keeping.** 6301's reordered arm reached 61.5% agreement and four corrected groups at rehearsal end. Its full-model D was +0.895, while its first-layer D was −0.051. Under forced reads the complete model favored the original negative-forward convention on only 34.2% of questions. This is compatible with partial co-adaptation elsewhere. The isolated first layer does not explain all improvements in agreement.

**Reassigned panel.** The [second evaluation](../reports/bi_liquid_v68b_repeat.json) used v6.8A's reordered, reassigned 100-word panel. At 1,440, 6302's first-layer D was 1.146 original, 0.782 reordered, 0.481 exchanged and 0.322 independent. At rehearsal end the range was 1.706–1.910, with 4–17 corrected groups. 6301 ended between −0.065 and +0.018 with 0–6 corrected groups. Both seeds had zero native groups on this panel at the end. These development panels share grammar, targets and underlying questions.

## What remains unresolved

At 1,440, recipients differ in learned weights, optimizer moments and prior training history. The experiment does not separate these factors. After 1,440 the seed-specific suffix can also contribute. Four continuations from each of two starts on one frozen reader do not constitute eight independent replications. The original window was selected retrospectively. Neither the exact triggering examples nor a reliable method for creating the 6302 state in another lineage has been identified.

The next test should hold the same post-fork stream across recipients and distinguish the role of accumulated optimizer state from model weights. A paired comparison with intact versus cleared moments at a fixed step could test whether the 6302 advantage survives removal of inherited momentum. Preserve the absolute schedule, training budget and original controls. An earlier fork would help date the sensitivity.

## Reproduction

Use a new output directory, the archived rehearsal snapshots, the pinned wheel directory, v4.9 readers, v6.3 rescue controls, tokenizer and filtered story cache. The first command after setting the variables trains all eight continuations. The others use frozen evaluation at four passes and 0.625 input gain.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v68b-repeat'
python -u -m dev_slm_liquid.v68b_train $tokenizer $root $wheels $rescue $replay $out
$common = @($tokenizer, $root, $rescue, $replay, $cache, $out)
python -u -m dev_slm_liquid.v68b_eval @common "$out/main.json"
python -u -m dev_slm_liquid.v68b_repeat @common "$out/repeat.json"
python -u -m dev_slm_liquid.v68b_unit @common "$out/unit.json"
python -m pytest -q tests/test_liquid_v68b.py
```

In the main scorecard, `first` and `recurrence` exchange the first linear layer and full update respectively. `D` uses current evidence and receiver. At 1,440, 1,536 and 2,304, `receiver` uses the current receiver with the original 1,344 evidence, `restore_first` also puts the 1,344 first layer back, and `fc` changes only the evidence-multiplied columns in the early receiver. Cosines use the change of the 6302 original window as reference. The repeat scorecard separately records paired weight cosines.
