# Bi-Liquid BACA v6.7 — 6M phased remapping

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Short remapping](BI_LIQUID_V66.md) · [Training](../dev_slm_liquid/v67_train.py) · [Evaluation](../dev_slm_liquid/v67_eval.py) · [Scorecard](../reports/bi_liquid_v67.json)

**Stopping remapping after 192 updates gave the strongest familiar reasoning results. Reducing remapping to 25% gave the most complete groups on reserved cues, with 52 of 54 coming from one seed.** Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as the default. None of the four schedules cleared all five [development thresholds](BI_LIQUID_V64.md).

![Reserved groups solved by seed 6302 and the other five seeds alongside story accuracy](BI_LIQUID_V67.svg)

## Did early transfer survive?

At update 192 the six seeds solved 53 reserved groups with fixed gated retrieval. After another 1,344 updates, continuous remapping retained seven of those exact groups. Stopping remapping retained **zero**, halving the remapping rate retained seven and freezing the Core while stopping retained five. All retained groups came from 6302. The best final count of 54 includes 47 groups the shared start missed.

| Schedule | Gated reserved | Other five | Native reserved | Corrected reserved | Gated disjoint | Gated fresh | Gated familiar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous | 26 | 1 | 1 | 143 | 32 | 32 | 1475 |
| Early | 15 | 12 | 10 | 54 | 8 | 16 | 1664 |
| Reduced | 54 | 2 | 0 | 182 | 64 | 60 | 1448 |
| Protected | 28 | 11 | 15 | 118 | 34 | 33 | 1566 |

Each group needs eight correct answers. All columns are out of 1,800 except **Other five**, which counts gated reserved groups excluding 6302 out of 1,500. Corrected retrieval supplies matching evidence locations during evaluation. It is a separate diagnostic.

### Reserved groups by seed under gated retrieval

| Seed | At 192 | Continuous | Early | Reduced | Protected |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6301 | 0 | 0 | 0 | 0 | 0 |
| 6302 | 48 | 25 | 3 | 52 | 17 |
| 6303 | 3 | 1 | 1 | 1 | 3 |
| 6304 | 1 | 0 | 3 | 0 | 1 |
| 6305 | 1 | 0 | 6 | 0 | 2 |
| 6306 | 0 | 0 | 2 | 1 | 5 |

Outside 6302, stopping remapping gave the highest complete group count on reserved cues (12/1,500) and on the fresh panel (14/1,500). Six of the 12 reserved groups came from 6305. It solved the same number with native retrieval. The small counts and repeated panels limit what we can infer about transfer.

Freezing the Core gave the other five seeds the strongest individual answers (6,315/12,000) and opposite pairs (1,488/6,000). That translated to 11 complete groups with the gate and 15 without it. Reduced remapping produced zero native groups across all six.

## Story and familiar reasoning

| Schedule | Story hits / 98,304 | Story accuracy | Wheels / 864 | Historical reorders / 576 | Original groups / 72 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous | 43,664 | 44.42% | 803 | 404 | 51 |
| Early | 43,895 | 44.65% | 834 | 500 | 62 |
| Reduced | 43,765 | 44.52% | 790 | 420 | 51 |
| Protected | 40,233 | 40.93% | 845 | 452 | 54 |

These scores use gated retrieval. Early improved historical reorders on all six seeds over continuous training. Its story loss of 2.785 nats passed the 2.80 threshold, but 834 wheel pairs fell six short of the 840 threshold. Protected cleared wheels at the cost of story accuracy and loss (3.030 nats). Reduced missed both wheels and loss (2.803). Continuous missed wheels, story hits and loss (2.807).

For a comparison with **no remapping**, use native retrieval on both sides. At four passes and the same input gain, the [archived variable-depth control](BI_LIQUID_V63_EXPANSION.md) solved 58 original groups, 466 reorders and 847 wheels at 44.81% story accuracy. Early solved 63 original groups, 500 reorders and 834 wheels at 44.67%. Reorders rose on four seeds, tied on one and fell on one. The [v6.4 control](BI_LIQUID_V64.md) solved six reserved groups on the identical prompts and targets, compared with ten for Early. This small change warrants replication.

## What happened to 6302?

Reducing the remapping rate gave 6302 its strongest final result on all three unfamiliar cue panels. Story accuracy was within four correct predictions of continuous training on 16,384 targets, and all 144 wheel pairs remained correct. The retrieval intervention still mattered. With native retrieval, 6302 solved zero complete reserved groups under every schedule.

| 6302 schedule | Gated reserved | Gated disjoint | Gated fresh | Reserved retained from 192 | Corrected reserved | Historical reorders / 96 |
|---|---:|---:|---:|---:|---:|---:|
| Continuous | 25 | 31 | 32 | 7 | 142 | 67 |
| Early | 3 | 1 | 2 | 0 | 30 | 89 |
| Reduced | **52** | **64** | **59** | 7 | **170** | 82 |
| Protected | 17 | 25 | 20 | 5 | 103 | 82 |

The shared checkpoint had solved 48 reserved groups. Reduced remapping kept seven of those and solved 45 different groups. Compared with continuous training at the same budget, it gained 44 and lost 17. So the improvement in total groups hides substantial turnover. Even supplying the correct evidence positions left the reduced endpoint below the shared start (170 vs 210). Stopping remapping while freezing the Core preserved more of 6302's evidence use than stopping with the Core trainable, but still trailed continuous training.

## Decision

Carry Early forward as the candidate for familiar reasoning. Keep Reduced as a diagnostic for 6302. A useful next comparison would hold the early window fixed and test a smaller amount of later remapping against Early and the original no-remapping control. Use new cue panels, report the five peers separately, and require recovery of the wheel threshold before considering a default change.

## Matched design

Every seed starts from its own balanced 3M parent. We expand to the same 5,992,697-parameter Bi-Liquid BACA model, use the original shuffled 2/4/6-pass depth schedule and preserve the original story examples, order and 50% batch share. AdamW runs continuously with a 24-update warm-up and a 96-update decay at the end. The 192-update switch changes the game curriculum and, in one arm, the set of trainable parameters. There is no optimizer reset.

Each conditional game batch contains eight pairs of opposite plays. The first 192 updates remap four pairs in every such batch. Rehearsal batches stay unchanged. We verify the complete model fingerprint at update 192 against [v6.6](BI_LIQUID_V66.md) for every new run.

| Arm | Conditional pairs remapped after 192 | Core after 192 | Total remapped pairs |
|---|---:|---|---:|
| Continuous | 4 of 8 | Trainable | 4,096 |
| Early | 0 of 8 | Trainable | 512 |
| Reduced | 2 of 8 | Trainable | 2,304 |
| Protected | 0 of 8 | Frozen | 512 |

Early returns to the original mixed game and story stream. Reduced uses a seeded subset of the same remapped pairs and preserves both members of each pair. Protected sees exactly the early stream. Its vocabulary extension, input block and output block remain trainable. We check that its entire Core, including the matcher and write projection, remains unchanged after the switch. Freezing parameters cannot guarantee unchanged behavior when the surrounding blocks still learn.

The continuous controls are the six existing 1,536-update checkpoints with matching parent, data and depth schedule. The study trained 18 new full continuations on the RTX 3080. Each arm sees 2,899,968 next-token targets per seed. The new runs total 52,199,424 targets. There are six seeds but only three frozen readers. In particular, 6301 and 6302 share reader 1701.

## Measurement

Each model runs four passes at 0.625 input gain. **Native** inference uses its learned attention. **Gated** inference uses the same +0.25 two-token correction as v6.6, with no new fitted retrieval weights. **Corrected** scores supply the three matching evidence locations at the final question. They measure evidence use under a diagnostic intervention and are excluded from the gated and native counts.

The four cue panels are identical to v6.6. Each has 2,400 questions per seed, organized as 300 groups of eight. A group requires all eight greedy full-vocabulary answers to be correct. Familiar cues were practiced. Reserved, disjoint and fresh use three separate sets of 100 story words excluded from game cue training. Fresh also shuffles demonstration order. All reuse the same underlying questions and two-cue grammar. None is a new blind benchmark for v6.7.

We replay the full continuous control and step-192 scores before comparing each seed. In the scorecard, `lost` and `gained` compare exact groups with the continuous endpoint. `retained` counts the same groups solved at step 192 and at the endpoint, with the same inference method. A seed can gain new groups while losing earlier successes. The scorecard keys `held`, `new` and `fresh` correspond to reserved, disjoint and fresh.

## Reproduction

Use the original tokenizer, filtered story cache, v4.9 reader root, v6.3 rescue directory, v6.4 trials and v6.6 short checkpoints. Choose a fresh output folder. Only the training command updates weights. The second evaluation command combines the six verified evaluations. The tests check the archived scorecard.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/v67-repeat'
$common = @($tokenizer, $cache, $root, $rescue, $v64, $out)
python -u -m dev_slm_liquid.v67_train @common
python -u -m dev_slm_liquid.v67_eval @common $v66
python -u -m dev_slm_liquid.v67_eval @common $v66 --report "$out/results.json"
python -m pytest -q tests/test_liquid_v67.py tests/test_liquid_v66.py
```
