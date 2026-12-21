# Bi-Liquid BACA v6.1 — 6M (Gated)

**Keep v6.0 — 6M (Balanced) as the default and v6.0 — 3M (Continued) as the reasoning reference.** No trained arm met all five goals. For a low-cost reasoning experiment, the best option remains halving the existing 6M input residual at inference. That change preserved all 14 original complete groups and added eight. Training the same gain from the start produced only 12 groups.

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Study protocol](BACA_V61_PROTOCOL.md) · [Machine-readable results](../reports/bi_liquid_v61.json) · [Original field guide](BI_LIQUID_V6_6M_FIELD_GUIDE.md)

## What to use

- **Ordinary continuation with the existing wheel requirement.** Keep A. B scored the most story hits and C the most exact two-token completions, but both gave up wheel pairs and conditional groups. The story gains were small on the reserved windows.
- **Conditional reasoning with the existing 6M weights.** Treat the half-strength inference setting as an experimental option. It scored 22/36 on the familiar panel and 156/288 on new orders. The continued 3M reached 21/36 and 168/288. Their ranking changed, and neither solved seed 1701.
- **Further gate research.** The Gated variant (arm E) uses a token-dependent output gate. It is the only trained gate to beat A on both conditional panels. It improved from 14 to 17 groups and from 117 to 127 reordered groups. The net loss of 14 wheel pairs came entirely from seed 1702. Investigate that tradeoff before combining it with other changes.

## Primary comparison

Each trained arm has three complete fits. A reproduced the published neural weight fingerprints of v6.0 — 6M (Balanced) for all three seeds. Separate replays of the published 3M and 6M bundles reproduced their story, conditional, wheel, phrase and supplied-evidence scores. The 6M row therefore serves as both the historical result and the retrained control. The inference-only row uses the published weights without another update.

Seed columns follow **1701 / 1702 / 1703** throughout. Story accuracy covers 49,152 next-token decisions. Loss is in nats per target, lower is better. The two-token measure requires an exact greedy continuation after a 32-token prefix. Wheel pairs require the right word and newline in both opposite worlds.

| Model | Story accuracy | Loss ↓ | Two tokens /768 | Groups by seed /12 | Groups /36 | Wheels /432 |
|---|---:|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 33.32% | 6.354 | 41 | 0 / 11 / 10 | 21 | 424 |
| A · v6.0 — 6M (Balanced) | 45.27% | 2.741 | 99 | 0 / 4 / 10 | 14 | 420 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 44.42% | 2.790 | 97 | 0 / 10 / 12 | 22 | 420 |
| B · fixed half | 45.59% | 2.737 | 99 | 0 / 5 / 7 | 12 | 393 |
| C · scalar input | 45.42% | 2.739 | 110 | 0 / 5 / 7 | 12 | 406 |
| D · token input | 45.24% | 2.749 | 105 | 0 / 7 / 4 | 11 | 411 |
| E · v6.1 — 6M (Gated) | 45.51% | 2.738 | 108 | 0 / 7 / 10 | 17 | 406 |
| F · both gates | 45.25% | 2.756 | 100 | 0 / 6 / 6 | 12 | 409 |
| G · Core skip | 45.39% | 2.740 | 105 | 0 / 3 / 8 | 11 | 409 |
| H · Core only | 38.36% | 5.975 | 42 | 0 / 11 / 10 | 21 | 418 |

The proposed thresholds were at least 44.5% story accuracy, at most 2.80 nats, at least 21 groups, at least 420 wheel pairs and intact protected memory. Every trained model preserved memory. A missed the group cutoff. B–G missed both the group and wheel cutoffs. H reached 21 groups but missed the language and wheel cutoffs. The inference-only intervention missed the story threshold by **41 correct tokens**. It needed 21,873 and produced 21,832.

### A fixed gain during training and the same gain at inference give different results

The operation is `x + g × (block(x) − x)`, with g = 0.5 on the added input block. Applying it to the already-trained A lost 421 story hits, two exact two-token continuations and zero net wheel pairs. It gained eight groups without losing any. Training B with this operation in place gained 154 story hits relative to A, lost 27 wheel pairs and exchanged eight previously solved groups for six new ones. This directly tests the distinction between a post-training intervention and learning with a constraint.

## Reserved evaluation

![Reserved story accuracy and complete groups across eight new demonstration orders](BI_LIQUID_V61_RESERVED.svg)

These tests were set aside after the exploratory sweep. The story panel adds 256 windows after the four earlier blocks. Each seed sees the same 16,384 targets. The new rule probes contain eight sets of reordered demonstrations, each with 12 groups and four wordings. The last two columns distinguish all first words correct from all words **and** newlines correct.

| Model | Story accuracy | Loss ↓ | Groups by seed /96 | Groups /288 | With newline /288 |
|---|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 30.65% | 6.533 | 0 / 88 / 80 | 168 | 168 |
| A · v6.0 — 6M (Balanced) | 42.32% | 2.907 | 0 / 33 / 84 | 117 | 117 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 41.43% | 2.959 | 0 / 62 / 94 | 156 | 156 |
| B · fixed half | 42.39% | 2.900 | 0 / 40 / 64 | 104 | 104 |
| C · scalar input | 42.41% | 2.899 | 0 / 32 / 56 | 88 | 88 |
| D · token input | 42.44% | 2.913 | 0 / 55 / 25 | 80 | 80 |
| E · v6.1 — 6M (Gated) | 42.38% | 2.901 | 0 / 56 / 71 | 127 | 127 |
| F · both gates | 42.36% | 2.914 | 0 / 52 / 48 | 100 | 100 |
| G · Core skip | 42.22% | 2.907 | 0 / 24 / 57 | 81 | 81 |
| H · Core only | 36.11% | 6.140 | 0 / 83 / 80 | 163 | 163 |

The reserve separates promising results from brittle ones. E gained 23 groups over A on seed 1702 but lost 13 on 1703. D gained 22 on 1702 and lost 59 on 1703. The inference-only change gained 29 and 10 respectively. H finished five groups behind 3M despite tying on the original panel.

The spread between the best and worst reserved story accuracy among A–G was just 107/49,152 decisions, about 0.22 percentage points. E beat A by 114 hits on the published fresh panel and 34 on the reserve. These are small observed differences. Repeated seeds and reordered versions of the same problems do not provide independent evidence about arbitrary text or new reasoning tasks.

## What happened inside the conditional score

A complete group requires 32 correct answers across four cue combinations, two opposite worlds and four wordings. One wrong word can remove a point. The table separates individual words and opposite pairs from group completion. The first two columns replay older presentation orders. Gains and losses compare **the same seed and group ID** on the v6 primary panel. Strict groups also require all 32 newlines.

| Model | Earlier /36 | #93 /36 | Words /1,152 | Pairs /576 | Strict /36 | Gained / lost vs 6M | Gained / lost vs 3M |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 21 | 21 | 949 | 378 | 21 | +9 / −2 | +0 / −0 |
| A · v6.0 — 6M (Balanced) | 15 | 15 | 869 | 344 | 14 | +0 / −0 | +2 / −9 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 21 | 20 | 940 | 380 | 22 | +8 / −0 | +3 / −2 |
| B · fixed half | 13 | 13 | 867 | 327 | 12 | +6 / −8 | +1 / −10 |
| C · scalar input | 12 | 11 | 874 | 336 | 12 | +4 / −6 | +2 / −11 |
| D · token input | 10 | 11 | 871 | 320 | 11 | +4 / −7 | +0 / −10 |
| E · v6.1 — 6M (Gated) | 17 | 16 | 872 | 349 | 17 | +4 / −1 | +3 / −7 |
| F · both gates | 12 | 13 | 881 | 350 | 12 | +4 / −6 | +2 / −11 |
| G · Core skip | 10 | 10 | 849 | 316 | 11 | +2 / −5 | +1 / −11 |
| H · Core only | 21 | 21 | 939 | 377 | 21 | +9 / −2 | +2 / −2 |

- **1701** completed zero groups in every configuration, including all eight reserved orders. Routing changes alone did not repair this starting checkpoint. The experiment does not identify when the failure first developed.
- **1702** solved groups 0, 2, 5 and 10 in A. E retained all four and gained 4, 6 and 8. D also reached seven, but lost 5 and added 1, 3, 9 and 11. In E the strict wheel losses split across clean moves (44 → 39), delays (44 → 42) and majority cases (44 → 37).
- **1703** retained ten groups in E by exchanging group 2 for 8. D fell from ten to four. Half strength at inference reached all twelve. Per-seed totals alone conceal these differences.

### Depth and transfer

For this table only, each wording counts separately, giving 144 possible groups at a given depth. The uniform control uses cumulative pooling. The suffix control sees just the last three question tokens. BXA and BAX are two unpracticed orders of the source symbol X and cues A and B. The third transfer test uses new cue words.

| Model | Wording groups at 1 / 2 / 4 / 8 passes | Uniform /144 | Suffix pairs /576 | Newlines /1,152 at 4 | BXA / BAX / new words, each /36 |
|---|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 12 / 52 / 90 / 88 | 0 | 0 | 1152 | 0 / 0 / 0 |
| A · v6.0 — 6M (Balanced) | 9 / 37 / 70 / 78 | 0 | 0 | 1147 | 0 / 0 / 0 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 17 / 58 / 92 / 90 | 0 | 0 | 1151 | 0 / 0 / 0 |
| B · fixed half | 19 / 42 / 60 / 54 | 0 | 0 | 1150 | 0 / 0 / 0 |
| C · scalar input | 13 / 50 / 62 / 59 | 0 | 0 | 1152 | 0 / 0 / 0 |
| D · token input | 13 / 32 / 59 / 55 | 0 | 0 | 1147 | 0 / 0 / 0 |
| E · v6.1 — 6M (Gated) | 19 / 59 / 77 / 68 | 0 | 0 | 1144 | 0 / 0 / 0 |
| F · both gates | 39 / 46 / 63 / 58 | 0 | 0 | 1152 | 0 / 0 / 0 |
| G · Core skip | 17 / 44 / 59 / 60 | 0 | 0 | 1151 | 0 / 0 / 0 |
| H · Core only | 11 / 44 / 90 / 86 | 0 | 0 | 1152 | 0 / 0 / 0 |

E rose to 77 wording groups at four passes and fell to 68 at eight. A improved at eight. A global depth increase would have different consequences in these two models. All configurations failed to complete any groups on the unpracticed orders or new cue words.

Ordinary generation also scored **0/288 exact two-word phrases, 0/432 supported answers and 0/576 required abstentions** per configuration across the three seeds. The prompts serialize the records as text. This path does not call the protected reader, copy pointer or live bank. No external entailment benchmark was run.

## What the gates learned

The learned gates use only a scalar parameter or a linear projection of the token's local block input, followed by a sigmoid. Each starts at 0.5. F learns independent input and output projections. G adds a scalar multiple of the Core input to its output and starts that coefficient at zero. No route receives the example type.

The means below compare the final position of 256 reserved story prefixes and 384 conditional prompts per seed. Both lengths are 63 tokens. Each cell gives **story / question**. The scorecard also contains the standard deviations.

| Arm | Gate | 1701 | 1702 | 1703 |
|---|---|---:|---:|---:|
| D · token input | Input | 0.042 / 0.059 | 0.030 / 0.042 | 0.069 / 0.091 |
| E · v6.1 — 6M (Gated) | Output | 0.613 / 0.075 | 0.642 / 0.321 | 0.726 / 0.263 |
| F · both gates | Input | 0.042 / 0.067 | 0.026 / 0.029 | 0.068 / 0.066 |
| F · both gates | Output | 0.641 / 0.069 | 0.640 / 0.305 | 0.759 / 0.250 |

C's scalar gains finished at 0.313 / 0.321 / 0.327. G's bypass coefficients finished at 0.00288 / 0.02376 / 0.00270. E and F consistently used smaller output gains on questions than stories. The strongest separation in E was on 1701, which solved no groups. A difference in gain is insufficient evidence of successful reasoning.

### How large were the updates?

This additional diagnostic was designed after seeing the small gate values. It changes no predictions. At each block we measured the RMS of the ungated residual divided by the RMS of the block input, then repeated the ratio for the applied residual. Each cell shows **raw → applied**, averaged over the three per-seed ratios. The measurement pools all last-position coordinates and examples within a seed. It does not estimate causal contribution to accuracy.

| Arm | Input, story | Input, question | Output, story | Output, question |
|---|---:|---:|---:|---:|
| A · v6.0 — 6M (Balanced) | 0.797 → 0.797 | 0.387 → 0.387 | 1.139 → 1.139 | 0.464 → 0.464 |
| B · fixed half | 1.035 → 0.518 | 0.482 → 0.241 | 1.147 → 1.147 | 0.450 → 0.450 |
| C · scalar input | 1.239 → 0.398 | 0.500 → 0.160 | 1.131 → 1.131 | 0.442 → 0.442 |
| D · token input | 2.628 → 0.235 | 1.018 → 0.082 | 1.178 → 1.178 | 0.463 → 0.463 |
| E · v6.1 — 6M (Gated) | 0.796 → 0.796 | 0.418 → 0.418 | 1.551 → 1.006 | 0.859 → 0.214 |
| F · both gates | 2.560 → 0.205 | 1.054 → 0.065 | 1.586 → 1.057 | 0.899 → 0.209 |
| G · Core skip | 0.818 → 0.818 | 0.419 → 0.419 | 1.124 → 1.124 | 0.473 → 0.473 |

B learned a larger raw input update than A. At inference, halving A directly gives a story ratio of about 0.399. In B, the applied ratio was 0.518. D learned an even larger raw input update while passing through less of it. E reduced the output update on questions from 0.464 to 0.214 while retaining a story update of 1.006. This supports measuring the actual residual alongside its gate. It does not prove that a particular RMS level causes the score change.

## Per-seed detail

| Model | Story accuracy | Both tokens /256 | Wheels /144 | Story loss ↓ |
|---|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 34.66% / 33.13% / 32.17% | 17 / 11 / 13 | 140 / 141 / 143 | 6.282 / 6.284 / 6.496 |
| A · v6.0 — 6M (Balanced) | 45.60% / 45.08% / 45.14% | 35 / 28 / 36 | 144 / 132 / 144 | 2.724 / 2.746 / 2.753 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 44.79% / 44.43% / 44.04% | 35 / 27 / 35 | 144 / 132 / 144 | 2.764 / 2.791 / 2.815 |
| B · fixed half | 46.07% / 45.44% / 45.25% | 36 / 31 / 32 | 134 / 118 / 141 | 2.715 / 2.737 / 2.759 |
| C · scalar input | 45.80% / 45.26% / 45.20% | 39 / 36 / 35 | 136 / 131 / 139 | 2.721 / 2.740 / 2.756 |
| D · token input | 45.42% / 45.23% / 45.07% | 32 / 36 / 37 | 140 / 128 / 143 | 2.734 / 2.755 / 2.758 |
| E · v6.1 — 6M (Gated) | 45.83% / 45.37% / 45.32% | 36 / 38 / 34 | 144 / 118 / 144 | 2.722 / 2.739 / 2.754 |
| F · both gates | 45.61% / 44.94% / 45.20% | 35 / 33 / 32 | 144 / 121 / 144 | 2.733 / 2.777 / 2.758 |
| G · Core skip | 45.76% / 45.11% / 45.29% | 39 / 33 / 33 | 142 / 123 / 144 | 2.717 / 2.750 / 2.754 |
| H · Core only | 39.57% / 38.27% / 37.25% | 16 / 14 / 12 | 144 / 133 / 141 | 5.903 / 5.901 / 6.123 |

## Budget and reproducibility

The 24 fits used **69,599,232 next-token targets** in total. Each received 1,536 updates with 16 forward game and 16 filtered story windows of 59 targets each. That is 1,449,984 targets from each source per fit. Each seed's training stream digest and starting 3M fingerprint matched the corresponding v6 run. All arms began at the common #93 checkpoint, before the previously reported v6 continuations.

The runs kept four Core passes, fused AdamW with peak learning rate 0.001, weight decay 0.01, gradient clipping at 1.0, 24 warmup updates and 96 cooldown updates. No auxiliary losses, pretrained external weights or entailment labels were added. All fits checked starting logits and the first two greedy tokens, saved separate endpoints and verified standalone reloads.

The protected reader and shared weights stayed frozen. Each live session test scored 24/24 stable and 24/24 changing pairs before and after the continuation, with 0/24 on each blank condition. At step 768 the same live banks received replacement evidence. These probes demonstrate preservation under explicit dispatch. They do not establish free-text memory use.

| Arm | Counted entries | Trained parameters | Median fit s | Peak MiB | Last 64 steps, mixed loss by seed |
|---|---:|---:|---:|---:|---:|
| A · v6.0 — 6M (Balanced) | 5,994,235 | 3,537,952 | 68.9 | 411.2 | 1.866 / 1.838 / 1.853 |
| B · fixed half | 5,994,235 | 3,537,952 | 67.8 | 411.2 | 1.864 / 1.833 / 1.853 |
| C · scalar input | 5,994,236 | 3,537,953 | 68.1 | 412.1 | 1.862 / 1.836 / 1.850 |
| D · token input | 5,994,492 | 3,538,209 | 69.2 | 412.2 | 1.869 / 1.840 / 1.854 |
| E · v6.1 — 6M (Gated) | 5,994,492 | 3,538,209 | 69.4 | 415.1 | 1.861 / 1.836 / 1.853 |
| F · both gates | 5,994,749 | 3,538,466 | 70.9 | 416.1 | 1.866 / 1.848 / 1.852 |
| G · Core skip | 5,994,236 | 3,537,953 | 68.4 | 412.1 | 1.866 / 1.840 / 1.857 |
| H · Core only | 5,994,441 | 3,538,158 | 36.6 | 440.0 | 4.402 / 4.514 / 4.721 |

The count includes 446,618 frozen lexical entries once. H allocates the expansion to a 4,302-wide Core, placing it 206 entries above A. It traded about 6.91 percentage points of fresh accuracy for seven conditional groups relative to A. Comparing H with A changes both parameter placement and which layers train. The result is specific to these continuations.

Local hardware was an RTX 3080 with PyTorch 2.9.1+cu130. Total measured fit time was about 26 minutes. Some scoring and tests overlapped fits. Peak memory is the maximum PyTorch allocation reported by a fit. These measurements are descriptive, with equal tokens and unequal computation.

## Next experiment

Keep the inference-only result as a reference, freeze the architecture and first compare cue-matching behavior in the 1701 and 1702 checkpoints **before** the 6M expansion. Trace which demonstrated outcomes receive attention and which vocabulary competitors beat the correct token. If testing the output gate again, require preserved strict wheel behavior and report per-seed gains and losses on a new panel. Use additional independent training seeds before claiming a reliable improvement.

## How to reproduce the study

The [protocol](BACA_V61_PROTOCOL.md) describes the eight arms, the thresholds and the split choices. The [v6 field guide](BI_LIQUID_V6_6M_FIELD_GUIDE.md) describes the original weights, the two readers, and the tokenizer. The [3M scorecard](../reports/bi_liquid_v6.json) and [6M scorecard](../reports/bi_liquid_v6_balanced.json) pin the references.

Use the project Python environment with CUDA and the verified local assets. Set `$tok` to the tokenizer JSON, `$root` to the directory of per-seed v4.9 exports, `$balanced` to the #93 Core snapshots and `$cache` to the filtered NPZ. Set `$three` and `$six` to the directories containing the published `*.3M.mixed.pt` and `*.6M.mixed.pt` bundles, respectively. Choose an unused output directory. Run from the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/v61-repeat'
$inputs = @($tok, $root, $balanced, $cache, $out)
python -u -m dev_slm_liquid.v61_train @inputs --seeds 1701 1702 1703 --arms balanced
python -u -m dev_slm_liquid.v61_train @inputs --seeds 1701 1702 1703 --arms half scalar input output both skip wide
python -u -m dev_slm_liquid.v61_eval @inputs --three $three --six $six --scores "$out/scores"
python -u -m dev_slm_liquid.v61_residuals @inputs --scores "$out/scores"
python -m dev_slm_liquid.v61_report "$out/scores" "$out/report.json"
```

The original control uses the existing balanced training routine. We scored the references and A together, then B–H by seed as fits finished. Only the final checkpoint of each scheduled fit entered the comparison. Replays check the initial weights, stream, token budget, reader identity and exported model. The before/after memory results are recorded during training, while text scores are recomputed from exported weights. The report builder verifies that the evaluations used the same reserved inputs.

For a local neural continuation, load arms B–H with `Gated6.load`. The original control uses `Balanced6.load`. The example shows the two-gate arm for one seed. It does not select or promote a default checkpoint.

```python
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v61 import Gated6

tok = load(Path("shards/dev500m_v3_v8k/tokenizer.json"))
model = Gated6.load(Path("checkpoints/v61/1702.v61.both.pt"))
prefix = torch.tensor([tok.encode("The little boy")])
print(tok.decode(model.generate(prefix, steps=4)[0].tolist()))
```

To reproduce the inference-only setting in memory, use a fresh copy of the v6.0 — 6M (Balanced) weights. In this example `six` points to the directory containing the published bundles.

```python
from dev_slm_liquid.v6_balanced import Balanced6

original = Balanced6.load(Path(six) / "1702.6M.mixed.pt")
half = Gated6.build(original.memory, "half")
half.neural.load_state_dict(original.neural.state_dict(), strict=True)
print(tok.decode(half.generate(prefix, steps=4)[0].tolist()))
```

The [model](../dev_slm_liquid/v61.py), [training entry point](../dev_slm_liquid/v61_train.py), [evaluation](../dev_slm_liquid/v61_eval.py), [residual measurement](../dev_slm_liquid/v61_residuals.py) and [aggregation](../dev_slm_liquid/v61_report.py) are opt-in. No existing model default changed.
