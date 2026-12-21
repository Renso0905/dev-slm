# Bi-Liquid BACA v6.2 — 6M (Variable Depth)

**Keep v6.0 — 6M (Balanced) as the default.** Variable Depth led the eight arms in this study of context reads and training schedules. It recovered three complete groups relative to the v6.0 default and solved 17 more groups on new demonstration orders. It also lost seven wheel pairs. The continued 3M still solved four more complete groups than Variable Depth and 32 more on new orders. None of the eight v6.2 arms met all five targets.

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Study design](BACA_V62_PROTOCOL.md) · [Scorecard with individual seeds](../reports/bi_liquid_v62.json) · [v6.1 gating results](BI_LIQUID_V61.md) · [Original model](BI_LIQUID_V6_6M_FIELD_GUIDE.md)

For the later two-pass evaluation with 0.625 input gain, see the [v6.3 preflight](BI_LIQUID_V63_PREFLIGHT.md). It uses the same v6.2 Variable Depth weights.

## What changed the decision

- **If conditional answers matter most**, halving the added input residual on the existing 6M at inference remains the strongest 6M option tested. It reached 22/36 groups and 162/288 on new orders. It fell 41 story hits short of the language threshold. Keep this setting experimental.
- **If training another model**, follow up on Variable Depth alone. The token-dependent output gate raised exact two-token completions from 98 to 115, the best in this comparison. It also lost two complete groups, 12 reordered groups and 18 wheel pairs. The gate helped one seed while hurting another.
- **Investigate seed 1701 earlier in training.** Every continuation scored zero complete groups for this seed. The starting checkpoint already put only 6.8% of final-query attention on the relevant demonstrated outcomes, compared with more than 53% on both other seeds. This is the strongest lead for the next study.

## Main comparison at four passes

The first four rows are replayed references. The remaining rows cover 24 new fits. Seed columns read **1701 / 1702 / 1703**. Each story panel contains 256 windows × 64 targets per seed, or 49,152 predictions across seeds. Loss is mean negative log likelihood in nats per target. Two-token accuracy requires both greedy tokens after a 32-token prefix. Strict wheel pairs require the correct word and newline in both opposite worlds.

| Model | Fresh accuracy | Loss ↓ | Two tokens /768 | Complete groups by seed /12 | Groups /36 | Strict wheels /432 |
|---|---:|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 33.32% | 6.354 | 41 | 0 / 11 / 10 | 21 | 424 |
| v6.0 — 6M (Balanced) | 45.27% | 2.741 | 99 | 0 / 4 / 10 | 14 | 420 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 44.42% | 2.790 | 97 | 0 / 10 / 12 | 22 | 420 |
| v6.1 — 6M (Gated) | 45.51% | 2.738 | 108 | 0 / 7 / 10 | 17 | 406 |
| v6.2 — 6M (Control) | 45.35% | 2.740 | 94 | 0 / 5 / 9 | 14 | 391 |
| Independent keys | 45.16% | 2.744 | 107 | 0 / 6 / 6 | 12 | 410 |
| Four channels | 45.35% | 2.741 | 106 | 0 / 7 / 8 | 15 | 397 |
| Eight channels | 45.30% | 2.744 | 105 | 0 / 5 / 6 | 11 | 397 |
| Repeated queries | 45.33% | 2.741 | 103 | 0 / 6 / 6 | 12 | 408 |
| v6.2 — 6M (Variable Depth) | 45.17% | 2.755 | 98 | 0 / 7 / 10 | 17 | 413 |
| Gated delta | 45.09% | 2.747 | 105 | 0 / 6 / 2 | 8 | 393 |
| v6.2 — 6M (Variable Depth + Output Gate) | 45.12% | 2.750 | 115 | 0 / 8 / 7 | 15 | 395 |

The [fixed targets](BACA_V62_PROTOCOL.md) were ≥44.5% fresh story accuracy, ≤2.80 nats, ≥21 groups, ≥420 wheel pairs and intact protected memory. All eight v6.2 arms passed both language thresholds and the memory checks. All eight missed both reasoning thresholds. Variable Depth was closest on both, four groups and seven pairs short.

**Why the extra control matters.** We reduced the hidden width of the Core step MLP from 1,280 to 1,278 in every new arm. This freed 1,538 entries to fit an independent key projection and a possible output gate under 6M. The new control matched the old 14 groups but traded six old successes for six new ones. It lost 29 wheel pairs. Against this matched control, Variable Depth gained three groups and **22** wheel pairs while giving up 91 story hits. Against the original deployment candidate it gained three groups and **lost seven** wheel pairs while giving up 52 story hits. Only the first comparison isolates the training schedule in this implementation.

## Confirmation after selecting the Core

We selected Variable Depth on the historical panel before scoring these examples. The story test uses the sixth block of 256 windows in the filtered cache. We checked for duplicate 60-token prefixes across the assembled training and held-out windows. The rule test uses eight new demonstration permutations (621000–621007), cycling twice through four known splits. Prompts were checked against earlier panels and exploratory permutations. All rows use the same windows and questions. The last column breaks down the original wheel test by seed.

![Complete groups for each seed on eight new demonstration orders](BI_LIQUID_V62_SEEDS.svg)

| Model | Reserve accuracy | Loss ↓ | Reordered by seed /96 | Total /288 | With newline /288 | Original wheels by seed /144 |
|---|---:|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 25.93% | 6.906 | 0 / 87 / 79 | 166 | 166 | 140 / 141 / 143 |
| v6.0 — 6M (Balanced) | 37.61% | 3.225 | 0 / 32 / 85 | 117 | 117 | 144 / 132 / 144 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 36.80% | 3.279 | 0 / 68 / 94 | 162 | 162 | 144 / 132 / 144 |
| v6.1 — 6M (Gated) | 37.64% | 3.220 | 0 / 56 / 67 | 123 | 123 | 144 / 118 / 144 |
| v6.2 — 6M (Control) | 37.45% | 3.229 | 0 / 39 / 71 | 110 | 110 | 127 / 120 / 144 |
| Independent keys | 37.62% | 3.221 | 0 / 48 / 42 | 90 | 90 | 140 / 126 / 144 |
| Four channels | 37.44% | 3.231 | 0 / 53 / 72 | 125 | 125 | 142 / 111 / 144 |
| Eight channels | 37.58% | 3.227 | 0 / 42 / 48 | 90 | 90 | 144 / 109 / 144 |
| Repeated queries | 37.50% | 3.227 | 0 / 48 / 55 | 103 | 103 | 132 / 132 / 144 |
| v6.2 — 6M (Variable Depth) | 37.26% | 3.240 | 0 / 55 / 79 | 134 | 134 | 142 / 127 / 144 |
| Gated delta | 37.54% | 3.230 | 0 / 32 / 28 | 60 | 60 | 128 / 128 / 137 |
| v6.2 — 6M (Variable Depth + Output Gate) | 37.43% | 3.228 | 0 / 64 / 58 | 122 | 122 | 128 / 123 / 144 |

Variable Depth improved on the matched control in both working seeds (+16 and +8). Against v6.0 — 6M (Balanced) it gained 23 on 1702 and lost six on 1703. Adding the output gate gained nine on 1702 and lost 21 on 1703 relative to Variable Depth alone. Against v6.1's output gate, Variable Depth tied on the original groups, improved by 11 on reorders and retained seven more wheel pairs, at a cost of 0.38 percentage points of reserve story accuracy.

The reserve story block was harder for every model. Compare models within each block. Reordered trials reuse rule families, and all three models of a given arm see the same evaluation inputs. The 288 groups are correlated observations from three training seeds. These differences are descriptive, with considerable uncertainty about a new seed.

## What the models got right

A complete group requires all 32 answers across four cue cases, two opposite worlds and four wordings. Strict scoring additionally requires every terminating newline. The gains and losses below compare the same seed and group ID on the main panel. The earlier orders and #93 orders are historical checks, each out of 36.

| Model | Words /1,152 | Opposite pairs /576 | Strict groups /36 | Earlier orders | #93 orders | Gained / lost vs control | vs 6M | vs 3M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 949 | 378 | 21 | 21 | 21 | +10 / −3 | +9 / −2 | +0 / −0 |
| v6.0 — 6M (Balanced) | 869 | 344 | 14 | 15 | 15 | +6 / −6 | +0 / −0 | +2 / −9 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 940 | 380 | 22 | 21 | 20 | +8 / −0 | +8 / −0 | +3 / −2 |
| v6.1 — 6M (Gated) | 872 | 349 | 17 | 17 | 16 | +6 / −3 | +4 / −1 | +3 / −7 |
| v6.2 — 6M (Control) | 856 | 335 | 14 | 14 | 14 | +0 / −0 | +6 / −6 | +3 / −10 |
| Independent keys | 910 | 348 | 12 | 11 | 10 | +3 / −5 | +4 / −6 | +2 / −11 |
| Four channels | 887 | 350 | 15 | 14 | 15 | +6 / −5 | +5 / −4 | +1 / −7 |
| Eight channels | 893 | 338 | 11 | 11 | 11 | +4 / −7 | +4 / −7 | +1 / −11 |
| Repeated queries | 881 | 338 | 12 | 14 | 13 | +4 / −6 | +3 / −5 | +2 / −11 |
| v6.2 — 6M (Variable Depth) | 905 | 352 | 17 | 17 | 16 | +5 / −2 | +6 / −3 | +3 / −7 |
| Gated delta | 833 | 313 | 8 | 8 | 7 | +5 / −11 | +3 / −9 | +0 / −13 |
| v6.2 — 6M (Variable Depth + Output Gate) | 902 | 356 | 15 | 15 | 16 | +7 / −6 | +5 / −4 | +2 / −8 |

Independent keys scored the most individual words among v6.2 arms but completed only 12 groups. The half-strength inference intervention retained every original 6M group and added eight. Variable Depth retained 11 of the 14, adding six. Completing all cases reveals changes hidden by word accuracy alone.

## Why seed 1701 is different

For 384 prompts per seed, we traced the final query's softmax mass on the three demonstrated outcome tokens whose two cues match the question. Uniform mass on these positions would be 3/63, or 4.76%. Repeated queries show pass one → pass four. The delta state has no directly comparable normalized weights. We also classified each full-vocabulary error as predicting the opposite world's answer or another token. The evaluator computes these labels after decoding.

| Model | 1701 | 1702 | 1703 | Opposite errors by seed | Other errors by seed |
|---|---:|---:|---:|---:|---:|
| v5.9 — 3M (Balanced) · #93 | 6.8% | 53.6% | 53.4% | 181 / 0 / 1 | 13 / 3 / 10 |
| v6.0 — 3M (Continued) | 8.2% | 54.3% | 56.2% | 195 / 0 / 0 | 2 / 1 / 5 |
| v6.0 — 6M (Balanced) | 6.3% | 53.2% | 52.9% | 145 / 0 / 0 | 90 / 44 / 4 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 5.9% | 52.6% | 52.5% | 179 / 0 / 0 | 29 / 4 / 0 |
| v6.1 — 6M (Gated) | 7.8% | 55.2% | 53.4% | 147 / 0 / 0 | 84 / 45 / 4 |
| v6.2 — 6M (Control) | 6.3% | 51.9% | 54.1% | 146 / 0 / 0 | 94 / 45 / 11 |
| Independent keys | 6.1% | 34.5% | 44.1% | 177 / 0 / 0 | 27 / 21 / 17 |
| Four channels | 7.5% | 51.7% | 52.9% | 168 / 0 / 0 | 53 / 35 / 9 |
| Eight channels | 8.3% | 51.4% | 54.6% | 178 / 0 / 0 | 27 / 33 / 21 |
| Repeated queries | 7.6% → 7.6% | 53.0% → 52.9% | 53.7% → 53.4% | 175 / 0 / 0 | 46 / 27 / 23 |
| v6.2 — 6M (Variable Depth) | 5.6% | 53.7% | 52.3% | 170 / 0 / 0 | 42 / 29 / 6 |
| Gated delta | — | — | — | 162 / 16 / 40 | 62 / 28 / 11 |
| v6.2 — 6M (Variable Depth + Output Gate) | 6.7% | 52.9% | 50.8% | 167 / 0 / 0 | 50 / 20 / 13 |

The separation predates the 6M expansion. The common parent for 1701 chose the opposite answer 181 times. On 1702 and 1703 it did so just once in total. This is evidence of weak targeting on 1701, but average mass on three positions cannot establish that all attention is uniform, that gradients vanished, or that the output block caused the failure. Variable Depth raised group counts without noticeably raising this average.

### What each change tested

- **Independent keys.** We copied the query projection into a separate trainable key projection. The final mass on relevant outcomes fell from 51.9% to 34.5% for 1702 and from 54.1% to 44.1% for 1703 relative to the matched control. Reordered groups fell from 110 to 90.
- **More values per read.** We copied the scalar write into four or eight independently trained rows. Each output modulates 48 or 24 consecutive channels. Four values scored 125 reordered groups, eight scored 90. Both retained 397 wheel pairs. This gives little reason to widen the payload further on its own.
- **Repeated queries.** We held shifted keys and writes fixed and added a learned coordinate-wise multiple of the projected change in hidden state to the raw query from pass two onward. Feedback started at zero. Mean relevant mass moved less than 0.4 percentage points per seed from pass one to four. Individual queries can still move. This variant had the longest median fit and scored 103 reordered groups.
- **Variable Depth.** We independently shuffled 512 updates each at two, four and six passes using the training seed plus 6,200, backpropagating through every pass. All arms therefore used 6,144 recurrent iterations across batches. The gain came without extra parameters. A second continuation combined that schedule with a learned per-token sigmoid gate over the output block's residual. This arm started from the same 3M parent as the others.
- **Gated delta.** This local variant inspired by [Gated Delta Networks](https://arxiv.org/abs/2412.06464) uses eight values and a 32-component normalized shifted key. Each token first decays the state by `sigmoid(a + 3)`, then applies `S ← S + 2 sigmoid(b) (v − S k) kᵀ` and reads `tanh(S q)`. We linearly blended from the eight-channel softmax read at update one to delta alone at update 384. The dense triangular implementation was checked against a serial recurrence for values and gradients. It does not establish a streaming speedup. This arm alone made opposite-answer errors on the two stronger seeds among v6.2 models. Its 60 reordered groups compare poorly with 90 for eight channels. The update rule and the transition schedule changed together, limiting what this says about other delta designs.

## Depth and transfer

This first table counts each wording separately. One group here requires eight correct words, giving 144 possible successes. Uniform pooling replaces the learned read with length-scaled cumulative writes. The suffix control sees only the last three tokens of the question. BXA and BAX rearrange the source symbol X and cues A and B. The final column scores ordinary generation from plain text records.

| Model | Wording groups /144 at 1 / 2 / 4 / 8 passes | Uniform /144 | Suffix pairs /576 | BXA / BAX / new cues, each /36 | Phrases /288, supported /432, abstentions /576 |
|---|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 12 / 52 / 90 / 88 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| v6.0 — 6M (Balanced) | 9 / 37 / 70 / 78 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| v6.0 — 6M (Balanced) · 0.5 input gain | 17 / 58 / 92 / 90 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| v6.1 — 6M (Gated) | 19 / 59 / 77 / 68 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| v6.2 — 6M (Control) | 20 / 50 / 65 / 62 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Independent keys | 12 / 40 / 66 / 69 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Four channels | 17 / 34 / 73 / 71 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Eight channels | 15 / 29 / 64 / 75 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Repeated queries | 16 / 38 / 67 / 67 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| v6.2 — 6M (Variable Depth) | 22 / 78 / 76 / 68 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Gated delta | 5 / 29 / 44 / 47 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| v6.2 — 6M (Variable Depth + Output Gate) | 47 / 76 / 78 / 73 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Every model needed context to complete the familiar groups. None completed a group on unseen orders or new cues, and none solved the plain-text tasks. The protected bank and structured reader remain separate from ordinary generation. Passing the memory checks gives no evidence of free-text retrieval.

### Post-selection depth check

We reran the Control, Variable Depth and gated combination at **2 / 4 / 6 / 8** passes, intersecting group identities across all four wordings. We verified that the four-pass replay exactly reproduced the main counts and group identities.

| Model | Complete groups /36 | With newline /36 | Strict wheels /432 |
|---|---:|---:|---:|
| v6.2 — 6M (Control) | 8 / 14 / 14 / 14 | 8 / 14 / 14 / 14 | 390 / 391 / 388 / 388 |
| v6.2 — 6M (Variable Depth) | 17 / 17 / 16 / 15 | 17 / 17 / 16 / 15 | 418 / 413 / 413 / 410 |
| v6.2 — 6M (Variable Depth + Output Gate) | 17 / 15 / 15 / 14 | 17 / 15 / 15 / 14 | 394 / 395 / 395 / 395 |

The Variable Depth model scored 17 groups at both two and four passes. Sixteen solved groups overlapped. The remaining success changed from group 3 to group 8 on seed 1702. That seed also supplied the entire five-pair wheel advantage at two passes. Eight passes reduced both counts.

We then checked whether running two passes also preserved story quality and reordered answers. The four-pass results again had to reproduce the original evaluations before we used the two-pass measurements.

| Model | Passes | Fresh accuracy | Loss ↓ | Reserve accuracy | Loss ↓ | Reordered by seed /96 | Total /288 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6.2 — 6M (Control) | 2 | 43.76% | 2.849 | 35.80% | 3.349 | 0 / 17 / 46 | 63 |
| v6.2 — 6M (Control) | 4 | 45.35% | 2.740 | 37.45% | 3.229 | 0 / 39 / 71 | 110 |
| v6.2 — 6M (Variable Depth) | 2 | 45.00% | 2.762 | 37.24% | 3.248 | 0 / 61 / 76 | 137 |
| v6.2 — 6M (Variable Depth) | 4 | 45.17% | 2.755 | 37.26% | 3.240 | 0 / 55 / 79 | 134 |
| v6.2 — 6M (Variable Depth + Output Gate) | 2 | 45.07% | 2.757 | 37.34% | 3.236 | 0 / 56 / 71 | 127 |
| v6.2 — 6M (Variable Depth + Output Gate) | 4 | 45.12% | 2.750 | 37.43% | 3.228 | 0 / 64 / 58 | 122 |

Two passes on Variable Depth cost 0.17 percentage points of fresh story accuracy and gained three reordered groups. The fixed-depth control suffered substantially at two passes. These follow-ups reuse panels after seeing the main results. They support retesting two passes on additional seeds and new prompts. We did not measure decoding speed, and the four surrounding blocks still run at either depth.

## Training and integrity checks

Each run began at the corresponding #93 3M checkpoint. The continued 3M reference had the same additional training budget. Each of 1,536 updates mixed 16 game and 16 filtered story windows, each with 59 next-token targets. This yields **2,899,968 targets per fit** and **69,599,232 across the 24 new fits**. Data order and starting weights were checked by fingerprint for each seed. Initial logits had to match the parent to absolute tolerance 0.00002 and relative tolerance 0.00001, with identical first two greedy tokens on the first batch. All fits used fused AdamW, peak learning rate 0.001, 24 warmup and 96 cooldown steps, weight decay 0.01, gradient clipping at 1.0 and bfloat16 autocast.

The six new Core variants competed on total complete groups, with strict wheels, lower fresh loss and protocol order as tiebreakers. Variable Depth won outright. We used the last update for each fit and chose one variant across seeds. No best-seed or best-step selection entered the results. The reference checks verified fingerprints and historical language, wheel, group and two-token scores against the previous scorecard.

The protected system contributed 2,456,283 frozen entries including its tables. All 24 fits kept its fingerprint and passed live memory checks before and after a midpoint revision. Each check scored 24/24 stable and 24/24 changed with zero blank-control hits in either set. Generation used the neural path alone.

| Model | Counted entries | Trained parameters | Median fit seconds | Peak MiB | Final 64-step mean mixed loss by seed |
|---|---:|---:|---:|---:|---:|
| v6.2 — 6M (Control) | 5,992,697 | 3,536,414 | 67.9 | 412.3 | 1.864 / 1.842 / 1.856 |
| Independent keys | 5,998,841 | 3,542,558 | 70.4 | 410.9 | 1.865 / 1.841 / 1.851 |
| Four channels | 5,993,273 | 3,536,990 | 69.6 | 412.9 | 1.870 / 1.840 / 1.851 |
| Eight channels | 5,994,041 | 3,537,758 | 69.7 | 412.9 | 1.869 / 1.838 / 1.853 |
| Repeated queries | 5,992,729 | 3,536,446 | 80.3 | 419.9 | 1.865 / 1.840 / 1.853 |
| v6.2 — 6M (Variable Depth) | 5,992,697 | 3,536,414 | 68.6 | 438.0 | 1.874 / 1.851 / 1.858 |
| Gated delta | 5,994,427 | 3,538,144 | 73.4 | 416.0 | 1.868 / 1.840 / 1.844 |
| v6.2 — 6M (Variable Depth + Output Gate) | 5,992,954 | 3,536,671 | 69.9 | 443.7 | 1.865 / 1.849 / 1.857 |

Recorded training times sum to 28.3 minutes on an RTX 3080 using PyTorch 2.9.1+cu130. Peak is the highest PyTorch allocation among the three fits. Some runs overlapped evaluation or tests, so small timing differences are inconclusive.

## Recommended next experiment

Trace the last query, per-cue answer margins and opposite-world errors through checkpoints leading up to #93. Identify when 1701 diverges from 1702 and 1703. At that stage, compare unchanged training with a single intervention on the matcher, keeping the token stream fixed and adding fresh seeds. Carry Variable Depth forward as a separate control at two and four inference passes. Require gains on new cue words and unseen orders before claiming more general rule use.

## Reproduction

[Protocol](BACA_V62_PROTOCOL.md) · [Model and read equations in code](../dev_slm_liquid/v62.py) · [Fit](../dev_slm_liquid/v62_train.py) · [Evaluation and traces](../dev_slm_liquid/v62_eval.py) · [Selection and validation](../dev_slm_liquid/v62_report.py)

Set `$tok`, `$root`, `$balanced` and `$cache` to the verified tokenizer JSON, v4.9 parent directory, #93 balanced Core directory and filtered NPZ described in the [v6.1 report](BI_LIQUID_V61.md). Set `$three`, `$six` and `$gates` to the directories containing the archived v6 3M, balanced 6M and v6.1 output-gate checkpoints. Start in this repository with its CUDA Python environment active and an unused output folder.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/v62-repeat'
$inputs = @($tok, $root, $balanced, $cache, $out)
$refs = @('--three', $three, '--six', $six, '--gates', $gates, '--scores', "$out/scores")
$first = @('3M', '6M', 'post_half', 'output', 'control', 'split', 'four', 'eight', 'requery', 'depth', 'delta')
python -u -m dev_slm_liquid.v62_train @inputs --seeds 1701 1702 1703
python -u -m dev_slm_liquid.v62_eval @inputs @refs --arms @first
python -m dev_slm_liquid.v62_report "$out/scores" --select
$paired = (Get-Content -Raw "$out/scores/selection.json" | ConvertFrom-Json).selected + '_output'
python -u -m dev_slm_liquid.v62_train @inputs --arms $paired
python -u -m dev_slm_liquid.v62_eval @inputs @refs --arms $paired
python -u -m dev_slm_liquid.v62_eval @inputs @refs --confirm --arms @first $paired
python -m dev_slm_liquid.v62_depth $tok $out "$out/scores" $cache
python -m dev_slm_liquid.v62_report "$out/scores" --dest "$out/report.json"
```

The training command defaults to the seven initial arms. Evaluation may be split by seed or arm. The recorded run overlapped some evaluation with training, with the same frozen selection rule and no updates from evaluation. Local bundles can be opened with `Context6.load(path)`. Experiment names are part of filenames and metadata. Only code, tests, documentation and the compact JSON scorecard are tracked.

The prior, development and confirmation panels are internal diagnostic tasks. The external entailment suite remained sealed. These scores say nothing directly about its benchmarks.
