# Bi-Liquid BACA v6.3 · Matcher dry run and 6M input gain evaluation

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Pre-launch audit](BI_LIQUID_V63_AUDIT.md) · [Matcher data](../reports/bi_liquid_v63_matcher.json) · [Gain data](../reports/bi_liquid_v63_gain.json)

**Use v6.2 — 6M (Variable Depth) at two passes and 0.625 input gain as the reasoning reference for the next experiment.** It cleared the five development thresholds and solved 175/288 groups on eight new demonstration orders. Keep v6.0 — 6M (Balanced) as the default. The reasoning reference lost story accuracy, and all of its complete groups came from two seeds. We took zero optimizer steps.

## What the 6M expansion retained

The inference change scales only the residual added by the input block. For Prelude output x and input block B, the Core receives x + g(B(x) − x). We tested one common gain across three archived seeds. Each row represents the same checkpoint per seed throughout its gain sweep.

| Weights | Passes | Gain | Story accuracy | Loss | Complete /36 | Reordered /288 | Wheels /432 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6.0 — 6M (Balanced) | 4 | 1 | 45.27% | 2.741 | 14 | 117 | 420 |
| v6.0 — 6M (Balanced) | 4 | 0.5 | 44.42% | 2.790 | 22 | 162 | 420 |
| v6.0 — 6M (Balanced) | 4 | 0.625 | 44.84% | 2.762 | 18 | 142 | 420 |
| v6.2 — 6M (Variable Depth) | 4 | 0.625 | 44.82% | 2.777 | 20 | 164 | 426 |
| v6.2 — 6M (Variable Depth) | 2 | 1 | 45.00% | 2.762 | 17 | 137 | 418 |
| v6.2 — 6M (Variable Depth) | 2 | 0.875 | 44.93% | 2.764 | 20 | 159 | 425 |
| v6.2 — 6M (Variable Depth) | 2 | 0.75 | 44.89% | 2.771 | 21 | 168 | 432 |
| v6.2 — 6M (Variable Depth) | 2 | 0.625 | **44.67%** | **2.786** | **22** | **172** | **432** |
| v6.2 — 6M (Variable Depth) | 2 | 0.5 | 44.19% | 2.817 | 21 | 171 | 432 |

The 0.625 and 0.75 two-pass settings were the only two of 15 to reach ≥21,873 story hits out of 49,152, ≤2.80 nats, ≥21 groups, ≥162 reorders and ≥420 strict wheel pairs. Gain 0.625 earned one extra group and four extra reorders over 0.75, giving up 108 story hits. It beat the story threshold by 85 hits. After selection, the width-matched v6.2 fixed-depth control at the same two passes and 0.625 gain scored 43.05% story accuracy, 2.891 nats, 14 groups, 102 reorders and 426 wheels. Holding inference fixed, the variable schedule gained eight groups, 70 reorders and six wheels.

We reused the [archived scores](../reports/bi_liquid_v63_audit.json) at gains 0.5 and 1 and scored the three intermediate gains at each of the three model/depth combinations. We ranked by passing all thresholds, then meeting language and wheels together, then meeting language, then groups, reorders, wheels and story hits. Ties follow grid order. The scorecard key `depth_2_5` means variable-depth training, two inference passes, five eighths gain. No per-seed selection entered the results.

## How much of the original reasoning survived expansion?

We reloaded the three v5.9 — 3M (Balanced) parent checkpoints (#93), verified their fingerprints against the training sources and scored them at four passes. They solved **18/36 groups and 160/288 reorders** with 27.14% fresh story accuracy and 426/432 wheels. These are the actual starting weights. The continued 3M comparator received the same additional targets as the expanded 6M variants.

The [retention scorecard](../reports/bi_liquid_v63_retention.json) tracks identities within each seed and permutation. Kept and lost are relative to #93. Added counts new successes on previously unsolved groups. The 3M model has no added input block, so input gain does not apply.

| Bi-Liquid BACA model | Passes | Input gain | Primary kept / lost / added | Primary total | Reorders kept / lost / added | Reordered total |
|---|---:|---:|---:|---:|---:|---:|
| v6.0 — 3M (Continued) | 4 | — | 16 / 2 / 5 | 21 | 143 / 17 / 23 | 166 |
| v6.0 — 6M (Balanced) | 4 | 1 | 9 / 9 / 5 | 14 | 86 / 74 / 31 | 117 |
| v6.2 — 6M (Variable Depth) | 4 | 1 | 11 / 7 / 6 | 17 | 102 / 58 / 32 | 134 |
| v6.2 — 6M (Variable Depth) | 2 | 0.625 | **16 / 2 / 6** | **22** | **140 / 20 / 32** | **172** |

The selected setting preserved 16 of 18 original groups and 140 of 160 reorders. It also shared 19 of 21 groups and 147 of 166 reorders with the continued 3M model. These are behavioral comparisons between checkpoints. They cannot establish whether an internal circuit was preserved or relearned.

## Confirmation after locking the setting

The new questions use permutations 632100–632107 on the four existing splits twice, checked against earlier prompts and the matcher monitoring panel. The new story panel is the seventh disjoint block of 256 windows in the filtered cache. We checked 60-token prefix uniqueness across training and all seven blocks. The historical 44.5% threshold applies to the original story panel. On this separate block, compare models on the same examples.

| Bi-Liquid BACA model | Passes | Input gain | New orders by seed /96 | Total /288 | Seventh block | Loss |
|---|---:|---:|---:|---:|---:|---:|
| v6.0 — 6M (Balanced) | 4 | 1 | 0 / 32 / 87 | 119 | 41.70% | 2.946 |
| v6.0 — 6M (Balanced) | 4 | 0.5 | 0 / 65 / 95 | 160 | 41.06% | 3.000 |
| v6.2 — 6M (Control) | 2 | 0.625 | 0 / 36 / 68 | 104 | 39.42% | 3.104 |
| v6.2 — 6M (Variable Depth) | 4 | 0.5 | 0 / 84 / 92 | 176 | 40.61% | 3.014 |
| v6.2 — 6M (Variable Depth) | 2 | 0.5 | 0 / 84 / 88 | 172 | 40.41% | 3.024 |
| v6.2 — 6M (Variable Depth) | 2 | 0.625 | 0 / 87 / 88 | 175 | 40.92% | 2.991 |

Of the 56 extra groups versus v6.0 — 6M (Balanced) on the new orders, 55 came from seed 1702. The original panel gave 0 / 11 / 11 complete groups, all with correct newlines. Every seed retained 144/144 strict wheels. The new orders reuse rule families and three existing models. They give no estimate of emergence reliability across independent runs.

The selected models retained their fingerprints. Memory scored 24/24 stable and 24/24 changed per reader before and after a live revision, with no blank hits. The separate single-wording tests yielded 234/288 correct words on familiar inputs, 58 on unfamiliar cues, 87 on BXA and 103 on BAX. All three unfamiliar panels remained at 0/36 complete groups.

## Does seed 1701 already differ before matcher training?

Yes, for these three inherited wheel checkpoints. We crossed **all six** fresh matcher initializations with **all three** parent systems and evaluated the same 384 monitoring prompts. Each projection had the same fingerprint across all parents. The new prompts use permutation 630100 and four wordings. They are distinct from the historical comparison and confirmation prompts. No training window shares their 60-token demonstration prefix.

| Parent | Prelude cosine gap | Local feature cosine gap | Matching mass | Other outcome mass | Matching share of outcome mass |
|---|---:|---:|---:|---:|---:|
| 1701 | 0.157 | 0.037 | 10.29% | 23.37% | 30.74% |
| 1702 | 0.192 | 0.094 | 15.14% | 24.22% | 38.51% |
| 1703 | 0.229 | 0.111 | 16.08% | 19.39% | 45.34% |

The gap is the mean cosine of the final query with the three matching cue ends minus its mean cosine with the other nine. It uses positions immediately before demonstrated outcomes, as the shifted key does. Local features enter the new matcher. The last column averages the ratio of matching mass to all demonstrated outcome mass over the six projections. Equal allocation among the twelve outcomes would give 25%.

Parent 1701 had lower matching mass than both other parents for **each** draw. Even before projection, its local features separated the two classes of cue ends less strongly. This rules out fresh projection randomness as the sole source of the initial gap on these examples. The reader and wheel Core vary together, so we cannot attribute it to either component alone. A lower starting score does not establish what will happen during rehearsal.

## What the dry run validated

| Reader and wheel parent | Assigned fresh seeds |
|---|---|
| 1701 | 6301, 6302 |
| 1702 | 6303, 6304 |
| 1703 | 6305, 6306 |

We retained the planned six assignments for the paired optimizer study. The full 3 × 6 matrix above was evaluation only. The assigned seeds control the newly initialized matcher and game streams. All use the same filtered stories. We restored each verified trained wheel Core before attaching the matcher.

- **Control** uses a fixed scale of 6, peak learning rate 0.001 and weight decay 0.01.
- **Optimizer** doubles the peak rate to 0.002 and removes decay only for the matcher and write weights. Both groups follow the same 24-step warmup and 96-step cooldown, restarted per stage.
- **Temperature** adds one scalar initialized at 6, with peak rate 0.001 and zero decay for that scalar. The forward pass clamps it at 6. A post-step hook projects it back to the floor during future fitting. The dry run checked the projection function and the gradient at the floor. It did not exercise an optimizer update.

All 18 configurations processed the first batch of each of the four stages at their original initial weights. The 72 BF16 probes gave identical hidden states and shared gradients within each paired triple. Temperature gradients were finite and nonzero in all 24 probes. The dry run verified immutable model and stream hashes, empty optimizer state and protected reader checks. Control and optimizer use 2,883,067 counted entries. Temperature uses 2,883,068.

Each planned fit has 2,304 rehearsal, 768 agreement, 768 mixed format and 768 balanced updates, each with 32 windows × 59 targets. This is 8,699,904 targets per fit. No checkpoint was trained or selected from these probes. The recorded probe values describe the starting model on four different batches.

**Next training decision.** Keep the six assigned pairs fixed. Monitor the local feature gap alongside matching mass at 96-update intervals. Require >40% mass after formats and again after balanced practice for every seed, intact memory and reasoning retention against paired controls. If the 1701 descendants remain weak, compare local feature learning across lineages before adding another attention head. The opt-in setup here prepares optimizers and streams. It contains no fitting loop.

## Reproduction

Use the CUDA environment and verified local assets described in the [audit](BI_LIQUID_V63_AUDIT.md). Set the tokenizer, cache, v4.9 bundle directory, wheel directory, #93 balanced Core directory, v6.0 — 6M (Balanced) directory and v6.2 directory below. Use unused output filenames. All commands leave the archived weights and default model unchanged.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
python -u -m dev_slm_liquid.v63_matcher $tokenizer $cache $v49 $wheels checkpoints/matcher.json
python -u -m dev_slm_liquid.v63_gain $tokenizer $cache $six $v62 checkpoints/gain.json
python -u -m dev_slm_liquid.v63_retention $tokenizer $cache $v49 $balanced checkpoints/gain.json checkpoints/retention.json
python -m pytest -o addopts= -q tests/test_liquid_v63_matcher.py
```
