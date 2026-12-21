# Bi-Liquid BACA v6.5 — 6M (Read alignment)

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Crossover](BI_LIQUID_V65_CROSS.md) · [Training](../dev_slm_liquid/v65_align.py) · [Evaluation](../dev_slm_liquid/v65_align_eval.py) · [Scores](../reports/bi_liquid_v65_align.json) · [Ablation](../reports/bi_liquid_v65_suffix.json) · [Replication](../reports/bi_liquid_v65_replication.json)

Can a frozen continuation learn to use matching evidence without an evaluator choosing positions or reversing signs? We trained adapters on ordinary next-token prediction, then scored greedy answers from the whole vocabulary. The default remains Bi-Liquid BACA v6.0 — 6M (Balanced).

## First comparison

We started with the four matcher × stream combinations on reader 1701. Each model saw exactly the same examples. The first three adapters started at the original function. All operated at every position and used the frozen Core writes.

- **Gain** uses 193 parameters. A linear function of the local features plus one scales the post-tanh read. The gain is clipped to [−2, 2].
- **Routing** uses four parameters. Each adds a weighted cosine similarity to the original attention logits. These compare the current input-block representation with the representation before a candidate write, and likewise one, two and three positions further back.
- **Joint** learns both adjustments together.

The gains stayed positive on every held-out final query. On the original 6302 run, learned routing increased matching mass from 10.3% to 14.9% and improved correct opposite pairs from 148 to 287 of 1,200. It still solved zero complete groups. Across four checkpoints, each of the three adapters solved just one group in 1,200, all on the 6302 × 6301 cross.

## Follow-up with explicit sequence lookup

We added a separate architectural test after seeing the weak transfer above. It uses eight learned coefficients and a fixed causal lookup. At every position, look for earlier occurrences of the last one, two, three and four token IDs. Collect the scalar writes immediately following each previous occurrence, using only visible tokens. For each length with a match, one coefficient adjusts the original read and the other adds the mean retrieved write after the same length scaling and tanh used in the Core.

This mechanism has a task-relevant advantage. In the standard game, the last two tokens are the cues and their earlier occurrences precede the evidence. The lookup has no game parser, target labels, wheel directions or manually chosen sign. Its two-token branch can recover the same positions as the earlier corrected-routing diagnostic. The original softmax attention stays frozen. The scorecard's matching mass and negative gain rate describe the native path, excluding this added branch. Eight parameters still require extra work, including four sequence-length-squared comparisons per input.

| Matcher × stream | Held-out groups, base → lookup | Rearranged groups, lookup | New cue groups, lookup | Familiar groups, base → lookup | Strict wheels, base → lookup |
|---|---:|---:|---:|---:|---:|
| 6301 × 6301 | 0 → 0 | 0 | 0 | 250 → 250 | 135 → 135 |
| 6301 × 6302 | 0 → 0 | 0 | 0 | 0 → 0 | 115 → 113 |
| 6302 × 6301 | 0 → 5 | 10 | 1 | 187 → 166 | 112 → 115 |
| 6302 × 6302 | 0 → 16 | 18 | 21 | 259 → 253 | 144 → 144 |

Each cue panel contains 300 groups of eight questions. Wheel scores are out of 144. On 6302 × 6302, the 16 successes spanned 13 of the 25 reserved alphabets. Word accuracy rose from 1,149 to 1,365 out of 2,400. Story hits moved from 7,297 to 7,285 out of 16,384, and historical reordered groups moved from 69 to 68 out of 96. Across the four crossover endpoints, familiar groups fell from 696 to 669.

The 6301 × 6302 run learned a negative weight of −0.752 on the two-token write and solved zero complete groups. The earlier 204 groups came from replacing the entire final read with a sign-reversed exact match. The learned lookup mixes multiple reads and changes earlier states too.

## Disjoint words and ablation

After observing the initial gains, we selected the next 100 eligible story words by frequency after the v6.4 pool of 1,100. They were excluded from both the game-training cue pool and the original reserved set. They are less frequent story words, not new tokenizer entries. The same underlying test questions and targets were used. The rearranged panel instead shuffles demonstration order and reassigns the original 100 reserved words. Neither check tests a new grammar.

In the [ablation](../dev_slm_liquid/v65_suffix_check.py), we zeroed both learned coefficients for two-token matches without refitting. All four crossover endpoints fell to zero complete groups on both the original reserved set and the disjoint word set. This establishes dependence on the two-token branch in these runs. It does not establish that this branch alone would suffice.

## Replication and decision

We used the same practice stream, hyperparameters and final-step scoring on the four remaining v6.4 remapping checkpoints. All four fits completed before scoring any of them. The table below counts each of the six original training seeds once, excluding the two crossed runs. All six base models scored zero groups on the new words.

| Reader | Training seed | Held-out, base → lookup | Rearranged, base → lookup | New words, lookup | Familiar, base → lookup |
|---|---:|---:|---:|---:|---:|
| 1701 | 6301 | 0 → 0 | 0 → 0 | 0 | 250 → 250 |
| 1701 | 6302 | 0 → 16 | 0 → 18 | 21 | 259 → 253 |
| 1702 | 6303 | 1 → 1 | 2 → 2 | 0 | 259 → 212 |
| 1702 | 6304 | 0 → 0 | 0 → 0 | 0 | 207 → 235 |
| 1703 | 6305 | 0 → 0 | 0 → 0 | 0 | 300 → 300 |
| 1703 | 6306 | 0 → 0 | 0 → 0 | 1 | 230 → 215 |
| **Total / 1,800** | | **1 → 17** | **2 → 20** | **22** | **1,505 → 1,465** |

**Keep the lookup experimental.** All 16 additional held-out groups came from 6302. The other two readers showed no net improvement on that panel, and the six models lost 40 familiar groups. Standard strict wheels stayed at 803/864, historical reorders rose from 402 to 411/576 and story hits moved from 43,685 to 43,673/98,304. These small aggregate changes conceal substantial differences among seeds.

The next comparison should separate the effect of the lookup from the cost of disturbing the existing read. On frozen checkpoints, compare the learned blend with a separate signed branch that can leave a confident native read alone. Require held-out gains on multiple readers and preserved familiar performance before considering a default change.

## Practice and reproducibility

Each fit used 384 Adam updates of 32 windows, each supplying 59 next-token targets, for 724,992 targets. Half the windows were stories. The other half included wheel rehearsal and 2,048 pairs of opposite games using single-axis and agreement rules. We reassigned cue words in 1,024 pairs using only the 1,000-word training pool. No exception-rule queries, direction labels, copy curriculum, pairwise loss or benchmark supervision were used. Inference and fitting used four passes and 0.625 input gain. Learning rates were 0.003 for gain, 0.08 for routing and 0.03 for lookup. We scored the final update in every arm.

The full study trained 20 adapters on an RTX 3080 and processed 14,499,840 next-token targets. Every fit checked exact starting hidden states, frozen base weights and adapter reload. No checkpoint selection used evaluation accuracy. The lookup and its ablation were exploratory additions after seeing the initial comparison.

Use the verified tokenizer, filtered story cache, v6.4 remapping folder and v6.5 crossover folder. Choose a fresh adapter directory. The suffix and replication fits reuse the original practice manifest.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$adapters = 'checkpoints/align-repeat'
python -u -m dev_slm_liquid.v65_align $tokenizer $cache $v64 $cross $adapters
python -u -m dev_slm_liquid.v65_align $tokenizer $cache $v64 $cross $adapters --suffix
python -u -m dev_slm_liquid.v65_align_eval $tokenizer $cache $v64 $cross $adapters "$adapters/scores.json"
python -u -m dev_slm_liquid.v65_suffix_check $tokenizer $cache $v64 $cross $adapters "$adapters/ablation.json"
python -u -m dev_slm_liquid.v65_align_replicate $tokenizer $cache $v64 $cross $adapters "$adapters/replication.json"
python -m pytest -q tests/test_liquid_v65_align.py tests/test_liquid_v65_cross.py tests/test_liquid_v64.py
```
