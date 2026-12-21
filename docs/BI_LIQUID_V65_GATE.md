# Bi-Liquid BACA v6.5 — 6M (Confidence-gated retrieval)

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Prior lookup](BI_LIQUID_V65_ALIGNMENT.md) · [Training](../dev_slm_liquid/v65_gate.py) · [Evaluation](../dev_slm_liquid/v65_gate_eval.py) · [Scores](../reports/bi_liquid_v65_gate.json) · [Gate swap](../reports/bi_liquid_v65_switch.json)

**The gate protected familiar reasoning. Transfer still depended on seed 6302.** Across the six original v6.4 remapping checkpoints, the gated branch retained every familiar group solved by the frozen models and added seven. All 23 additional groups on the original reserved words came from 6302. Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as the default until gains replicate across readers.

## What the gate does

At every position, find earlier occurrences of the last two visible tokens with a visible continuation. Add up the frozen matcher's softmax attention on those continuations. This measures support for the lookup, a proxy for confidence. A confident prediction about a different position could still have low support.

With no continuation, both new branches stay off. Otherwise the open branch applies its full correction. The gated branch applies the full correction at support up to 20%, scales it down linearly from 20% to 40%, and stays off at 40% or higher. We chose these thresholds before fitting and used them across all six seeds.

Both branches learn four signed coefficients from zero. Each weights the mean frozen write following a matching suffix of one, two, three or four token IDs, scaled by the square root of prefix length and passed through tanh. The branch adds the gated sum to the native read. The earlier eight-coefficient lookup could also rescale the native read. With the gate closed the local read stays unchanged, although earlier corrections can still affect later predictions through attention.

The branch sees no labels, cue list or evaluator-selected locations. It does exploit a structural property of these games. The last two tokens identify the cue pair and the following token in each earlier occurrence carries evidence. Lookup still incurs quadratic comparisons even with the gate closed.

## Main results

Each panel has 300 groups per seed, with eight greedy full-vocabulary answers required per group. The rearranged panel reassigns the reserved words and shuffles demonstrations. The disjoint panel uses another 100 less frequent story words outside both game cue pools. All three transfer panels reuse the same underlying questions. The words can occur in stories and the grammar stays fixed.

| Variant | Familiar / 1,800 | Reserved / 1,800 | Rearranged / 1,800 | Disjoint / 1,800 | Familiar lost / gained vs frozen |
|---|---:|---:|---:|---:|---:|
| Frozen | 1,505 | 1 | 2 | 0 | — |
| Previous lookup | 1,465 | 17 | 20 | 22 | 85 / 45 |
| Separate, open | 1,487 | 18 | 21 | 25 | 39 / 21 |
| **Separate, gated** | **1,512** | **24** | **25** | **26** | **0 / 7** |

| Reader | Seed | Familiar, frozen → gated | Reserved, frozen → gated | Rearranged, gated | Disjoint, gated | Mean gate on reserved questions |
|---|---:|---:|---:|---:|---:|---:|
| 1701 | 6301 | 250 → 250 | 0 → 0 | 0 | 0 | 0.871 |
| 1701 | 6302 | 259 → 262 | 0 → 23 | 23 | 25 | 1.000 |
| 1702 | 6303 | 259 → 259 | 1 → 1 | 2 | 0 | 0.941 |
| 1702 | 6304 | 207 → 207 | 0 → 0 | 0 | 0 | 0.989 |
| 1703 | 6305 | 300 → 300 | 0 → 0 | 0 | 0 | 0.999 |
| 1703 | 6306 | 230 → 234 | 0 → 0 | 0 | 1 | 0.952 |

The gate closed on 12,328 of 14,400 familiar final questions (85.6%) and zero reserved final questions. On 6302 the 23 reserved groups spanned 16 of 25 alphabets. On 6305 the gate also opened almost completely, yet the model solved zero reserved groups. Low gate activity cannot explain the missing transfer there. Across all six, correct reserved answers rose from 5,866 to 6,259 of 14,400, but complete groups reached only 1.33%.

| Variant | Story hits / 98,304 | Original groups / 72 | Historical reorders / 576 | Strict wheels / 864 |
|---|---:|---:|---:|---:|
| Frozen | 43,685 | 53 | 402 | 803 |
| Previous lookup | 43,673 | 53 | 411 | 803 |
| Separate, open | 43,672 | 51 | 399 | 803 |
| Separate, gated | 43,663 | 53 | 402 | 803 |

The gated branch cost 22 story hits (0.022 percentage points). Historical reorders moved from 60 to 58 on 6304 and 63 to 65 on 6306. Identical totals can hide changes within seeds.

## Inference-only gate swap

After the main run, we switched the gate with all learned coefficients fixed and rescored the four cue panels on all six seeds. The swap scorecard keys denote the training setting. The inference setting is the opposite.

| Training | Inference | Familiar | Reserved | Rearranged | Disjoint |
|---|---|---:|---:|---:|---:|
| Open | Open | 1,487 | 18 | 21 | 25 |
| Open | Gated | 1,508 | 19 | 21 | 25 |
| Gated | Open | 1,464 | 25 | 25 | 26 |
| Gated | Gated | 1,512 | 24 | 25 | 26 |

With the gated fit, opening the branch at inference lost 48 familiar groups on net for one additional reserved group. Holding gated inference fixed, training with the gate added five reserved groups, all on 6302. These six fits share three frozen readers and the same practice stream. The results support using a gate for retention in this setting. They leave the cause of the seed-specific response unresolved.

A useful next check is to exchange the four fitted coefficients between 6302 and the other checkpoints at fixed gated inference. That would distinguish a transferable correction from an advantage tied to how the receiving model processes retrieved writes.

## Reproduction

The 12 fits ran on an RTX 3080 before any branch was scored. Each used the earlier practice stream verified by digest, four passes, 0.625 input gain, Adam at 0.03, gradient clipping at 1 and 384 updates of 32 windows with 59 next-token targets each. That is 724,992 targets per fit and 8,699,904 total. Half the windows were stories. The game portion included wheel rehearsal and 2,048 opposite conditional pairs, half remapped. No benchmark supervision or selection by evaluation accuracy was used.

We checked exact starting hidden states, frozen weights and adapter reloads. Frozen and previous lookup scores were replayed on all four cue panels. Their standard battery results came from the prior scorecards. Both new variants ran the full standard battery. Use the same tokenizer, story cache, original v6.4 remapping checkpoints and earlier adapter directory as the [alignment study](BI_LIQUID_V65_ALIGNMENT.md). Choose a fresh output directory.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$gate = 'checkpoints/gate-repeat'
python -u -m dev_slm_liquid.v65_gate $tokenizer $cache $v64 $adapters $gate
python -u -m dev_slm_liquid.v65_gate_eval $tokenizer $cache $v64 $adapters $gate "$gate/results.json"
python -u -m dev_slm_liquid.v65_gate_eval $tokenizer $cache $v64 $adapters $gate "$gate/switch.json" --switch "$gate/results.json"
python -m pytest -q tests/test_liquid_v65_gate.py tests/test_liquid_v65_align.py
```
