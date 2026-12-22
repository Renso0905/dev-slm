# Bi-Liquid BACA v6.9D — Two visible tokens recover the evidence response

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen design](https://github.com/Renso0905/dev-slm/blob/cab9958a88d08b9a524bec91bc09d62dbcb670c7/docs/BI_LIQUID_V69D_PLAN.md) · [Manifest](../reports/bi_liquid_v69d_plan.json) · [Scores and decisions](../reports/bi_liquid_v69d.json) · [v6.9C](BI_LIQUID_V69C.md)

**All 12 frozen early-start 1703 trajectories passed on the original questions and all three fresh cue assignments at both ages.** On the original panel at update 2,304, ordinary attention solved 6.25 of 300 complete groups on average. A fixed two-token lookup solved 85.67, compared with 85.58 when given the evidence locations. No model weights changed.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** This is a 3M research result on a selected lineage. Even with the lookup, the models solved only 29.1% of complete groups across these panels. Ordinary attention still struggled to find the evidence.

![Mean complete groups and weaker-checkpoint recovery of the specific missed groups for every trajectory](BI_LIQUID_V69D.svg)

## What changed at inference

At each position, the [evaluator](../dev_slm_liquid/v69d_eval.py) looks for earlier occurrences of the last two visible token IDs. It averages the model's scalar writes immediately following those matches, using only positions already visible. It applies the usual length scaling and tanh, falling back to native attention when there is no match. The model still has to interpret the evidence and predict a target absent from the prompt.

In this grammar, the final two tokens identify precisely the three relevant demonstrations. We verified this on every batch. Replacing only the final read while keeping the native prefix produced identical logits to the supplied-location diagnostic. This equality follows from the question format. The primary experiment instead ran lookup **at every position**, so changes to earlier computations could disrupt the final answer.

## Frozen decision and measurements

Each panel has 2,400 questions, arranged into 1,200 opposite pairs and 300 groups of eight. A complete group requires all eight answers correct under greedy full-vocabulary decoding. Each row shows mean complete groups over 12 trajectories. The last column sums the groups recovered by lookup among those solved by corrected inference and missed by native attention, paired within each trajectory.

| Panel | Update | Native | Two-token | Corrected | 75% blend | Specific groups recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2,208 | 6.58 | 91.67 | 91.83 | 83.42 | 1,023 / 1,025 |
| Original | 2,304 | 6.25 | 85.67 | 85.58 | 80.75 | 954 / 956 |
| Reshuffled | 2,208 | 5.92 | 83.17 | 83.08 | 76.67 | 928 / 929 |
| Reshuffled | 2,304 | 5.42 | 82.75 | 82.75 | 76.67 | 930 / 932 |
| Pool B | 2,208 | 4.42 | 93.92 | 93.83 | 85.00 | 1,074 / 1,075 |
| Pool B | 2,304 | 4.83 | 91.00 | 90.83 | 82.92 | 1,032 / 1,033 |
| Pool C | 2,208 | 3.33 | 88.17 | 88.00 | 78.08 | 1,016 / 1,017 |
| Pool C | 2,304 | 4.92 | 82.42 | 82.25 | 74.75 | 928 / 929 |

The [decision rules](../dev_slm_liquid/v69d_rules.py) required at least 9 of the same 12 trajectories to clear every threshold twice on every panel. All 96 individual comparisons passed. The smallest corrected advantage was 45 groups (required 10), the lowest lookup score was 46 (required 35), and the lowest net recovery and lowest specific recovery were each 97.83% (required 70% each). The decision uses integer counts before rounding.

| Route | Complete groups | Gained vs native | Lost vs native | Gained vs corrected | Lost vs corrected | Net recovery | Specific recovery | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-token | 8,385 | 7,903 | 18 | 18 | 11 | 7,885 / 7,878 | 7,885 / 7,896 | 12/12 |
| One-token | 0 | 0 | 500 | 0 | 8,378 | −500 / 7,878 | 0 / 7,896 | 0/12 |
| 75% blend | 7,659 | 7,170 | 11 | 139 | 858 | 7,159 / 7,878 | 7,038 / 7,896 | 12/12 |

These descriptive totals count 28,800 group evaluations, including repeated measures. Native solved 500, corrected solved 8,378 and reversing the corrected scalar solved zero. Lookup missed 11 corrected successes and added 18 others. This explains why net recovery slightly exceeds 100% while specific recovery is 99.86%. The seven-group surplus gives little reason to prefer lookup over supplied locations on accuracy alone. Its advantage is that it uses only visible tokens.

The one-token control combines demonstrations sharing a final cue even if the first cue differs. It solved 116,875 of 230,400 individual questions but zero complete groups. The two-token key preserves the distinction between those demonstrations. The blend mixed 75% lookup with 25% learned attention and also passed, with lower specific recovery. Neither control entered the primary decision.

## Scope and next experiment

The 12 trajectories are the replication units. They share an inherited reader and were chosen for strong corrected performance in C. The three fresh assignments change cue identities while preserving all underlying questions, order, lengths and answers. Reshuffling reuses the original vocabulary. B and C use separate pools from earlier diagnostics. These results establish transfer across assignments in this grammar. They leave open whether attention can learn the lookup or whether the response survives more varied evidence.

**Recommended v6.9E** — Freeze the same models and generate new underlying questions. Vary the number of relevant demonstrations and the number of distractors sharing just one cue while holding prompt length fixed. Compare native, two-token and supplied-location reads on matched questions. If corrected performance drops too, the issue extends to how the model uses evidence. If corrected holds while full lookup drops, isolate the effect of changes to earlier positions. Freeze the tests before scoring.

## Verification and reproduction

The design pinned seeds 692101–692112, both checkpoint hashes per seed, and four panel hashes before scoring. The [panel builder](../dev_slm_liquid/v69d_panels.py) verified 9,600 distinct prompts. All 24 original native, corrected and reversed baselines matched C at word, pair and group levels. The evaluator checked native replay, finite logits and unchanged model fingerprints. A separate audit reconstructed all 288 comparisons from group identities. In the scorecard each 75-digit hexadecimal mask encodes 300 groups with group zero in the least significant bit.

Use the local tokenizer, v4.9 model directory, rescue directory and filtered cache from C. Set `$origin` to its 1703 checkpoint directory. The run used four passes, gain 0.625 and zero training targets. Weights and data stay local.

```powershell
$env:OMP_NUM_THREADS = '1'
$origin = 'G:\dev-slm-v69c\checkpoints\v69c\1703'
$out = 'checkpoints/v69d-repeat'
New-Item -ItemType Directory -Path $out
python -u -m dev_slm_liquid.v69d_eval $tokenizer $root $rescue $cache $origin "$out/results.json"
python -m pytest -q tests/test_liquid_v69d.py tests/test_liquid_v69d_archive.py
```
