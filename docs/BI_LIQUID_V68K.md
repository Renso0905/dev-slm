# Bi-Liquid BACA v6.8K — What carried developmental readiness?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen design and rules](https://github.com/Renso0905/dev-slm/blob/83e1e836a33d2071438e8c4a2e49fc57c2cc08e7/docs/BI_LIQUID_V68K_PLAN.md) · [Manifest](../reports/bi_liquid_v68k_plan.json) · [Replay checks](../reports/bi_liquid_v68k_replay.json) · [Scores and decisions](../reports/bi_liquid_v68k.json)

**Sustained behavior followed the learned weights. The overall readiness test remained unresolved.** In all 16 matched settings, the sustained trajectory's weights passed both late behavioral checks after receiving the transient trajectory's AdamW history. The reciprocal swap passed once. The stored moments could still change how strongly the model responded to the same evidence, especially with the early transient weights.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** These results concern continued learning with two selected pairs from a single initialization. Even the strongest native endpoint solved only 11 of 300 complete groups without supplied evidence locations.

![Response recovered and groups solved by each reciprocal swap](BI_LIQUID_V68K.svg)

## Frozen decision

Each matched setting has four cells. The first digit selects learned weights and the second selects the first and second AdamW moments together. A 1 takes that component from the sustained trajectory and a 0 from the transient trajectory. Compare the swaps 10 and 01 with intact entries 00 and 11 under the same later batches.

| Screen | Early pair supporting weights | Late pair supporting weights | Required per pair | Result across pairs |
| --- | ---: | ---: | ---: | --- |
| Window-end response, secondary | 2/4 | 1/4 | 3/4 | Unresolved |
| Mean late response S, primary | 2/8 | 5/8 | 6/8 | Unresolved |
| Behavior at both late ages | 6/8 | 8/8 | 6/8 | Weights |

**No matched setting qualified for optimizer dominance on any screen.** Overall attribution required agreement between primary response and behavior. The directional advantage of weights does not satisfy the stronger reciprocal criterion by itself.

On the response screen, use the intact gap S11 − S00. To support weights, adding them alone must recover ≥70% of that gap and removing them alone must erase ≥70%. Reverse the roles to test moments. All 16 late gaps exceeded the 0.50 minimum. One late-pair window gap was below the floor and stayed in the denominator.

The behavioral screen requires 00 and 01 to fail and 10 and 11 to pass for a weight result. Two early settings broke this pattern. On 001 even 11 missed the endpoint with 29 groups, while 10 passed with 49. On 011 both swaps passed, including 01 with 57 → 35 groups. The separate 16/16 and 1/16 totals count the two hybrids alone.

## Why the measures differed

**Early pair.** Weight transfer recovered ≥70% of the late gap in all eight settings. Weight removal erased that much in only two. Switching to sustained moments raised mean late S by 1.492 with transient weights and changed it by −0.064 with sustained weights. For instance, on 010, moments alone raised S from 2.590 to 4.403, slightly above the intact sustained 4.374. That swap solved 40 → 34 groups, missing the behavioral criterion by one at the endpoint. Weights alone solved 47 → 72.

**Late pair.** Weight removal met the cutoff eight times, recovery five times. With all later batches from the sustained stream (111), weight transfer moved S only from 3.901 to 3.923 against an intact sustained 4.832. Even so, those weights solved 46 → 50 groups with alignment above 84% at both checkpoints. Transferring moments alone yielded 18 → 17. The two tests measure different capabilities. S holds the input evidence, prefix and projection fixed. Behavior also depends on the model's own writing, alignment and full-vocabulary predictions.

**Descriptive cross-check.** The weight swap exceeded the moment swap on mean late S in all 16 settings. At each of the 32 matched late observations it also solved more groups (by 7 to 87), aligned better and responded more strongly to its own evidence. These comparisons help interpret the thresholded outcomes and leave the frozen decision unchanged.

### Mean effects in S units

Each main effect averages the change from switching one source across both levels of the other, then across identical suffix settings. The interaction is S11 − S10 − S01 + S00. Late S averages updates 2,208 and 2,304.

| Pair | Time | Weights | Moments | Interaction |
| --- | --- | ---: | ---: | ---: |
| Early | Window end | +2.681 | +0.470 | −0.879 |
| Early | Late | +2.134 | +0.714 | −1.555 |
| Late | Window end | +0.804 | +0.150 | +0.175 |
| Late | Late | +1.022 | +0.126 | +0.305 |

### Behavior and endpoint controls

Each row averages eight continuations. Pass counts require both late ages. Columns after passes refer to update 2,304. Reversed negates the corrected scalar. Reassigned changes cue assignments. All group counts are out of 300.

| Pair | WM | Late S | Passes | Corrected groups | Alignment | Own D | Reversed | Reassigned | Native |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 00 | 1.855 | 0/8 | 19.625 | 58.8% | 0.90 | 4.000 | 10.625 | 0.500 |
| Early | 01 | 3.346 | 1/8 | 28.750 | 73.0% | 2.58 | 0.625 | 20.250 | 0.875 |
| Early | 10 | 4.766 | 8/8 | 63.125 | 91.1% | 4.75 | 0 | 51.250 | 3.875 |
| Early | 11 | 4.703 | 7/8 | 48.875 | 90.3% | 4.48 | 0 | 40.875 | 3.375 |
| Late | 00 | 3.680 | 0/8 | 30.125 | 72.5% | 2.64 | 3.875 | 26.625 | 1.375 |
| Late | 01 | 3.653 | 0/8 | 24.875 | 70.0% | 2.37 | 6.875 | 19.375 | 2.250 |
| Late | 10 | 4.550 | 8/8 | 73.500 | 89.6% | 4.55 | 0 | 56.625 | 4.875 |
| Late | 11 | 4.828 | 8/8 | 79.750 | 91.7% | 4.94 | 0 | 65.500 | 5.750 |

## Next decision

Prioritize a prospective training intervention aimed at producing the useful weights reliably. Test it against unchanged training on fresh trajectories at equal token budgets, retaining ordinary attention as a separate outcome. Keep the normal optimizer in both arms. Replacing its history alone rarely transferred sustained behavior. This experiment isolates what was carried at entry and leaves open how AdamW helped create those weights in the first place. The 64 paths share prefixes, entries and later batches. They cannot estimate a success rate across independent seeds.

## What changed at the fork?

This is a 3M developmental experiment. The reader (1701) and initial seed (6301) are common. All trajectories used the 672 history through update 1,152. The early pair then used streams 680903 and 680907 through 1,728. The late pair used 680902 and 680901 through 1,920. The first stream in each pair had shown transient behavior, the second sustained behavior.

The [runner](../dev_slm_liquid/v68k_train.py) checked the common state, reconstructed each entry and crossed the weights with both AdamW histories. Each exchange transferred the first and second moments of every trained tensor together. Clocks, parameter groups, random state and non-Core tensors matched. No moment was zeroed. The new gradients and later optimizer state evolved normally after each exchange.

The five bits in each record are **W** for weights, **M** for moments, **N** for new games, **R** for reviews and **F** for follow-up. Each bit selects transient (0) or sustained (1) provenance. N and R operate for 192 updates. F selects all remaining batches. For each NRF setting all four models saw identical subsequent batches. For example, 10000 keeps the sustained weights and takes the transient optimizer history and all subsequent experience from the transient stream.

The [evaluator](../dev_slm_liquid/v68k_eval.py) used the same 2,400 held questions and fixed reference as [v6.8J](BI_LIQUID_V68J.md). S measures the signed response to a common evidence signal, holding the scalar, prefix and projection fixed while using the current question features and recurrence. The behavioral check uses each model's own evidence signal with the three matching locations supplied. At each of 2,208 and 2,304 the model must solve at least 35 of 300 complete groups of eight, have at least 80% write–response alignment and show positive signed response (own D). Native attention must find the evidence unaided.

## Verification and reproduction

Causal next-token training used 4,349,952 targets per trajectory. Sharing identical prefixes and windows required 28,416 actual updates, or 53,649,408 targets. All 32 W=M controls matched J on the archived 96-update loss blocks, fingerprints, segment-end states and evaluated observations. The replay card covers 100 segments and 284 training snapshots. The scorecard covers 196 observations including 64 endpoints, with additional reassigned-cue scores at each endpoint. The fixed reference reproduced S = 3.7678862. No paths were replaced.

Use the local v6.8J inputs and a fresh output directory. The archived cards, tests and [decision code](../dev_slm_liquid/v68k_rules.py) are sufficient to recompute the decisions on CPU. Model checkpoints stay local.

```powershell
$env:OMP_NUM_THREADS = '1'
$probe = 'G:\dev-slm-v68g\checkpoints\v68g\672\680704'
$out = 'checkpoints/v68k-repeat'
python -u -m dev_slm_liquid.v68k_train $tokenizer $root $wheels $rescue $replay $out
python -u -m dev_slm_liquid.v68k_eval $tokenizer $root $rescue $cache $probe $out "$out/results.json"
python -m pytest -q tests/test_liquid_v68k_train.py tests/test_liquid_v68k.py tests/test_liquid_v68k_archive.py
```
