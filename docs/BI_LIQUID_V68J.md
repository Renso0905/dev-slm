# Bi-Liquid BACA v6.8J — What sustained question–recurrence coordination?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen design](https://github.com/Renso0905/dev-slm/blob/4418144ef28e9e492cbb0b214e8561453b11a843/docs/BI_LIQUID_V68J_PLAN.md) · [Batch manifest](../reports/bi_liquid_v68j_plan.json) · [Replay checks](../reports/bi_liquid_v68j_replay.json) · [Scores and contrasts](../reports/bi_liquid_v68j.json)

**The state entering the replay window was the only factor with a consistent advantage in both pairs, at window end and late.** Starting from the sustained trajectory’s state, 15 of 16 paths passed both late checkpoints. Starting from the transient trajectory’s state, 0 of 16 did. These are controlled branches of two selected comparisons. They share initialization 6301, frozen reader 1701 and the same 672 history through update 1,152.

The clearest test exchanged **all** subsequent batches. Keeping the sustained entry and continuing exclusively with transient-source experience still produced 51 → 52 groups in the early pair and 70 → 72 in the late pair. The reverse exchange produced 15 → 19 and 38 → 28 groups, respectively. Only the first direction passed both late checkpoints in both pairs.

**Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.** Even the 15 late-passing paths needed supplied evidence locations to solve many groups. Across those paths ordinary attention solved at most 11 of 300 groups at the endpoint.

![Matched early and late replays with fixed-read scores and behavioral outcomes](BI_LIQUID_V68J.svg)

## Design and interpretation

We selected the two [v6.8I](BI_LIQUID_V68I.md) sustained 672 runs with observable onsets after baseline. We paired each with a transient run that first crossed 35 groups one checkpoint later. Each pair had a 192-update window covering both first crossings.

| Pair | Transient (0) | Sustained (1) | Entry | Window | Follow-up |
|---|---:|---:|---:|---:|---:|
| Early | 680903 | 680907 | 1,728 | 1,729–1,920 | 1,921–2,304 |
| Late | 680902 | 680901 | 1,920 | 1,921–2,112 | 2,113–2,304 |

Each path has four source bits in order. **P** selects the training sequence from 1,153 to entry, including its effects on model weights and AdamW state. **N** selects the 128 new-game batches in the window. **R** selects the 64 old-game review batches. **F** selects the entire follow-up. All arms preserve order, absolute indices and review cadence. For example, 1000 is the sustained entry followed entirely by transient-source experience. The unchanged controls are 0000 and 1111.

**S measures the receiver on identical evidence.** Hold the corrected scalar, prefix outputs and projection fixed to a successful separate v6.8G reference (672 on 680704 at 2,304). Supply the replay’s question features and recurrent block. S is the mean half-change in correct-minus-opposite logit margin when the scalar replaces its negation. The reference reproduced its original 3.7678862 response. **Own D** uses the replay model’s own write and receiver with the three matching locations supplied.

**J measures interaction.** With entry (0) and current (1) question features and recurrence, J = S11 − S10 − S01 + S00. Positive J means that changing them together exceeded the sum of isolated changes under the fixed background. This is distinct from a large absolute S.

## Where did the advantage arise?

- **Early pair.** At entry the sustained state already scored 3.19 versus 0.28. The 2.91 gap accounted for most of the 3.15 window-end difference. New-game batches from the sustained source actually reduced mean S by 0.61 in this window. With transient review fixed, those batches reduced S from 2.32 to 0.89 on the transient entry but raised it from 4.91 to 5.23 on the sustained entry.
- **Late pair.** The advantage started at only 0.35 (1.09 versus 0.74). It grew by 0.60 during the window, reaching 0.95. In this pair the entering state changed how strongly the model benefited from the same later experiences.
- **Coordination.** All 16 distinct window-end states had positive J. The sustained entry’s mean J was lower in the early pair (0.15 versus 0.31) and higher in the late pair (0.85 versus 0.34). The consistent finding concerns functional response on common evidence. There was no uniform increase in interaction magnitude from entry.
- **Follow-up.** Changing only F from 0 to 1 produced no late pass rescues, one loss and 15 unchanged classifications. The early 100 branch went from 51 → 52 to 48 → 29 groups. The latter endpoint retained 86.8% alignment and positive D but missed the group threshold. Reversing F reverses the single loss. Review was present in every arm, so its general value cannot be inferred from the review-source contrasts.

## Matched effects

Each contrast switches one source from 0 to 1 while holding all other sources fixed. The primary screen requires a mean ΔS of at least 0.50 and strictly positive changes in at least 75% of settings **in each pair**, or the symmetric negative rule. Direction below describes the individual pair. Only entry qualified across pairs. The two stages use window-end S and mean S at 2,208 and 2,304 respectively. ΔS gain subtracts the entry difference. ΔJ and Δ own D are secondary. All 88 individual contrasts are in the scorecard.

| Pair | Age | Factor | ΔS | + / tie / − | ΔS gain | ΔJ | Δ own D | Direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | window | entry | +3.150 | 4 / 0 / 0 | +0.240 | -0.159 | +3.565 | Positive |
| early | window | new | -0.609 | 1 / 0 / 3 | -0.609 | -0.105 | -1.015 | Negative |
| early | window | review | -0.211 | 1 / 0 / 3 | -0.211 | -0.070 | -0.221 | Mixed or small |
| early | late | entry | +2.848 | 8 / 0 / 0 | -0.062 | -0.313 | +3.534 | Positive |
| early | late | new | -0.652 | 4 / 0 / 4 | -0.652 | -0.164 | -0.702 | Mixed or small |
| early | late | review | -0.243 | 1 / 0 / 7 | -0.243 | -0.082 | -0.140 | Mixed or small |
| early | late | follow | -0.043 | 2 / 0 / 6 | -0.043 | +0.015 | -0.036 | Mixed or small |
| late | window | entry | +0.953 | 4 / 0 / 0 | +0.602 | +0.512 | +1.526 | Positive |
| late | window | new | -0.179 | 2 / 0 / 2 | -0.179 | -0.035 | -0.506 | Mixed or small |
| late | window | review | +0.169 | 3 / 0 / 1 | +0.169 | +0.045 | +0.072 | Mixed or small |
| late | late | entry | +1.148 | 8 / 0 / 0 | +0.797 | +0.629 | +2.222 | Positive |
| late | late | new | -0.148 | 3 / 0 / 5 | -0.148 | -0.121 | -0.210 | Mixed or small |
| late | late | review | +0.067 | 5 / 0 / 3 | +0.067 | +0.017 | -0.124 | Mixed or small |
| late | late | follow | +0.057 | 5 / 0 / 3 | +0.057 | +0.088 | +0.023 | Mixed or small |

## Which paths sustained the behavior?

At a checkpoint, require at least 35 complete groups, at least 80% write–response alignment and positive own D. Each group requires eight correct full-vocabulary greedy answers. Apply the rule once at window end and independently at both late checkpoints. Retained means both screens passed. Lost means only the window-end screen passed. Absent means neither screen passed. No path gained a pass after failing at window end.

The two F branches start from identical weights, optimizer and random states. Group arrows show 2,208 → 2,304. PNR is the first three source bits.

| Pair | PNR | S entry → end | End groups / align | Late S F0 / F1 | F0 groups | F1 groups | F0 outcome | F1 outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | 000 | 0.28 → 2.32 | 53 / 70.6% | 2.80 / 2.77 | 41 → 28 | 43 → 35 | absent | absent |
| early | 001 | 0.28 → 2.28 | 53 / 69.5% | 2.59 / 2.60 | 32 → 20 | 27 → 25 | absent | absent |
| early | 010 | 0.28 → 0.89 | 20 / 53.2% | 1.05 / 0.98 | 18 → 13 | 11 → 10 | absent | absent |
| early | 011 | 0.28 → 1.14 | 18 / 54.6% | 1.18 / 0.86 | 9 → 7 | 15 → 19 | absent | absent |
| early | 100 | 3.19 → 4.91 | 80 / 92.2% | 4.80 / 4.55 | 51 → 52 | 48 → 29 | retained | lost |
| early | 101 | 3.19 → 4.64 | 71 / 91.5% | 4.37 / 4.35 | 36 → 46 | 42 → 41 | retained | retained |
| early | 110 | 3.19 → 5.23 | 86 / 93.3% | 5.16 / 5.09 | 87 → 51 | 76 → 62 | retained | retained |
| early | 111 | 3.19 → 4.45 | 53 / 89.7% | 4.44 / 4.86 | 42 → 44 | 70 → 66 | retained | retained |
| late | 000 | 0.74 → 3.33 | 37 / 80.3% | 3.69 / 3.84 | 49 → 26 | 34 → 26 | lost | lost |
| late | 001 | 0.74 → 3.62 | 37 / 78.2% | 3.99 / 3.54 | 54 → 37 | 24 → 19 | absent | absent |
| late | 010 | 0.74 → 2.99 | 26 / 73.3% | 3.34 / 3.45 | 21 → 45 | 34 → 30 | absent | absent |
| late | 011 | 0.74 → 3.63 | 40 / 74.1% | 3.69 / 3.90 | 30 → 30 | 38 → 28 | absent | absent |
| late | 100 | 1.09 → 4.40 | 62 / 90.0% | 4.65 / 5.18 | 70 → 72 | 99 → 87 | retained | retained |
| late | 101 | 1.09 → 4.48 | 69 / 90.5% | 5.00 / 4.73 | 101 → 91 | 67 → 83 | retained | retained |
| late | 110 | 1.09 → 4.41 | 67 / 89.0% | 4.83 / 4.78 | 92 → 66 | 69 → 82 | retained | retained |
| late | 111 | 1.09 → 4.08 | 52 / 88.1% | 4.61 / 4.83 | 75 → 71 | 92 → 86 | retained | retained |

## Reciprocal receiver check

Compare entry with window end. Each pair of values uses the entry / window-end read, held fixed. Gain is the change in D from replacing the whole receiver. Recovery measures the share gained by adding the new components to the entry receiver. Removal measures the share lost by restoring the earlier components in the later receiver. Both reads and directions must pass. Ratios are unclipped.

**Question features and recurrence together met the 90% criterion in 15/15 informative intervals. Recurrence alone met its 70% criterion in 4/15.** Early 010 had a gain below 0.1 with one read, so its ratios are undefined under the plan. The joint result also held for paths without a late behavioral pass. Explaining a change in receiver response does not guarantee a sufficient change, write alignment or persistence.

| Pair | PNR | Gains | Joint recovery | Joint removal | Joint | Rec. recovery | Rec. removal | Rec. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | 000 | 0.88 / 1.92 | 94.7% / 95.4% | 98.7% / 98.9% | Pass | 57.8% / 60.3% | 84.8% / 85.3% | Fail |
| early | 001 | 0.84 / 1.85 | 94.3% / 95.2% | 98.4% / 98.5% | Pass | 60.2% / 61.4% | 85.4% / 84.7% | Fail |
| early | 010 | 0.25 / 0.08 | — | — | — | — | — | — |
| early | 011 | 0.35 / 0.26 | 96.6% / 96.6% | 100.0% / 99.3% | Pass | 52.1% / 31.1% | 77.7% / 68.6% | Fail |
| early | 100 | 1.55 / 1.78 | 96.5% / 96.2% | 97.9% / 97.6% | Pass | 68.4% / 67.3% | 81.3% / 80.1% | Fail |
| early | 101 | 1.34 / 1.55 | 94.6% / 94.3% | 96.3% / 95.9% | Pass | 78.4% / 78.3% | 84.0% / 83.4% | Pass |
| early | 110 | 1.81 / 2.03 | 95.5% / 95.5% | 97.2% / 97.1% | Pass | 59.0% / 56.7% | 70.3% / 67.8% | Fail |
| early | 111 | 1.16 / 1.28 | 93.1% / 92.9% | 95.3% / 95.2% | Pass | 81.9% / 79.4% | 89.1% / 88.3% | Pass |
| late | 000 | 0.55 / 2.47 | 96.7% / 96.3% | 99.3% / 98.5% | Pass | 72.5% / 72.0% | 90.8% / 86.1% | Pass |
| late | 001 | 0.66 / 2.64 | 95.7% / 95.4% | 98.8% / 98.2% | Pass | 68.3% / 68.8% | 87.7% / 85.3% | Fail |
| late | 010 | 0.53 / 1.81 | 96.8% / 96.2% | 99.3% / 98.3% | Pass | 76.0% / 77.0% | 90.7% / 87.7% | Pass |
| late | 011 | 0.64 / 2.29 | 97.0% / 96.6% | 100.2% / 99.1% | Pass | 63.0% / 66.2% | 87.4% / 84.1% | Fail |
| late | 100 | 2.49 / 3.53 | 95.2% / 95.3% | 98.3% / 98.2% | Pass | 53.2% / 53.8% | 80.5% / 79.0% | Fail |
| late | 101 | 2.53 / 3.50 | 95.8% / 95.8% | 98.6% / 98.4% | Pass | 49.8% / 49.5% | 78.9% / 76.7% | Fail |
| late | 110 | 2.49 / 3.32 | 95.2% / 95.1% | 98.2% / 98.1% | Pass | 51.8% / 52.0% | 83.7% / 82.1% | Fail |
| late | 111 | 2.24 / 3.04 | 95.0% / 95.0% | 98.3% / 98.1% | Pass | 57.6% / 57.5% | 84.5% / 82.1% | Fail |

## Endpoint controls

At 2,304, reversed negates the model’s corrected scalar. Reassigned changes cue assignments with the same grammar and targets. Native uses ordinary attention. All group scores are out of 300.

| Pair | PNRF | S | J | Groups | Alignment | Own D | Reversed | Reassigned | Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| early | 0000 | 2.49 | +0.460 | 28 | 65.5% | 1.74 | 1 | 10 | 1 |
| early | 0001 | 2.76 | +0.683 | 35 | 68.6% | 2.06 | 4 | 23 | 0 |
| early | 0010 | 2.52 | +0.485 | 20 | 65.1% | 1.72 | 4 | 7 | 0 |
| early | 0011 | 2.41 | +0.374 | 25 | 66.2% | 1.65 | 4 | 8 | 3 |
| early | 0100 | 0.93 | +0.061 | 13 | 50.7% | -0.02 | 2 | 9 | 0 |
| early | 0101 | 0.91 | +0.100 | 10 | 51.1% | -0.04 | 5 | 11 | 0 |
| early | 0110 | 1.14 | +0.255 | 7 | 51.0% | 0.03 | 3 | 4 | 0 |
| early | 0111 | 0.86 | -0.007 | 19 | 52.0% | 0.03 | 9 | 13 | 0 |
| early | 1000 | 4.78 | -0.024 | 52 | 89.8% | 4.51 | 0 | 41 | 3 |
| early | 1001 | 4.20 | -0.138 | 29 | 86.8% | 3.79 | 0 | 25 | 4 |
| early | 1010 | 4.69 | -0.050 | 46 | 89.2% | 4.47 | 0 | 43 | 2 |
| early | 1011 | 4.33 | -0.001 | 41 | 90.0% | 4.36 | 0 | 41 | 3 |
| early | 1100 | 4.90 | +0.178 | 51 | 91.4% | 4.58 | 0 | 34 | 4 |
| early | 1101 | 5.02 | +0.108 | 62 | 92.8% | 4.95 | 0 | 54 | 7 |
| early | 1110 | 4.49 | -0.025 | 44 | 90.3% | 4.41 | 0 | 33 | 0 |
| early | 1111 | 4.80 | +0.136 | 66 | 92.0% | 4.80 | 0 | 56 | 4 |
| late | 0000 | 3.47 | +0.397 | 26 | 74.0% | 2.62 | 2 | 25 | 1 |
| late | 0001 | 3.98 | +0.710 | 26 | 71.2% | 2.58 | 4 | 30 | 4 |
| late | 0010 | 3.87 | +0.591 | 37 | 75.3% | 3.03 | 6 | 25 | 1 |
| late | 0011 | 3.60 | +0.490 | 19 | 72.9% | 2.58 | 4 | 20 | 0 |
| late | 0100 | 3.69 | +0.438 | 45 | 77.7% | 3.20 | 1 | 37 | 2 |
| late | 0101 | 3.52 | +0.443 | 30 | 70.1% | 2.40 | 6 | 34 | 1 |
| late | 0110 | 3.72 | +0.403 | 30 | 69.3% | 2.20 | 4 | 20 | 1 |
| late | 0111 | 3.87 | +0.553 | 28 | 69.1% | 2.54 | 4 | 22 | 1 |
| late | 1000 | 4.74 | +1.071 | 72 | 90.6% | 4.88 | 0 | 56 | 8 |
| late | 1001 | 5.36 | +1.519 | 87 | 93.0% | 5.28 | 0 | 72 | 11 |
| late | 1010 | 4.98 | +1.187 | 91 | 91.6% | 4.91 | 0 | 72 | 6 |
| late | 1011 | 5.03 | +1.275 | 83 | 93.1% | 5.07 | 0 | 67 | 8 |
| late | 1100 | 4.65 | +1.044 | 66 | 90.4% | 4.76 | 0 | 55 | 1 |
| late | 1101 | 4.95 | +1.232 | 82 | 92.7% | 5.07 | 0 | 59 | 3 |
| late | 1110 | 4.63 | +1.061 | 71 | 89.8% | 4.62 | 0 | 64 | 1 |
| late | 1111 | 4.87 | +1.166 | 86 | 92.2% | 4.90 | 0 | 79 | 8 |

## Scope and reproduction

The [replay runner](../dev_slm_liquid/v68j_train.py) trained only on causal next-token prediction. Each trajectory used 4,349,952 targets. Sharing identical prefixes and window-end states required 16,128 actual updates or 30,449,664 targets. No branches were replaced. The audit verified 32 planned batch paths, 52 branch segments, 156 snapshots and the four intact controls against archived losses and fingerprints every 96 updates.

The [frozen evaluator](../dev_slm_liquid/v68j_eval.py) checked the hashed 2,400 questions, labels and reassignment, four passes and gain 0.625. It scored 100 distinct observations, 32 reassigned endpoints and 16 reciprocal tests. Shared entry and window observations appear once per distinct state. The scorecard stores all four fixed-read terms, own responses, detailed contrasts and [decisions](../dev_slm_liquid/v68j_rules.py). The replay card contains optimizer and checkpoint fingerprints. The weights remain local.

These controls locate the advantage in the state established before the selected windows. They do not separate the effects of earlier batches, model weights and optimizer moments, or identify the earliest causal update. The two pairs, reused grammar and single fixed reference limit generalization. A follow-up could exchange shorter blocks between 1,153 and the two entry ages with identical downstream batches.

Use the same local inputs as v6.8I, with the v6.8G reference directory and a fresh output path.

```powershell
$env:OMP_NUM_THREADS = '1'
$probe = 'G:\dev-slm-v68g\checkpoints\v68g\672\680704'
$out = 'checkpoints/v68j-repeat'
python -u -m dev_slm_liquid.v68j_train $tokenizer $root $wheels $rescue $replay $out
python -u -m dev_slm_liquid.v68j_eval $tokenizer $root $rescue $cache $probe $out "$out/results.json"
python -m pytest -q tests/test_liquid_v68j_train.py tests/test_liquid_v68j.py
```
