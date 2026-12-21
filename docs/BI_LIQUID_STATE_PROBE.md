# Bi-Liquid BACA · What the 2M liquid state changes

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Scorecard](../reports/bi_liquid_state_probe.json) · [Probe](../dev_slm_liquid/state_probe.py) · [Tests](../tests/test_liquid_state_probe.py)

**The strongest explanation is a shortcut in the fixed curriculum.** The branch supplies a large, nearly constant signal when the goal begins. It helps predict the goal wording. Very little of that signal varies with the button that worked. More persistent injection repeats much the same information.

## Controlled comparison

The previous pilot discarded its weights. This run replayed the selected unrotated U parent from seed 1701 for 320 updates, then the same 48 switch updates for U, BLC, BACA v2 and BACA with persistent depth conditioning. The script verifies stream digests and target budgets against the previous scorecard. GPU training varied slightly between runs. All diagnostics used frozen parameters with before/after fingerprint checks. No layer, routing threshold, learning rule, or existing checkpoint changed.

Each split has 96 pairs covering four device nouns and all 24 ordered triples of distinct colors. Probe fitting and evaluation use separate nouns. Each pair starts with the same two buttons in the same order. Only the success and failure outcomes are exchanged. The twins have separate banks with the same slot assignment and identical intervening evidence. During renewal their six-event prompts are identical. The working button on B is fixed within each pair. U has no liquid state, so it supplies the no-state control.

## What survives

A ridge classifier trained only on frozen states predicts the correct color. The two-choice score restricts its four color scores to the two buttons presented. A second classifier predicts whether the first or second observation succeeded. These are offline measurements. No labels or probe predictions enter the language model.

| Observations since the two A demonstrations | BLC two-choice | BACA two-choice | Persistent two-choice | BACA success position |
| --- | ---: | ---: | ---: | ---: |
| 0 | 53.1% | 56.8% | 55.7% | 86.5% |
| 1 | 50.0% | 59.4% | 55.7% | 99.0% |
| 4 | 51.6% | 55.7% | 57.3% | 90.6% |
| 8 | 51.6% | 58.3% | 56.8% | 80.7% |
| 16 | 50.5% | 50.0% | 50.0% | 60.9% |
| 32 | 50.0% | 49.5% | 50.5% | 51.0% |
| Return after 9 A valve events and 7–10 B events | 50.0% | 50.0% | 49.5% | 54.2% |

A fresh probe is fit at each lag with the same regularization. Scores can fluctuate. Immediately after A, BACA's unrestricted four-color accuracy is 33.9% with the linear probe and 43.8% with quadratic features, against 25% chance. On return those scores are 21.9% and 29.2%. These tests show weak recoverability across devices. They cannot exclude a different nonlinear encoding.

The root mean square (RMS) distance between BACA states with opposite rules fell from 0.000650 after the two demonstrations to 0.0000322 after nine A valve events. That is a 20-fold drop **before switching to B**. After the split the stored A vector was unchanged in all 192 histories. A's explicit count tables still identified the working button in every history. The reader receives the neural state. It has no direct access to those tables.

Both BACA designs switched in 192/192 histories but restored A on 120/192 returns. There were 72 ambiguous reads. The [bank](../dev_slm_liquid/contexts.py) favors the active slot by 0.10 and requires a winning gap of 0.15. Forcing the saved pre-split A state in place of the routed state still gave zero choice flips. Improving routing alone would leave the earlier information loss unresolved.

## What reaches the Core

| Arm | Residual RMS / first Core input RMS | Energy in mean residual | Mean absolute change in button margin | Flipped choices |
| --- | ---: | ---: | ---: | ---: |
| U | No cell | — | 0 | 0/96 |
| BLC | 65.1% | >99.99% | 0.00000603 | 0/96 |
| BACA v2 | 49.2% | 99.87% | 0.00000355 | 0/96 |
| Persistent BACA | 43.7% | 99.87% | 0.00000444 | 0/96 |

The denominator is the RMS of normalized Prelude output plus loop identity before adding memory, at the last register. Mean energy is the squared norm of the mean projected state divided by the mean squared norm. At return, BACA's total projected RMS was 0.4801. Exchanging the working button changed it by just 0.00000374 RMS.

The FP32 margin is the difference of the two single-token logits, equivalently the log probability ratio. Its mean absolute magnitude was 1.407 for BACA. Removing the state changed the highest-scoring token on 32/192 prompts. Changing only A's rule changed it on 0/96 pairs. Even substituting the state immediately after the demonstrations yielded only a 0.0000278 mean absolute margin change and zero flips.

The original 16 cue-only A/B swaps were also repeated through the CUDA reader, including newline scoring. BACA returned valid buttons on both sides of 10/16 swaps. None of those ten pairs changed choice. Ranked choices remained unchanged in all 16. The average absolute change in full-answer score margin was 0.0625. Those swaps also change the panel and intervening experience, so they are less specific to the button rule than the paired test.


## A constant state reproduces the goal cue

In [state_view](../dev_slm_liquid/curriculum.py), the complete journal state turns on at the start of the goal line to keep future evidence out of earlier predictions. This also marks a predictable wording change. After the device name and comma, an ordinary reading continues with “I press” and a goal continues with “to light the indicator I press”. Both are scored. The 48 switch updates contain only 96 hidden-A button targets among 43,584 next-token targets.

The table reports BACA's mean next-token probabilities at the final ordinary reading and at the goal, plus the negative log likelihood of the correct button in nats. The constant is one mean return state computed on the separate probe-fitting partition. The opposite state comes from the other outcome in each matched pair.

| Intervention | P(to) during ordinary reading | P(to) during goal | Button loss |
| --- | ---: | ---: | ---: |
| No state | 0.033% | 0.048% | 1.159069 |
| Actual state from goal onset | 0.033% | 99.579% | 1.156875 |
| Opposite rule from goal onset | 0.033% | 99.579% | 1.156875 |
| Constant from goal onset | 0.033% | 99.592% | 1.156356 |
| Same constant throughout | 99.610% | 99.692% | 1.173796 |

Even at an ordinary reading where “I” is correct, turning the constant on makes “to” overwhelmingly likely. This is direct evidence that the branch can control the wording independent of the rule. The session also broadcasts a state across the whole prompt. Masking it to the goal at test time alone did not restore choice sensitivity. BLC and persistent BACA showed the same shortcut.

## Where the signal shrinks

On the first A observation, changing only the outcome produced an RMS difference equal to 22.5% of the pooled feature RMS, 9.6% after the input projection and 0.65% in the updated state. The absolute candidate after tanh exceeded 0.99 in 96.2% of channels and 90.6% of rate values were clamped. A full seed-matched scratch model gave 4.8% and 0% respectively. This comparison includes both the backbone and the cell, so it cannot assign the change to a single weight matrix. Saturation and intervening writes are plausible contributors to the weak signal.

**Next controlled experiment.** Keep the architecture frozen. Test a curriculum where the same prompt prefix and the same state availability occur for ordinary and goal continuations. Use only completed prior observations at each point. Preserve paired hidden rules and the token budget. Measure the constant-state control, early saturation and button margins again. This run identifies a shortcut but does not show that removing it alone restores recall.

## Reproduction

From the diagnostics checkout, use a new ignored directory for the replay. The first command trains the existing designs from scratch and then runs the probes. Omit `--replay` to reuse the local weights. Exact optimization trajectories can vary on CUDA. The scorecard includes the fingerprint of each measured model.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
& $py -m dev_slm_liquid.state_probe $tok runs/probe-replay --device cuda --replay
& $py -m pytest tests/test_liquid_state_probe.py
```

The trajectory sweep uses CPU FP32 with cached, isolated observation features. The tests check agreement with the training scan. The paired prompt experiments use CUDA FP32 to measure small differences. The original cue-only test uses the normal reader and its CUDA precision. The evidence comes from one replay seed on synthetic data.
