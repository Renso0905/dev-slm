# Phase 1 · Unified 2M controller health

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Curriculum](../dev_slm_liquid/fork_a.py) · [Evaluation](../dev_slm_liquid/fork_a_health.py) · [Scorecard](../reports/fork_a_health.json) · [Previous diagnostic](BI_LIQUID_STATE_PROBE.md)

## Results on the RTX 3080

**The goal wording shortcut disappeared on this test. Phase 1 did not pass.** BACA's state identified the panel and the historical valve regime, but the model still failed to choose between hidden button rules. Keep Fork B off for this comparison.

| 2M arm | Panel, four choices | Valve regime | Button binding, immediate / return | Restored A | Visible / hidden free actions | A return free actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U | — | — | — | — | 192 / 48 | 95 |
| BLC | 74.0% | 84.9% | 58.3% / 52.6% | — | 187 / 46 | 93 |
| BACA | 100% | 96.4% | 54.2% / 50.0% | 160 | 192 / 46 | 88 |
| BACA, persistent depth | 99.5% | 100% | 62.5% / 49.0% | 160 | 192 / 48 | 94 |
| BACA, mean pooling | 93.8% | 84.9% | 55.2% / 51.0% | 94 | 192 / 48 | 86 |

Counts are out of 192 per condition. Button binding is the offline two-choice probe. Free actions use goal wording and the available state. U supplies the no-state control. Chance is 25% for panel identity and 50% for the binary probes. The action decoder has the entire vocabulary available.

- **Syntax.** For BACA the probability of “to” at the last ordinary observation went from 49.285% without state to 49.130% with the same constant state everywhere. The previous run went from 0.033% to 99.610%. Across all liquid arms the new shift was below half a percentage point. About 50% is consistent with balanced continuations after the same comma.
- **Behavior.** BACA reached 192/192 visible choices with and without memory. It produced 92 valid short hidden answers and got 46 right in either condition. On return it got 88/192 right with memory and 89/192 without. Across all arms the two-choice ranking was 50% on both hidden tests. No pair flipped out of 96, including with plain wording. BACA split on 16/16 reversals and 0/16 noise episodes. Free actions were correct on 7/16 reversals and 16/16 noise episodes.
- **Dynamics.** From initialization to step 160, BACA first-write candidate saturation rose from 5.4% to 69.2% and rate clamping from 0% to 61.1%. Previous final values were 96.2% and 90.6%. The shared component still accounted for 99.75% of return residual energy. The mean absolute change in short hidden button margin was 0.0000041 against an average absolute margin of 0.442. Context information recoverable by a separately fitted probe did not translate into causal control of actions.
- **Decision.** Default BACA clears the proposed 90% context and visible-choice thresholds. It misses restoration above 95%, hidden accuracy above 80% and valid flips above 80%. Persistent depth and mean pooling did not resolve this. The next useful test is a fixed pair of available buttons with the correct one controlled only by the hidden regime. This separates learning to use a regime from recalling arbitrary color names.

## How the shortcut was removed

The previous curriculum switched the completed journal state on at the goal line. That change told the model whether to predict “I press” or “to light the indicator I press”. Phase 1 reads a completed history once. That same differentiable state conditions the entire prompt and continuation, as in a session. Four continuations share the read.

| Evidence in the prompt | Plain continuation | Goal continuation |
| --- | --- | --- |
| Two demonstrations | I press blue | to light the indicator I press blue |
| Demonstrations hidden | I press blue | to light the indicator I press blue |

The example assumes blue worked. A paired history reverses the outcomes while holding the button order, slot seed and hidden prompt constant. Each twin gets an independent bank. The two endings are equally frequent for every state. Both are demonstrations of a successful action. No draft, answer or option list enters the journal.

Only the continuation after the shared comma is scored. Earlier observations and the device name are conditioning input. This prevents any later observation from helping predict an earlier target even though the reader has the full state. The four thinking registers precede the button, and no prediction horizon crosses them. The existing NTP, MTP and intermediate supervision paths are unchanged. This is an opt-in experiment. The prior pilot and replay path remain available.

## Comparison

One unrotated seed-1701 U parent trained for 320 updates at initial gain 0.125 and reached 64/64 visible choices. All five arms started with identical parent tensors and fresh optimizers. The liquid cells started from their existing scratch initialization. Each arm received 160 updates at four loops, 145,968 unpadded positions and 16,640 scored next-token targets. Each liquid model also encoded 3,860 observations totaling 80,640 tokens. No external fact retrieval, adaptive lessons, posterior updates or architecture changes were used.

The first 80 updates use short histories. The last 80 retain a short pair and add noise, renewal, reversal or renewal in rotation. Of 320 paired histories, 240 are short, 40 are renewals and 20 each cover noise and reversal. Short histories sample kite and drum more often than lamp and wagon. The longer scenarios are balanced by domain. Evaluation uses separate device nouns.

There are 1,280 hidden button targets, of which 640 use goal wording. That is 7.69% of scored next tokens, or 3.85% counting goal wording alone, versus 0.22% previously. The shorter scored continuation also changes the denominator. The comparison to the old pilot covers several curriculum changes together. Absolute losses are not directly comparable.

## Reading the diagnostics

- **Context identity.** Fit a ridge decoder on frozen training-domain states and evaluate on 192 development histories. All ordered panel pairs occur in both orders. Report four-way panel identity and the two-way choice among the candidate panels. A separate binary probe predicts a valve's prior on/off regime. Polarity is balanced within panel and order. The two most recent device readings are identical across opposite regimes. This distinguishes remembered regime evidence from recognition of a panel word.
- **Button binding.** Use the paired histories from the earlier probe, with separate probe-fitting and evaluation nouns. A four-way decoder predicts the working color. The conditional score restricts the same logits to the two demonstrated buttons. Predicting which press succeeded is a separate task. These probes never feed predictions to the model.
- **Behavior.** Decode two unconstrained greedy tokens in FP32. A valid response must be one of the demonstrated buttons followed by newline. Invalid replies count against accuracy. The short hidden prompt conceals both button names, so unrestricted accuracy and ranking among two options answer different questions. Test both syntax forms with and without the state. For each of 96 identical hidden prompts, count a flip only if both outputs are valid and differ. Also count pairs where both outputs are correct.
- **Restoration.** A separate return test puts nine valve readings on A and seven to ten B events after the two original demonstrations. Only six B observations remain visible. Evaluate the bank's actual selection independently of the decoder. The noise and reversal checks use the original six-record prompts.
- **Dynamics.** On a fixed first-observation set, log the fraction of candidate coordinates with absolute tanh above 0.99, the fraction of rate coordinates at a bound and the relative state change under opposite outcomes. BLC has no rate clamp. Measure the shared energy in the projected state, rule-specific RMS and the change in button logit margin. The old constant-state wording intervention is repeated on the same paired return set as before. Fingerprints are checked around evaluation.

## Reproduce locally

Use a fresh ignored directory. The first command creates the common parent and local snapshots. The third command repeats the matched run with only the existing mean-pooling option after weak binding was observed. That option disables both the recency ramp and cue weighting.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
& $py -m dev_slm_liquid.fork_a $tok runs/phase1 --device cuda --prepare
& $py -m dev_slm_liquid.fork_a_health $tok runs/phase1 --device cuda
& $py -m dev_slm_liquid.fork_a $tok runs/phase1 --device cuda --arms mean
& $py -m dev_slm_liquid.fork_a_health $tok runs/phase1 --device cuda --arms U BACA BLC anchor mean
```

This is a single-seed synthetic pilot. Replaying CUDA training may produce different weights. The scorecard records the measured fingerprints, budgets and stream digests.
