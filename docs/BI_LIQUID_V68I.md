# Bi-Liquid BACA v6.8I — Which donor components have to move together?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen plan](https://github.com/Renso0905/dev-slm/blob/f25dc9770c242bdb48b95ead2653dddae97b155a/docs/BI_LIQUID_V68I_PLAN.md) · [Manifest](../reports/bi_liquid_v68i_plan.json) · [Scorecard](../reports/bi_liquid_v68i.json) · [Discovery](BI_LIQUID_V68H.md)

**The strict three-component hypothesis did not replicate.** In all three informative streams, the donor’s corrected evidence read, final question features and recurrent block together transferred the response. Only one stream required all three to come from the donor under the prespecified group threshold. The plan required all three streams to reproduce both properties. The unconditional yield was one strict result in eight new streams.

**The joint receiver effect at onset did replicate descriptively.** In all six measurable onset intervals across five streams, swapping question features and recurrence together recovered 94.5–97.3% and removed 96.7–98.3% of the receiver gain under both fixed reads. Recurrence alone met its reciprocal criterion in zero of six. This secondary result concerns the change at the first observed crossing, including transient responses. It cannot establish persistence.

Keep **Bi-Liquid BACA v6.0 — 6M (Balanced)** as default. Corrected reads supply the three matching demonstration locations. The three qualifying 672 donors solved 66–86 corrected groups at the endpoint and only 3–8 with ordinary attention. The mechanism remains largely inaccessible to native retrieval.

![Group ranges by source of the read, question features and recurrence for all three informative streams](BI_LIQUID_V68I.svg)

## Which pairs qualified?

The unit of replication was a fresh continuation stream. Both histories used exactly its last 1,152 batches. At updates 2,208 and 2,304 separately, require ≥35 corrected groups out of 300, ≥80% write–response alignment and positive D. D averages half the change in the correct-minus-opposite logit margin when the corrected scalar replaces its negation. Each group needs eight correct full-vocabulary greedy answers.

An informative pair has one donor passing both checkpoints and a recipient below 35 at both. All donors in the primary analysis were 672. Arrows show counts at 2,208 → 2,304.

| Stream | 960 groups | 672 groups | Status | Donor | Sufficient | Necessary | Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680901 | 14 → 10 | 92 → 86 | informative | 672 | Pass | Fail | Fail |
| 680902 | 55 → 38 | 49 → 26 | intermediate counterpart | 960 | — | — | — |
| 680903 | 0 → 0 | 41 → 28 | neither passes | — | — | — | — |
| 680904 | 0 → 0 | 43 → 27 | neither passes | — | — | — | — |
| 680905 | 0 → 0 | 4 → 5 | neither passes | — | — | — | — |
| 680906 | 0 → 0 | 72 → 70 | informative | 672 | Pass | Pass | Pass |
| 680907 | 2 → 3 | 70 → 66 | informative | 672 | Pass | Fail | Fail |
| 680908 | 5 → 3 | 2 → 2 | neither passes | — | — | — | — |

The 960 run on 680902 was a late passer. Its counterpart reached 49 groups at 2,208 and 26 at 2,304, so the pair was ineligible. Four pairs had no late passer. We evaluated all swaps before summarizing the eight streams, with eligibility determined solely by intact model behavior. The minimum of three informative pairs was reached. The 75% rule rounded up to three required successes.

## Direct transfer between histories

For each pair and age, cross all five sources independently. The four choices of prefix and output projection paired with the donor’s read, question features and recurrence must all meet the late conditions for sufficiency. For necessity the other 28 combinations must all remain below 35 groups. Both conditions must hold at both ages.

“Three together” keeps the recipient prefix and projection. “Reverse” keeps the donor prefix and projection but uses the other three components from the recipient. Each omission replaces just that donor contribution with its recipient counterpart, leaving the recipient prefix and projection fixed. “Best of 28” is the maximum group count outside the four combinations under the sufficiency rule. The final columns count exceptions to the necessity and sufficiency rules.

| Stream | Age | Donor | Recipient | Three together | Reverse | Omit read | Omit question | Omit recurrence | Best of 28 | Extra ≥35 | Failed of 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680901 | 2,208 | 92 | 14 | 90 | 14 | 38 | 59 | 17 | 60 | 8 | 0 |
| 680901 | 2,304 | 86 | 10 | 83 | 10 | 42 | 35 | 14 | 45 | 8 | 0 |
| 680906 | 2,208 | 72 | 0 | 71 | 0 | 0 | 24 | 0 | 24 | 0 | 0 |
| 680906 | 2,304 | 70 | 0 | 68 | 0 | 0 | 16 | 2 | 16 | 0 | 0 |
| 680907 | 2,208 | 70 | 2 | 71 | 2 | 19 | 37 | 3 | 40 | 4 | 0 |
| 680907 | 2,304 | 66 | 3 | 62 | 2 | 20 | 32 | 8 | 33 | 0 | 0 |

- **680901 broke necessity at both ages.** Keeping the 960 question features with the 672 read and recurrence solved 59 → 35 groups, with 82.3% → 82.1% alignment and positive D. This hybrid met even the full behavioral screen. Keeping the 960 read with the other two from 672 also crossed 35, though alignment stayed below 80%. The largest counterexample across all 28 combinations reached 60 groups at 2,208.
- **680906 reproduced the original pattern.** All four combinations passed and none of the other 28 exceeded 24 groups at either age.
- **680907 broke necessity at 2,208 only.** The read and recurrence with recipient question features solved 37 → 32. The best such combination at 2,208 solved 40. A single crossing suffices to break the frozen necessity rule.

Across all six primary stream-age comparisons, combinations retaining the 960 recurrent block never exceeded 24 groups. That observation is descriptive. The separate onset experiment below tests what recurrence can do on its own. A hybrid retaining recipient question features still uses question information. These swaps test the source of a computation. Whether a model can dispense with that computation remains open.

## Earlier-state transfers

In the secondary test the endpoint of each late passer supplied the donor components and the model’s own update 1,152 supplied the remaining components. All four passed sufficiency, only the 960 run on 680902 met necessity. These single-age results have a different recipient and are excluded from the primary decision.

| Stream | History | Fork | Endpoint | Three together | Reverse | Best of 28 | Sufficient | Necessary | Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680901 | 672 | 0 | 86 | 81 | 0 | 43 | Pass | Fail | Fail |
| 680902 | 960 | 0 | 38 | 36 | 0 | 29 | Pass | Pass | Pass |
| 680906 | 672 | 0 | 70 | 64 | 0 | 54 | Pass | Fail | Fail |
| 680907 | 672 | 0 | 66 | 62 | 0 | 43 | Pass | Fail | Fail |

## Receiver change at the first observed crossing

For each first crossing after 1,632, compare that snapshot with the preceding 96-update snapshot. Each pair of values below gives the earlier / later read held fixed. Gains are the change in D from the earlier to the later receiver. Every gain exceeded 0.1. Recovery measures how much of the gain appears after moving the selected components forward into the earlier receiver. Removal measures how much is lost in the reverse swap. Both directions must reach the specified threshold under both reads. The joint threshold was 90%, the recurrence-only threshold 70%.

| Stream | History | First ≥35 | Gains | Joint recovery | Joint removal | Joint | Recurrence recovery | Recurrence removal | Recurrence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680901 | 672 | 2,016 | 2.38 / 3.27 | 94.5% / 94.7% | 97.7% / 97.8% | Pass | 47.9% / 47.0% | 78.4% / 76.4% | Fail |
| 680902 | 960 | 2,016 | 1.60 / 2.96 | 96.0% / 96.4% | 97.8% / 98.1% | Pass | 53.0% / 49.8% | 82.4% / 79.2% | Fail |
| 680902 | 672 | 2,112 | 0.92 / 1.30 | 97.3% / 96.5% | 98.3% / 97.6% | Pass | 69.8% / 68.9% | 83.7% / 82.4% | Fail |
| 680903 | 672 | 1,920 | 1.11 / 1.35 | 94.6% / 94.8% | 96.8% / 96.9% | Pass | 66.5% / 65.9% | 81.8% / 81.4% | Fail |
| 680904 | 672 | 2,112 | 0.34 / 0.34 | 96.6% / 96.3% | 97.0% / 96.7% | Pass | 34.1% / 35.4% | 35.8% / 36.6% | Fail |
| 680907 | 672 | 1,824 | 1.11 / 1.33 | 96.0% / 95.8% | 97.2% / 97.0% | Pass | 70.0% / 67.3% | 69.3% / 66.4% | Fail |

The 672 run on 680906 already solved 101 groups at baseline, so its onset is unknown. Nine runs never crossed. The two intervals on 680902 share one stream. On 680902, 680903 and 680904 the 672 response crossed 35 but later failed the late screen. The strong joint receiver result in these windows is compatible with a subsequent loss of alignment.

## Intact trajectories

History 672 passed late presence on 3/8 streams and sustained strength on 3/8, versus 1/8 and 0/8 for 960. The seven-point means averaged 33.96 and 4.46 groups respectively. None of the late passes first crossed at 2,112 or 2,208. The delayed-onset finding from v6.8F should remain separate from the transfer result.

The mean spans 1,728 through 2,304 every 96 updates. Sustained strength requires mean ≥34.5 and final alignment ≥80% with D > 0. Other metrics below are endpoint measurements. A dash indicates no observed crossing. Reassignment changes cues within the same grammar and targets.

| Stream | History | First ≥35 | Late mean | Sustained | Alignment | D | Corrected | Reversed | Reassigned | Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680901 | 960 | — | 4.00 | Fail | 60.1% | 1.127 | 10 | 1 | 4 | 0 |
| 680901 | 672 | 2,016 | 43.86 | Pass | 92.2% | 4.902 | 86 | 0 | 79 | 8 |
| 680902 | 960 | 2,016 | 29.57 | Fail | 83.0% | 3.466 | 38 | 0 | 30 | 0 |
| 680902 | 672 | 2,112 | 18.57 | Fail | 74.0% | 2.616 | 26 | 2 | 25 | 1 |
| 680903 | 960 | — | 0.00 | Fail | 52.1% | 0.034 | 0 | 0 | 0 | 0 |
| 680903 | 672 | 1,920 | 29.43 | Fail | 65.5% | 1.735 | 28 | 1 | 10 | 1 |
| 680904 | 960 | — | 0.00 | Fail | 49.5% | -0.019 | 0 | 0 | 0 | 0 |
| 680904 | 672 | 2,112 | 29.00 | Fail | 62.7% | 1.678 | 27 | 2 | 23 | 4 |
| 680905 | 960 | — | 0.00 | Fail | 50.6% | -0.014 | 0 | 0 | 0 | 0 |
| 680905 | 672 | — | 4.71 | Fail | 50.3% | 0.158 | 5 | 1 | 2 | 0 |
| 680906 | 960 | — | 0.00 | Fail | 49.2% | -0.006 | 0 | 0 | 0 | 0 |
| 680906 | 672 | 1,632 | 85.29 | Pass | 90.8% | 4.837 | 70 | 0 | 66 | 3 |
| 680907 | 960 | — | 0.71 | Fail | 54.1% | 0.289 | 3 | 1 | 0 | 0 |
| 680907 | 672 | 1,824 | 60.14 | Pass | 92.0% | 4.798 | 66 | 0 | 56 | 4 |
| 680908 | 960 | — | 1.43 | Fail | 61.6% | 0.770 | 3 | 0 | 1 | 1 |
| 680908 | 672 | — | 0.71 | Fail | 61.9% | 0.825 | 2 | 0 | 2 | 0 |

## Read and receiver contrasts for all eight streams

Each of the first four measurement columns gives D / complete groups, with the read source first and receiver second. Interaction is the gain from a 672 receiver instead of 960 with the 672 read minus that gain with the 960 read. The last five columns split the intact D difference over all 120 replacement orders using exact Shapley values. Contributions sum to the observed gap before rounding.

| Stream | Age | 960 + 960 | 672 + 960 | 960 + 672 | 672 + 672 | Interaction | Read | Prefix | Question | Recurrence | Projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 680901 | 2,208 | 0.94 / 14 | 0.60 / 23 | 3.04 / 39 | 4.82 / 92 | +2.12 | +0.680 | +0.007 | +0.718 | +2.433 | +0.046 |
| 680901 | 2,304 | 1.13 / 10 | 1.30 / 22 | 2.85 / 45 | 4.90 / 86 | +1.87 | +1.029 | +0.003 | +0.530 | +2.180 | +0.034 |
| 680902 | 2,208 | 3.89 / 55 | 3.59 / 47 | 3.51 / 61 | 3.09 / 49 | -0.12 | -0.327 | +0.003 | -0.598 | +0.163 | -0.049 |
| 680902 | 2,304 | 3.47 / 38 | 3.00 / 30 | 3.14 / 42 | 2.62 / 26 | -0.06 | -0.453 | -0.002 | -0.613 | +0.272 | -0.052 |
| 680903 | 2,208 | 0.04 / 0 | 0.08 / 0 | 0.81 / 4 | 2.39 / 41 | +1.54 | +0.722 | -0.001 | +0.468 | +1.105 | +0.047 |
| 680903 | 2,304 | 0.03 / 0 | 0.05 / 0 | 0.51 / 0 | 1.74 / 28 | +1.21 | +0.561 | -0.001 | +0.325 | +0.786 | +0.031 |
| 680904 | 2,208 | -0.02 / 0 | 0.01 / 0 | 1.48 / 5 | 2.05 / 43 | +0.54 | +0.229 | -0.002 | +0.321 | +1.465 | +0.051 |
| 680904 | 2,304 | -0.02 / 0 | 0.02 / 0 | 1.63 / 12 | 1.68 / 27 | +0.01 | +0.020 | -0.003 | +0.287 | +1.350 | +0.043 |
| 680905 | 2,208 | -0.00 / 0 | -0.10 / 0 | 0.14 / 0 | 0.03 / 4 | -0.01 | -0.125 | -0.000 | +0.037 | +0.128 | -0.003 |
| 680905 | 2,304 | -0.01 / 0 | -0.08 / 0 | 0.18 / 0 | 0.16 / 5 | +0.04 | -0.054 | +0.000 | +0.040 | +0.186 | -0.000 |
| 680906 | 2,208 | -0.01 / 0 | -0.09 / 0 | 0.65 / 0 | 4.99 / 72 | +4.43 | +1.828 | -0.001 | +1.013 | +2.057 | +0.098 |
| 680906 | 2,304 | -0.01 / 0 | -0.11 / 0 | 0.70 / 0 | 4.84 / 70 | +4.24 | +1.727 | +0.000 | +0.992 | +2.025 | +0.099 |
| 680907 | 2,208 | 0.23 / 2 | -0.05 / 6 | 1.64 / 17 | 4.86 / 70 | +3.51 | +1.348 | -0.004 | +0.758 | +2.445 | +0.081 |
| 680907 | 2,304 | 0.29 / 3 | 0.21 / 9 | 1.87 / 22 | 4.80 / 66 | +3.00 | +1.308 | -0.003 | +0.753 | +2.372 | +0.080 |
| 680908 | 2,208 | 0.91 / 5 | -1.03 / 1 | -0.95 / 0 | 0.79 / 2 | +3.69 | -0.100 | +0.002 | -0.138 | +0.105 | +0.005 |
| 680908 | 2,304 | 0.77 / 3 | -0.83 / 0 | -0.69 / 3 | 0.82 / 2 | +3.11 | -0.064 | +0.002 | -0.064 | +0.173 | +0.008 |

## Verification and reproduction

The [training runner](../dev_slm_liquid/v68i_train.py) used seed 6301 and frozen reader 1701. The 960 history used 6301 through 960 and 680201 to 1,152. The 672 history used 6301 through 672 and 680503 to 1,152. Both replays matched every archived 96-update loss and fingerprint, AdamW moments, counters and RNG states. Eight new suffixes were distinct from each other and 11 earlier tails. The 16 trajectories each used 4,349,952 targets under causal next-token loss. Sharing the two prefix replays required 20,736 actual updates and 39,149,568 targets. No streams were replaced.

The [evaluator](../dev_slm_liquid/v68i_eval.py) scored 128 behavioral observations, 16 reassigned endpoints and two initial fork controls using the hashed panel of 2,400 questions, four passes and input gain 0.625. The 26 comparisons comprise 16 primary pairs, four earlier-state transfers and six onset windows. All 832 combinations appear in the scorecard. Bit order is read, prefix, question, recurrence, projection. For primary pairs 0 is 960 and 1 is 672. For temporal pairs 0 is earlier and 1 is later. We verified intact logits, counts, alignment, D, frozen fingerprints and non-Core weights. A separate audit recomputed the [decisions](../dev_slm_liquid/v68i_rules.py) and enumerated all 3,120 component replacement orders.

These estimates concern independent continuations conditional on the same two prefixes, initialization, reader and grammar. Only three pairs were informative, all in one direction. No controlled training-window intervention was performed. The observations do not identify which batches caused the changes.

Use a fresh output path and the same archive inputs as v6.8G. The first command after setup updates weights. The second performs frozen scoring.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v68i-repeat'
python -u -m dev_slm_liquid.v68i_train $tokenizer $root $wheels $rescue $replay $out
python -u -m dev_slm_liquid.v68i_eval $tokenizer $root $rescue $cache $out "$out/results.json"
python -m pytest -q tests/test_liquid_v68i.py tests/test_liquid_v68i_train.py
```
