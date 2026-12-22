# Bi-Liquid BACA v6.9 — Can temporary retrieval support produce sustained readiness?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen plan](https://github.com/Renso0905/dev-slm/blob/09cc18241061bcb1d44737777a79846be56bb137/docs/BI_LIQUID_V69_PLAN.md) · [Manifest](../reports/bi_liquid_v69_plan.json) · [Training records](../reports/bi_liquid_v69_replay.json) · [Results](../reports/bi_liquid_v69.json)

**The temporary lookup did not reliably produce sustained readiness.** Two of 12 intervention trajectories passed both late checkpoints, compared with zero of 12 unchanged controls. Both successes also passed at update 2,112. The intervention increased the response to evidence across all three lineages, but most models still failed to solve complete groups. **Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default.**

![Corrected group counts, individual passes and sustained outcomes for each paired trajectory](BI_LIQUID_V69.svg)

## Frozen decision

| Prespecified test | Required | Observed | Verdict |
| --- | --- | --- | --- |
| Overall sustained success | ≥9/12 | 2/12 with lookup training, 0/12 control | Neither qualified |
| Sustained success per reader | ≥2/4 for each reader | 1/4, 0/4, 1/4 with lookup training, 0/4 throughout control | Neither qualified |
| Matched advantage | ≥4 net wins and one-sided exact p ≤ 0.05 | 2 wins, 0 losses, 10 ties, p = 0.25 | Did not qualify |

Both reliability and matched advantage were required. Only two pairs differed in pass status. Under the prespecified fair-sign null, both favoring the intervention has probability 1/4. The observed difference was +16.7 percentage points. Descriptive 95% Wilson intervals were 4.7–44.8% for the intervention and 0–24.2% for control. These intervals treat the runs as independent Bernoulli trials and ignore clustering by reader. The 12 pairs have independent new matcher initializations and play streams conditional on three existing reader and wheel lineages. They do not represent 12 independently trained readers.

## What the intervention taught

[The preceding swaps](BI_LIQUID_V68K.md) showed that sustained behavior usually traveled with learned weights in selected comparisons. Here we tested whether temporary access to previous writes could help new models learn that behavior. At every training position, the added read used earlier occurrences of the two most recent tokens. It averaged the scalar writes immediately following those occurrences, using only tokens already visible. It used the native length scaling and tanh. When no match existed, native attention supplied the full read.

Within each pair both arms shared ordinary training through update 672. The intervention then used 75% lookup and 25% native read through 1,536 where matches existed. The lookup weight fell linearly to zero at 1,920. The final 384 updates used ordinary attention exclusively. **Every evaluation omitted the training lookup**, including those at 1,536. Corrected evaluation separately supplied the three matching demonstration locations. Native evaluation required the model to find the evidence itself.

The behavioral screen required at least 35 of 300 complete corrected groups, at least 80% agreement between the sign of the written evidence and the sign preferred by the receiver, and positive own D at **each** of 2,208 and 2,304. A group requires all eight full-vocabulary greedy answers. D is half the change in the correct-minus-opposite logit margin when the model's own corrected scalar replaces its negative, averaged across 2,400 questions.

| Update | Passes out of 12 | Mean corrected groups | Mean alignment | Mean D |
| --- | ---: | ---: | ---: | ---: |
| 1,536 | 0 / 2 | 0.33 / 26.17 | 48.2% / 77.9% | −0.063 / 2.792 |
| 1,920 | 0 / 3 | 0.58 / 23.08 | 49.4% / 79.7% | 0.023 / 2.624 |
| 2,112 | 0 / 2 | 0.67 / 18.58 | 48.6% / 77.5% | −0.066 / 2.376 |
| 2,208 | 0 / 2 | 0.58 / 17.25 | 49.6% / 77.2% | −0.007 / 2.335 |
| 2,304 | 0 / 2 | 0.67 / 16.00 | 50.2% / 76.2% | 0.024 / 2.193 |

Each cell shows **control / intervention**. The following descriptive observations leave the frozen decision unchanged.

- **Evidence use improved broadly.** Every intervention trajectory had higher alignment and D than its matched control at every listed age. At the endpoint all 12 had positive D, five cleared 80% alignment and only two solved 35 groups. The same two passed the endpoint screen with reassigned cue words.
- **The group gains were concentrated.** At 2,304 the intervention solved 192 groups across 12 runs versus eight for control. Seeds 690106 and 690107 accounted for 164 of 192 (85.4%). The median intervention score was 2.5 groups. Negating the corrected scalar yielded zero groups in every intervention endpoint. Ordinary attention yielded 11 groups total, at most seven in a run.
- **Acquisition and retention both limited success.** Eight trajectories never passed at a recorded age after the split. Two more passed temporarily. Seed 690103 fell from 46 groups at 1,536 to four at 1,920. Seed 690101 fell from 60 at 1,920 to ten at 2,112. Both retained ≥80% alignment and positive D at the endpoint. Timing alone cannot establish that withdrawal caused these losses. Even retaining all four observed passers would have fallen short of nine.

## Individual outcomes

Arrows show corrected groups at 2,208 → 2,304. Remaining columns show the intervention at 2,304. Reassigned uses corrected reads with alternative cue assignments. Native uses ordinary attention on the primary panel.

| Reader | Seed | Control | Intervention | Alignment | D | Reassigned | Native |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1701 | 690101 | 0 → 0 | 10 → 3 | 83.5% | 2.32 | 1 | 0 |
| 1701 | 690104 | 0 → 0 | 12 → 3 | 85.2% | 2.42 | 2 | 0 |
| 1701 | 690107 | 1 → 1 | 90 → 97 | 94.9% | 5.86 | 91 | 7 |
| 1701 | 690110 | 0 → 0 | 2 → 1 | 68.5% | 1.33 | 0 | 0 |
| 1702 | 690102 | 1 → 0 | 3 → 0 | 69.7% | 1.22 | 0 | 0 |
| 1702 | 690105 | 0 → 0 | 2 → 2 | 65.8% | 1.30 | 0 | 0 |
| 1702 | 690108 | 0 → 0 | 0 → 2 | 67.8% | 1.57 | 0 | 0 |
| 1702 | 690111 | 0 → 0 | 1 → 4 | 66.1% | 1.34 | 1 | 1 |
| 1703 | 690103 | 2 → 3 | 17 → 9 | 89.0% | 1.93 | 9 | 0 |
| 1703 | 690106 | 3 → 4 | 68 → 67 | 95.8% | 4.78 | 61 | 3 |
| 1703 | 690109 | 0 → 0 | 2 → 2 | 64.8% | 1.13 | 10 | 0 |
| 1703 | 690112 | 0 → 0 | 0 → 2 | 62.8% | 1.11 | 10 | 0 |

## Next test

Prioritize acquisition. A bounded follow-up could start the same temporary lookup from update one and compare it with the 672 start on fresh matched pairs. Keep the withdrawal date, final unaided interval and total targets fixed. That tests whether earlier and longer exposure helps more trajectories first clear the behavioral threshold and then sustain it. It would not isolate timing from duration. Keep ordinary retrieval separate and do not promote the research model.

## Reproduction and checks

The [runner](../dev_slm_liquid/v69_train.py) validated all pinned starts, complete streams and budgets before training. It used only causal next-token loss, with the same batches, Core-only AdamW, depth, schedule and clipping in both arms. The lookup adds arithmetic without adding parameters or targets. Each arm saw 2,304 × 32 × 59 = 4,349,952 targets. Sharing identical within-pair prefixes required 47,232 actual updates or 89,174,016 targets. No pairs were replaced.

The [evaluator](../dev_slm_liquid/v69_eval.py) verified all 36 training segments and scored 132 observations plus 24 reassigned endpoints after training. The existing reference reproduced 3.7678862. The [decision code](../dev_slm_liquid/v69_rules.py) uses the full paired denominator and excludes ties only from the exact sign test. A separate audit checked all 492 snapshot records and enumerated discordant signs independently. Checkpoints remain local.

Use the same project inputs as v6.8K with a fresh output path.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v69-repeat'
python -u -m dev_slm_liquid.v69_train $tokenizer $root $wheels $out
python -u -m dev_slm_liquid.v69_eval $tokenizer $root $rescue $cache $probe $out "$out/results.json"
python -m pytest -q tests/test_liquid_v69_train.py tests/test_liquid_v69.py tests/test_liquid_v69_archive.py
```
