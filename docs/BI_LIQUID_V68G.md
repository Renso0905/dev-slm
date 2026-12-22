# Bi-Liquid BACA v6.8G — Does the 672 history reliably produce a delayed evidence response?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen design](BI_LIQUID_V68G_PLAN.md) · [Manifest](../reports/bi_liquid_v68g_plan.json) · [Scorecard](../reports/bi_liquid_v68g.json) · [v6.8F](BI_LIQUID_V68F.md)

**Neither prespecified decision threshold was met.** With seed 6301 and frozen reader 1701, the 672 history passed late presence on **2 of 4** fresh streams. Only **1 of 4** showed the distinctive delayed response. Each decision required at least three streams. Keep **Bi-Liquid BACA v6.0 — 6M (Balanced)** as the default.

The two successful continuations tell different stories.

- **680704 reproduced the delayed response.** The 672 history rose from 8 corrected groups at 2,112 to 69 at 2,208 and 55 at 2,304. Agreement was 88.4% at both late observations. Both comparison histories failed. The late rise left the seven-point mean at 18.86, below the sustained threshold.
- **680702 produced an earlier, shared response.** Both 672 and 960 first crossed 35 groups at 1,920. Both passed the sustained screen. The historical prefix stayed at zero corrected groups.
- **680701 and 680703 never reached 35 groups with 672.** Their maxima were 7 and 0. On 680701, 960 reached 46 groups at 2,208, then dropped to 27 with 76.7% agreement. A single late observation would have missed that reversal.

![Corrected groups, write–response agreement and signed margin response across four matched streams](BI_LIQUID_V68G.svg)

The [plan frozen before training](https://github.com/Renso0905/dev-slm/blob/127d79fbf88ed0eba23910fead7b86983df3b7f3/docs/BI_LIQUID_V68G_PLAN.md) required at least 35 corrected groups, at least 80% write–response agreement and positive D at **each** of 2,208 and 2,304. A distinctive delay also required the first observed crossing of 35 at 2,112 or 2,208 and both comparators failing late presence on that stream. Sustained strength retained the v6.8E rule of a seven-point mean of at least 34.5 with at least 80% final agreement and positive final D.

## Matched results

| History | Late presence | Delayed | Sustained | Seven-point mean /300 |
| --- | ---: | ---: | ---: | ---: |
| Historical | 0/4 | 0/4 | 0/4 | 0.79 |
| 960 | 1/4 | 0/4 | 1/4 | 15.39 |
| 672 | 2/4 | 1/4 | 1/4 | 14.71 |

| Stream | Historical | 960 | 672 | 672 − historical | 672 − 960 | Distinctive delay |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 680701 | 0.00 | 20.71 | 1.29 | +1.29 | −19.43 | No |
| 680702 | 0.00 | 40.86 | 38.71 | +38.71 | −2.14 | No |
| 680703 | 2.29 | 0.00 | 0.00 | −2.29 | Tie | No |
| 680704 | 0.86 | 0.00 | 18.86 | +18.00 | +18.86 | Yes |

Each mean uses the seven observations from 1,728 through 2,304. Differences use the unrounded counts. A win on late presence requires a 672 pass and a comparator failure. Equal outcomes count as ties.

| 672 against | Wins | Ties | Losses | Pass-rate difference |
| --- | ---: | ---: | ---: | ---: |
| Historical | 2 | 2 | 0 | +50 percentage points |
| 960 | 1 | 3 | 0 | +25 percentage points |

## What happened at the two decision checkpoints?

Each arrow runs from update 2,208 to 2,304. The first crossing is the earliest sampled count of at least 35 on the grid starting at 1,632. The final three columns give group counts at 2,304.

| History | Stream | First ≥35 | Corrected | Agreement | D | Late pass | Reversed | Reassigned | Native |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 672 | 680701 | Unobserved | 2 → 0 | 51.1% → 52.9% | 0.053 → 0.154 | No | 1 | 1 | 2 |
| 672 | 680702 | 1,920 | 40 → 42 | 85.5% → 86.8% | 3.869 → 4.049 | Yes | 0 | 34 | 7 |
| 672 | 680703 | Unobserved | 0 → 0 | 50.4% → 50.1% | 0.002 → 0.009 | No | 0 | 0 | 0 |
| 672 | 680704 | 2,208 | 69 → 55 | 88.4% → 88.4% | 3.357 → 3.768 | Yes | 0 | 48 | 4 |
| 960 | 680701 | 2,112 | 46 → 27 | 84.1% → 76.7% | 4.047 → 3.078 | No | 0 | 26 | 0 |
| 960 | 680702 | 1,920 | 55 → 53 | 85.5% → 83.0% | 4.363 → 3.978 | Yes | 0 | 41 | 0 |
| 960 | 680703 | Unobserved | 0 → 0 | 51.0% → 51.2% | 0.007 → 0.034 | No | 0 | 0 | 0 |
| 960 | 680704 | Unobserved | 0 → 0 | 50.7% → 50.8% | 0.009 → -0.006 | No | 0 | 0 | 0 |
| Historical | 680701 | Unobserved | 0 → 0 | 50.8% → 52.7% | -0.014 → 0.009 | No | 0 | 0 | 0 |
| Historical | 680702 | Unobserved | 0 → 0 | 46.2% → 49.0% | -0.124 → -0.045 | No | 0 | 0 | 0 |
| Historical | 680703 | Unobserved | 6 → 10 | 57.3% → 59.8% | 0.471 → 0.652 | No | 0 | 4 | 0 |
| Historical | 680704 | Unobserved | 3 → 3 | 56.9% → 56.1% | 0.717 → 0.881 | No | 3 | 8 | 0 |

## Interpretation

The 672 history had one more late pass than 960, while 960 had the slightly higher seven-point mean. This difference comes from timing. On 680701 the fading 960 response contributes to the mean, while on 680704 the late 672 rise contributes only two large observations. The four streams are the replication units. The checkpoint observations within a run are correlated.

The two 672 passes show evidence interpretation under corrected retrieval. At the endpoint both ordered 100% of opposite pairs correctly, and the evidence signs flipped on 86.1% and 92.8% of pairs for 680702 and 680704 respectively. Reversing the scalar reduced both to zero complete groups. Reassigning cues retained 34 and 48 groups, with the same underlying grammar and targets. Ordinary attention solved only 7 and 4 groups. The supplied locations remain an important part of the result.

The [v6.8F](BI_LIQUID_V68F.md) pattern motivated this test. Its old streams were excluded from the estimates. Four fresh streams on one initialization, one reader and one question grammar leave substantial uncertainty. These results do not establish a reliable 672 advantage, a general effect of switching at update 672, or a specific recurrent mechanism. A useful follow-up would compare how the same 680702 batches affected both switched histories against their divergent responses on 680704. Such a comparison would be exploratory.

## Verification and reproduction

All three histories started from 6301. Historical stayed on 6301 through 1,152. The 960 history took 680201 batches from 961 through 1,152. The 672 history took 680503 batches from 673 through 1,152. Each column used the same absolute batches for updates 1,153 through 2,304. All three replays matched archived losses and weights every 96 updates. Each row restored identical weights, AdamW moments, counters and random states before branching. The 672 moment hash matched the four v6.8F continuations. No runs were replaced.

Each trajectory used 4,349,952 next-token targets. Replaying each prefix once required 17,280 updates overall, or 32,624,640 actual training targets. Training used causal next-token loss only. Frozen scoring used four passes, input gain 0.625 and the verified 2,400 reserved questions in 1,200 opposite pairs and 300 groups. All eight greedy answers must be correct for a group. Corrected retrieval supplies the three matching locations at the final read. Agreement compares the sign of the mean write with the sign preferred under forced unit reads. D measures half the mean change in correct-minus-opposite logit margin when switching from the reversed to the corrected scalar.

Use the v6.8F inputs, a fresh output directory and the original Windows CUDA environment. The [training runner](../dev_slm_liquid/v68g_train.py) updates weights. The [evaluator](../dev_slm_liquid/v68g_eval.py) reads frozen snapshots. The scorecard contains all 96 observations under `records[history][stream].trace`, including ordering and sign flips, with reassignment at 2,304. The `matrix` and `stats` sections contain the outcomes and paired comparisons.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v68g-repeat'
python -u -m dev_slm_liquid.v68g_train $tokenizer $root $wheels $rescue $replay $out
python -u -m dev_slm_liquid.v68g_eval $tokenizer $root $rescue $cache $out "$out/results.json"
python -m pytest -q tests/test_liquid_v68g.py
```
