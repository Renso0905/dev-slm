# Bi-Liquid BACA v6.8H — Which parts of the model can use the evidence?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Comparison plan](BI_LIQUID_V68H_PLAN.md) · [v6.8G](BI_LIQUID_V68G.md) · [Frozen evaluator](../dev_slm_liquid/v68h.py) · [Full scorecard](../reports/bi_liquid_v68h.json)

**The two switched histories could use each other’s evidence on 680702. On 680704 the 960 model failed on both sides of the exchange.** At update 2,304, giving 960 the successful 672 read solved zero groups. Giving the 672 receiver the 960 read solved one. Together the 672 read and receiver solved 55. Ordinary attention in the original 672 model solved four.

The 672 model also used reads from its other successful continuation. At 2,304, exchanging reads across streams while keeping history 672 solved 49 and 50 groups. A successful receiver therefore did not require the exact scalar produced by its own training trajectory. On these two streams the weak 960 run on 680704 lacked both a sufficiently useful read and the ability to exploit a stronger one.

**Keep Balanced 6M as default.** These frozen interventions explain behavior at selected snapshots. They leave open which training batches caused the models to diverge. The prospective v6.8G result stands at two late passes and one distinctive delay out of four streams for 672.

![Read and receiver swaps for both histories across the two streams at three fixed ages](BI_LIQUID_V68H.svg)

## How the exchanges work

Use the same 6301 initialization, frozen reader 1701 and 2,400 reserved questions. A corrected read supplies the locations of three matching demonstrations and computes their scalar signal. The receiver combines the prefix outputs, final question features, recurrent block applied four times and output projection. For each pair we took these five quantities independently from snapshot A or B. The other weights were identical. The original signs and scales were preserved.

Each exchange table gives **D / complete groups**. D is half the mean change in the correct-minus-opposite logit margin when the corrected scalar replaces its negation. Each of 300 groups requires all eight full-vocabulary greedy answers correct. A positive D can coexist with zero groups. The interaction is the receiver gain with read B minus the receiver gain with read A. A large positive interaction means that using B’s receiver helps more with B’s read.

## Holding the stream fixed

At 1,920 on 680702, exchanging reads between the switched histories preserved 63 and 55 groups. The historical receiver scored zero with either switched read at the same age. All three histories saw the same batches after 1,152. This rules out the suffix alone as a sufficient explanation in this comparison.

| 960 A → 672 B | A read, A receiver | B read, A receiver | A read, B receiver | B read, B receiver | Interaction in D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 680702 · 1,920 | 3.27 / 54 | 3.54 / 63 | 4.26 / 55 | 4.65 / 69 | +0.12 |
| 680702 · 2,208 | 4.36 / 55 | 4.02 / 53 | 4.20 / 43 | 3.87 / 40 | +0.01 |
| 680702 · 2,304 | 3.98 / 53 | 3.71 / 53 | 4.40 / 49 | 4.05 / 42 | -0.08 |
| 680704 · 1,920 | 0.01 / 0 | 0.01 / 0 | 0.02 / 0 | 0.00 / 0 | -0.02 |
| 680704 · 2,208 | 0.01 / 0 | 0.05 / 0 | 0.61 / 0 | 3.36 / 69 | +2.70 |
| 680704 · 2,304 | -0.01 / 0 | 0.03 / 0 | 0.84 / 1 | 3.77 / 55 | +2.89 |

At 2,208 on 680704 the D interaction was +2.70. The effect persisted at 2,304 (+2.89). In contrast, the interactions on 680702 were small at all three ages. The crossed reads preserved 81.1% and 89.8% agreement at 2,304 on 680702, versus 53.9% and 59.6% on 680704.

### The three components that transferred the late response

This follow-up inspection of the 32 combinations is **exploratory**. On 680704, keep the 960 prefix outputs and output projection. Supply the listed quantities from 672. The last row is the intact 672 control.

| From 672 | Groups at 2,208 | Groups at 2,304 | D at 2,304 |
|---|---:|---:|---:|
| Nothing | 0 | 0 | −0.006 |
| Read | 0 | 0 | 0.031 |
| Question features | 0 | 0 | 0.021 |
| Recurrence | 0 | 0 | 0.372 |
| Read and question features | 0 | 0 | 0.194 |
| Read and recurrence | 26 | 13 | 1.653 |
| Question features and recurrence | 0 | 1 | 0.811 |
| **Read, question features and recurrence** | **70** | **53** | **3.643** |
| All five components | 69 | 55 | 3.768 |

At each late checkpoint exactly four of the 32 combinations reached 35 groups. All four used 672 for the read, question features and recurrence, with either source for the prefix and projection. All four also exceeded 80% agreement with positive D. The other 28 combinations solved at most 28 groups at 2,208 and 14 at 2,304. This is a property of these particular swaps. It does not imply three separate trainable modules are necessary in every model. The read and question features are activations and can share upstream parameters.

## Holding history fixed

| 680704 A → 680702 B | A read, A receiver | B read, A receiver | A read, B receiver | B read, B receiver | Interaction in D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1152 · 1,920 | -0.06 / 0 | -0.04 / 0 | -0.01 / 0 | 0.00 / 0 | -0.01 |
| 1152 · 2,208 | 0.72 / 3 | -0.12 / 1 | 0.00 / 0 | -0.12 / 0 | +0.71 |
| 1152 · 2,304 | 0.88 / 3 | 0.00 / 1 | 0.06 / 0 | -0.04 / 0 | +0.77 |
| 960 · 1,920 | 0.01 / 0 | 0.06 / 1 | 0.96 / 3 | 3.27 / 54 | +2.26 |
| 960 · 2,208 | 0.01 / 0 | 0.06 / 0 | 0.90 / 0 | 4.36 / 55 | +3.41 |
| 960 · 2,304 | -0.01 / 0 | 0.04 / 0 | 1.00 / 3 | 3.98 / 53 | +2.92 |
| 672 · 1,920 | 0.00 / 0 | 0.00 / 0 | 2.10 / 7 | 4.65 / 69 | +2.55 |
| 672 · 2,208 | 3.36 / 69 | 2.89 / 55 | 4.41 / 45 | 3.87 / 40 | -0.08 |
| 672 · 2,304 | 3.77 / 55 | 3.47 / 50 | 4.35 / 49 | 4.05 / 42 | 0.00 |

The 960 receiver trained on 680704 could not exploit even the 680702 read at either late checkpoint. For 672 the same cross-stream exchange changed from zero groups at 1,920 to 55 at 2,208 and 50 at 2,304. The delayed 672 model had become compatible with the earlier-successful stream’s evidence by the second observation. These ages bound our observation of the change.

## What changed during each rise?

The three selected rises cover 1,824 → 1,920 for both switched histories on 680702 and 2,112 → 2,208 for 672 on 680704. The other nine matched time windows remain in the scorecard. The largest absolute change in D among those controls was 0.797. None crossed 35 from below.

| Earlier A → later B | A read, A receiver | B read, A receiver | A read, B receiver | B read, B receiver | Interaction in D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 960 · 680702 · 1,920 | 0.67 / 4 | 0.99 / 18 | 2.55 / 40 | 3.27 / 54 | +0.40 |
| 672 · 680702 · 1,920 | 0.78 / 7 | 1.29 / 12 | 3.10 / 27 | 4.65 / 69 | +1.03 |
| 672 · 680704 · 2,208 | 0.67 / 8 | 1.18 / 24 | 2.00 / 26 | 3.36 / 69 | +0.86 |

The later receiver with the earlier read improved D more than the later read with the earlier receiver in all three windows. For the delayed rise, either change alone solved 24–26 groups. Combining the changes solved 69.

We averaged each component’s marginal change in D over all 120 replacement orders (exact Shapley values). This splits interactions among the components involved. The five contributions sum to the intact D change before rounding.

| History · stream · end | D change | Read | Prefix | Question | Recurrence | Projection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 960 · 680702 · 1,920 | 2.599 | 0.511 | 0.001 | 0.354 | 1.667 | 0.065 |
| 672 · 680702 · 1,920 | 3.864 | 0.988 | 0.000 | 1.090 | 1.716 | 0.070 |
| 672 · 680704 · 2,208 | 2.682 | 0.907 | 0.000 | 0.367 | 1.356 | 0.052 |

Recurrence contributed the largest share in each window, about 44–64%. The [v6.8A](BI_LIQUID_V68.md) reciprocal criterion asks a different question. Hold the read fixed and divide the gain from replacing recurrence alone, or the loss from reversing that swap, by the full receiver gain. Both ratios must reach 70% with both reads. Each pair below lists earlier / later read.

| History · stream · end | Receiver gain | Recovery | Removal | 70% test |
| --- | ---: | ---: | ---: | --- |
| 960 · 680702 · 1,920 | 1.881 / 2.276 | 70.4% / 71.5% | 89.0% / 89.1% | Pass |
| 672 · 680702 · 1,920 | 2.322 / 3.357 | 51.0% / 48.3% | 72.0% / 69.1% | Fail |
| 672 · 680704 · 2,208 | 1.323 / 2.182 | 67.3% / 67.8% | 86.5% / 85.7% | Fail |

Only 960 on 680702 passed. In a further exploratory calculation, swapping **question features and recurrence together** recovered 95.9–96.7% and removed 97.5–98.7% of the receiver gain over the six fixed-read cases. This supports testing the combination on independent trajectories. The receiver ratios exclude any gain from changing the read itself.

## Scope and reproduction

The [plan](https://github.com/Renso0905/dev-slm/blob/769d8ce4307ea1d10dc36f0d120c03f4d697d57b/docs/BI_LIQUID_V68H_PLAN.md) fixed the comparisons before interventions, after observing v6.8G. The 39 pairs comprise 12 time, 18 history and nine stream comparisons. The 1,248 combinations reuse 30 frozen snapshots and one panel. They are dependent observations. No new training, retrieval improvement, independent replication or scaling decision follows.

We checked v6.8G manifests and snapshot fingerprints, panel hashes, equal weights outside the Core, unchanged model fingerprints, original logits under direct interventions, native and corrected counts, agreement and D. The original evaluator retained four passes and input gain 0.625. In the scorecard each key uses 0 for A and 1 for B in the order read, prefix, question, recurrence, projection. For example, `10110` takes B’s read, question features and recurrence with A’s prefix and projection.

Use the v6.8G tokenizer, filtered cache, v4.9 reader root, rescue controls and completed checkpoint folder. Write the new scorecard to a fresh path.

```powershell
$env:OMP_NUM_THREADS = '1'
python -u -m dev_slm_liquid.v68h $tokenizer $cache $root $rescue $replay $report
python -m pytest -q tests/test_liquid_v68h.py
```
