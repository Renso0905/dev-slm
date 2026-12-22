# Bi-Liquid BACA v6.8D — When does rehearsal history matter?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Optimizer study](BI_LIQUID_V68C.md) · [Training](../dev_slm_liquid/v68d_train.py) · [Evaluation](../dev_slm_liquid/v68d_eval.py) · [Scorecard](../reports/bi_liquid_v68d.json)

**Seed 6301 developed a strong evidence response when it switched to stream 680201 after 960 updates.** Agreement reached 92.4% at rehearsal end and the model solved 58/300 corrected groups. Switching at 672 or 1,152 gave zero corrected groups at every sampled point in those two continuations. We reproduced the 960 trajectory in an uninterrupted run. These particular batches and this history interacted strongly. We have no basis for a general switch rule yet.

![Endpoint agreement across switch times and detailed trace for the 6301 switch at 960](BI_LIQUID_V68D.svg)

## Seven switch points, two seeds

We kept the first n historical batches and substituted batches n+1 through 2,304 from a single independent stream (680201). Each run retained its own model parameters, AdamW state, absolute schedule, depth and batch cadence. The starts share frozen reader 1701. At n=0 we verified that only the initial matcher weights differed. At n=1,344 the preserved controls reproduced every corresponding [v6.8C](BI_LIQUID_V68C.md) fingerprint, loss block and common evaluation.

Each row below uses the same 2,400 reserved questions. A group needs eight full-vocabulary greedy answers. **Corrected** supplies the three matching evidence positions for the final read. **Native** uses ordinary attention. **Gated** is the previously fixed +0.25 two-token retrieval intervention. Agreement compares the mean write sign with the sign preferred under forced +1 and −1 reads. It uses answer labels only for scoring. The reassigned column counts corrected groups after cue reassignment. M1 marks the first-moment reset. The table gives endpoints at 2,304, plus corrected scores at the fixed earlier age 1,536.

| Seed | Switch | Corrected at 1,536 | Agreement | D | Corrected | Reassigned | Gated | Native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6301 | 0 | 0 | 49.4% | -0.029 | 0 | 0 | 0 | 0 |
| 6301 | 192 | 0 | 51.3% | 0.007 | 0 | 0 | 0 | 0 |
| 6301 | 384 | 0 | 46.4% | -0.021 | 1 | 1 | 1 | 0 |
| 6301 | 672 | 0 | 48.0% | -0.111 | 0 | 0 | 0 | 0 |
| 6301 | 960 | 0 | 92.4% | 5.385 | 58 | 48 | 2 | 1 |
| 6301 | 1,152 | 0 | 44.8% | -0.292 | 0 | 0 | 0 | 0 |
| 6301 | 1,344 | 0 | 45.6% | -0.221 | 0 | 0 | 0 | 0 |
| 6301 | 1,344 M1 | 0 | 49.6% | -0.056 | 0 | 0 | 0 | 0 |
| 6302 | 0 | 0 | 58.6% | 0.887 | 6 | 6 | 2 | 1 |
| 6302 | 192 | 0 | 49.5% | -0.016 | 0 | 0 | 0 | 0 |
| 6302 | 384 | 2 | 37.4% | -1.548 | 0 | 0 | 0 | 0 |
| 6302 | 672 | 0 | 58.8% | 0.733 | 2 | 2 | 0 | 0 |
| 6302 | 960 | 0 | 68.2% | 2.054 | 6 | 12 | 1 | 0 |
| 6302 | 1,152 | 7 | 57.9% | 0.944 | 0 | 4 | 1 | 1 |
| 6302 | 1,344 | 37 | 70.6% | 2.003 | 9 | 13 | 0 | 0 |
| 6302 | 1,344 M1 | 27 | 69.8% | 2.107 | 15 | 18 | 1 | 1 |

At switch zero the matcher's initialization was the only difference. With an identical rehearsal stream, 6302 finished at six corrected groups and 6301 at zero. The 6302 result was weak. Reversing the scalar still solved five groups. At 192 both seeds scored zero throughout. At 384, 6302 even favored the wrong sign on average. Reversing the read raised its endpoint count from zero to seven groups on the reserved panel and from zero to 17 on the reassignment.

For 6302, retaining the historical batches from 1,153 through 1,344 raised corrected groups at 1,536 from seven to 37 and the peak from 17 to 58. The effect depends on the observation time. For example, the 1,152 branch solved no groups at the endpoint despite its earlier successes. The 960 branch reached six groups and 68.2% agreement there. These runs do not identify a single age at which the response becomes inevitable.

The fixed gate provided little access to the new 6301 capability. In the 960 branch it raised reserved groups from one to two and reassigned groups from three to six, compared with 58 and 48 using corrected reads. No endpoint exceeded two gated groups on the reserved panel.

### What the 960 comparison isolates

For 6301, switching at 960 versus 1,152 changes **only the 192 batches at updates 961–1,152**. Both trajectories have identical initial states, historical batches through 960 and a common suffix from 1,153. Switching at 672 versus 960 changes only updates 673–960. Both contrasts favor the particular splice at 960. Keeping 6301's batches at 673–960 and taking 680201's batches at 961–1,152 gave the strongest response. This design cannot separate individual batches, order, gradients or subsequent interactions inside the two intervals.

The effect became visible much later. The 960 branch scored no complete corrected groups at 1,536. At 1,632 it correctly ordered the two evidence means for 99.6% of opposite pairs but flipped sign between the two means for only 46.8%, and agreement was 56.1%. At 1,728 the sign-flip rate was 94.9%, agreement reached 92.0% and 60 groups were correct. All seven common samples from 1,728 through 2,304 had at least 55 corrected groups. The two highest counts were 87 at 1,824 and 2,208. Native retrieval reached only one group at the endpoint.

## Uninterrupted replay and component swaps

After seeing the 960 result, we [replayed](../dev_slm_liquid/v68d_replay.py) 6301 from initialization in a single uninterrupted call to the older training loop. It matched every 96-update checkpoint and every loss block after the switch. This rules out a checkpoint restore artifact for this trajectory. The input was identical, so this is a reproducibility check on one fit. We then [sampled the transition](../reports/bi_liquid_v68d_confirm.json) every four updates from 1,632 through 1,728. The first sampled success was two groups at 1,644, followed by 26 at 1,680 and 69 at 1,700. The interval was selected after the coarse trace.

For corrected scalar c and correct-minus-opposite logit margin M, D is the mean of (M(c) − M(−c)) / 2. At 1,632 D was 0.228. At 1,728 it reached 4.042. With evidence held at 1,632 the later receiver reached 1.866. Moving the later recurrent update alone into the earlier receiver reached 0.992, and moving its first linear layer alone reached 0.816. Putting the earlier first layer into the later receiver reduced D to 0.641.

The [original 6302 study](BI_LIQUID_V68.md) required a component to recover and remove at least 70% of the receiver gain under both reads. Recovery moves the late component into the early model. Removal restores the early component in the late model. Both divide the change by the full receiver gain with that evidence held fixed. The 6301 interval was selected after observing the scores.

| Component | Recovery with early / late evidence | Removal with early / late evidence |
|---|---:|---:|
| 6302 original recurrence, 1,344 to 1,440 | 91% / 96% | 94% / 97% |
| 6301 recurrence, 1,632 to 1,728 | 47% / 45% | 86% / 84% |
| 6301 first linear layer | 36% / 35% | 75% / 72% |
| 6301 first layer columns multiplying evidence by question features | 25% / 25% | 53% / 51% |

**6301 reproduced strong agreement, but its recurrent block alone fell short of the recovery criterion.** Restoring the early recurrence removed most of the improvement. Transferring the late recurrence required changes elsewhere to recover the rest. These swaps cannot assign the remaining change to a single component.

We also crossed the final evidence and receiver between the two 6301 branches. Each number counts complete corrected groups at 2,304.

| Evidence source | 1,152 receiver | 1,152 receiver with 960 recurrence | 960 receiver with 1,152 recurrence | 960 receiver |
|---|---:|---:|---:|---:|
| Switch at 1,152 | 0 | 8 | 0 | 18 |
| Switch at 960 | 0 | 38 | 0 | 58 |

Even the 1,152 branch ordered the evidence correctly on 99.8% of opposite pairs at rehearsal end. Transferring the stronger branch's writes alone recovered no groups. Its receiving computation could use some of the other branch's evidence and worked best with its own writes.

The 960 endpoint solved 48 corrected groups on the existing reassigned panel. An additional post-hoc reassignment using the v6.5 disjoint pool and display seed 680401 yielded 54 corrected groups at 93.0% agreement and four native groups. The 1,152 branch scored zero corrected groups there. All panels reuse the underlying questions, targets and two-cue grammar.

## Which optimizer history matters?

At 1,344 we separately zeroed only AdamW's first moment across all Core tensors while keeping the second moment, step counters and schedule. The common 960-update continuation was unchanged. 6302 reached 27 corrected groups at 1,536 versus 37 with preserved moments, peaked at 43 versus 58, and ended at 15 versus nine. At 1,536 its signed evidence response was 2.585 versus 2.653. 6301 never solved a corrected group in either control.

The first recurrent linear weight matrix moved by 0.145 in Frobenius norm over the first four updates of the 6302 first-moment reset, versus 0.218 with moments preserved and 2.749 when both averages were cleared in v6.8C. The 6301 values were 0.156, 0.229 and 2.678. These are norms of the difference between the saved matrices at 1,344 and 1,348. Retaining the second moment avoided the large early displacement. This comparison shows that inherited first moments were dispensable for the 6302 response under the tested continuation. It leaves the role of gradient scaling versus accumulated second-moment information open.

## Decision and next test

Keep **Bi-Liquid BACA v6.0 — 6M (Balanced)** as default. The causal retrieval intervention and corrected locations are diagnostic. The unusually strong 6301 result is one selected history on one reader.

**Proposed v6.8E.** Test 6301 on four fresh streams chosen before scoring. Within each stream compare switches at 672, 960 and 1,152, matching all later batches by absolute index. Add a fourth arm that uses the original successful 680201 block for updates 961–1,152 after the historical 960 prefix, then takes the fresh stream from 1,153 onward. This separates the repeatability of the switch time from dependence on that specific block and what followed it.

Compare the mean corrected group count across the seven fixed late samples (1,728–2,304) within each stream, and report each paired difference. Track endpoint agreement, D, reassigned and native groups separately. Exclude the discovery stream from replication estimates. If the 960 advantage repeats, test additional initializations and readers. Separately, a second-moment intervention matched for initial update size would address the remaining AdamW question.

## Budget and reproduction

Each of 14 ordinary trajectories and two first-moment controls saw 4,349,952 targets. With shared prefix replay the 16 branches required 51,836,928 actual targets. The additional uninterrupted verification used 4,349,952, bringing actual training to 56,186,880 targets. Training used causal next-token loss on the original game streams. All labels, sign probes and location masks stayed out of training.

Use fresh output paths, the original CUDA environment, v4.9 reader root, wheel directory, tokenizer, filtered story cache, v6.3 rescue controls and v6.5 rehearsal archive. The training and replay modules update weights. All others are frozen evaluation at four passes and input gain 0.625.

```powershell
$env:OMP_NUM_THREADS = '1'
$out = 'checkpoints/v68d-repeat'
$fit = @($tokenizer, $root, $wheels, $rescue, $replay, $out)
$evalArgs = @($tokenizer, $root, $rescue, $replay, $cache, $out)
python -u -m dev_slm_liquid.v68d_train @fit
python -u -m dev_slm_liquid.v68d_eval @evalArgs "$out/main.json"
python -u -m dev_slm_liquid.v68d_replay @fit
python -u -m dev_slm_liquid.v68d_confirm @evalArgs "$out/confirm.json"
python -u -m dev_slm_liquid.v68d_gate @evalArgs "$out/gate.json"
python -m pytest -q tests/test_liquid_v68d.py
```

The main scorecard reports 274 samples from the switch onward at 96-update intervals. `first` and `recurrence` hold each trajectory's own 1,344 background fixed. These backgrounds differ across switch points. The fine replay uses 1,632 as its background. For the transition, `swaps` uses 0 for 1,632 and 1 for 1,728. The `parts` keys select the evidence source, receiving background and component replaced from the opposite checkpoint. In the [crossed controls](../reports/bi_liquid_v68d_confirm.json), 0 denotes the 1,152 switch and 1 denotes 960. The five indices are evidence, prefix, question, recurrent block and projection. The [gate scorecard](../reports/bi_liquid_v68d_gate.json) separately verifies native scores.
