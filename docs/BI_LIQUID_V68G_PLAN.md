# Bi-Liquid BACA v6.8G | Does the 672 history produce a delayed evidence response?

**Frozen before training · Issue [#60](https://github.com/Renso0905/dev-slm/issues/60) · Balanced 6M remains the default.** This is a 3M rehearsal experiment with one initialization and one frozen reader. No new fits or evaluations have run. The [frozen manifest](../reports/bi_liquid_v68g_plan.json) records the inputs and thresholds.

## What v6.8F established

The four added 672 combinations all reached 35 corrected groups late. Three also passed the proposed two-checkpoint screen retrospectively. None passed the existing sustained screen. These streams were previously used, and the two-checkpoint rule was chosen after observing them.

| Continuation | First observed ≥35 | Corrected at 2,208 → 2,304 | Agreement at 2,208 → 2,304 | Late presence | Seven-point mean |
|---|---:|---:|---:|---|---:|
| 680201 | 2,112 | 38 → 24 | 70.8% → 68.2% | Fail | 19.29 |
| 680501 | 2,112 | 63 → 52 | 86.8% → 82.8% | Pass | 29.00 |
| 680502 | 2,208 | 57 → 50 | 88.7% → 86.9% | Pass | 16.86 |
| 680504 | 2,112 | 62 → 51 | 89.7% → 85.4% | Pass | 25.29 |
| 680503, discovery | 1,728 | 62 → 71 | 92.1% → 92.4% | Pass | 96.57 |

D was positive at both late checkpoints in all five 672 runs. The four added runs averaged 22.61 groups. On the only two columns outside every discovery (680501 and 680504), 672 averaged 27.14 versus 1.93 for 960 and 0 for the historical prefix. The historical prefix also passed late presence on 680502, and 960 passed on 680201. Only two of the four added columns therefore show a delayed response unique to 672 under the proposed strict comparison. Comparing averages that remove different discovery columns would obscure these ties and losses.

Native attention solved 2–3 groups at the four new endpoints. The three late passes solved 39–42 with reassignment and zero with reversed reads. Only 680504 met the reciprocal recurrence criterion in the exploratory onset swaps. These data motivate testing whether the model uses correctly located evidence. They leave learned retrieval, the causal mechanism and generalization to other readers open.

## Matched experiment

Keep initialization 6301 and reader 1701. Reconstruct the following exact states at update 1,152. Numbers in the body are batch generator seeds. Ranges are inclusive.

| History | 1–672 | 673–960 | 961–1,152 | Reference |
|---|---:|---:|---:|---|
| Historical (1152) | 6301 | 6301 | 6301 | v6.5 replay |
| 960 | 6301 | 6301 | 680201 | v6.8D 960, also v6.8E block |
| 672 | 6301 | 680503 | 680503 | v6.8E 680503, arm 672 |

For each stream **680701, 680702, 680703, 680704**, generate the full stream with extended_stream(review=True, shuffle=False). Give all three histories its exact ordered slice [1152:2304] for updates 1,153–2,304. This yields twelve continuations. Changing examples before 1,153 would change the state being tested. The experiment isolates the full 672 history, including its optimizer state. It cannot isolate switch time alone.

Keep causal next-token loss, the absolute schedule, replay every third batch, AdamW state, gradient clipping at 1.0 and 4,349,952 targets per full trajectory. Replaying each prefix once and branching four ways would use 17,280 updates in total. No adaptation to evaluation scores or replacement of weak runs.

## Prespecified outcomes

1. **Primary outcome — late presence.** At 2,208 and again at 2,304, independently require ≥35 corrected groups out of 300, write–response agreement ≥0.80 and D > 0. Any failed condition fails the run. Compare the four pass indicators for 672 with each matched comparator. Report counts, paired pass-rate differences and wins, ties and losses. A win requires a 672 pass and comparator failure. Both passing or both failing is a tie.
2. **Timing.** Record the first observed ≥35 corrected groups on the full grid from 1,632 through 2,304 every 96 updates. Report a baseline crossing as already present by 1,632 and a missing crossing as unobserved. Call a late pass delayed on this grid only if its first crossing was 2,112 or 2,208. An earlier persistent response still passes late presence. A brief crossing alone does not qualify. Report the full trajectory because the grid cannot identify the exact onset.
3. **Sustained strength.** Keep the v6.8E mean ≥34.5 across 1,728, 1,824, 1,920, 2,016, 2,112, 2,208 and 2,304, plus final agreement ≥0.80 and final D > 0. Exclude the 1,632 baseline from the mean. Publish both 672-minus-comparator mean differences and their signs per stream. Compute comparisons before rounding.

**Decision rules.** A late response repeats in this small set if 672 passes late presence on ≥3 of 4 streams. For stronger evidence of a *distinctive delayed advantage*, require ≥3 of 4 streams where 672 also meets the timing rule and both comparators fail late presence on that same stream. This deliberately sets a higher bar than the two such cases in the four added v6.8F columns. It allows one exception while requiring the comparison to repeat. These are research decisions for this set of four streams.

If only late presence repeats, report whether the cause of the weaker conclusion is early onset, comparator success or both. If fewer than three pass, report insufficient replication under this rule. Report sustained strength separately in every case. The four streams are the replication units. Include all four, exclude past fits, and withhold a study decision for incomplete data. Even four wins out of four against one comparator give a one-sided sign-test probability of 1/16 under independent fair win/loss signs. Reserve claims of broad reliability for a larger independent study.

## Measurement and checks

- Use the original frozen panel of 2,400 questions, 1,200 opposite pairs and 300 groups. All eight full-vocabulary greedy answers must be correct for a group. Keep four passes and input gain 0.625. Verify prompt, label and reassignment hashes against the manifest.
- Corrected reads supply the three matching locations at the final read. Agreement compares the mean matching write sign to the preferred sign under forced ±1 reads. D is the mean of (M(c) − M(−c)) / 2, using the correct-minus-opposite logit margin M and corrected scalar c. Keep locations, forced reads and evaluation labels confined to frozen scoring.
- Publish all 96 observations with corrected, native, reversed, agreement, D, ordering and sign flips. Include all 12 reassigned endpoints. Reassignment reuses grammar and targets. Keep recurrence swaps out of this study's decision rules.
- Verify the tokenizer, generator, prefix and continuation hashes, and all 12 combined hashes. Replaying is necessary because the archived snapshots hold Core weights only. Check every 96-update loss and fingerprint using each row's actual historical or switched reference. Validate the 1,152 fork weights, both AdamW moments, counters and RNG restoration within each row. Stop on drift. Repeat only a verified technical failure with the same plan and record the reason.
- Use the v6.8E frozen evaluator and strength function. The v6.8F reconstruction fixes the 672 history and its comparison excludes discoveries. Both need to be generalized before running. Test the thresholds, early and missing crossings, paired ties, history identity, optimizer restoration and stream matching.

## Preflight evidence

The [pinned v6.8F source](https://github.com/Renso0905/dev-slm/tree/43d11075b666d8e25b6e8de217f49c2dd3bb2531) matches [PR #119](https://github.com/Renso0905/dev-slm/pull/119). All 120 CSV observations matched the v6.8D–F scorecards for fingerprints, counts, agreement, D, ordering and sign flips. All 35 focused CPU tests passed. The candidate seeds were absent from the searched source, reports and local v6.8 checkpoint metadata. CPU generation passed the coherence checks and yielded four distinct suffix hashes, all different from the five previous tails and the original 6301 and 6302 tails. These checks cover batch identity. The new replay, optimizer checks and prospective scoring remain pending.
