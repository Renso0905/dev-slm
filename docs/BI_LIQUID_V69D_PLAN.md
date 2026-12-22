# Bi-Liquid BACA v6.9D — Can visible-token retrieval recover corrected behavior?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Manifest](../reports/bi_liquid_v69d_plan.json) · [v6.9C](BI_LIQUID_V69C.md)

Frozen before scoring lookup behavior. Use all 12 early-start 1703 trajectories at 2,208 and 2,304. These are positive cases selected by C's corrected results. Their original native and corrected counts are known. Keep Balanced 6M as default for every outcome. No training, checkpoint selection, fitted gains, tuning, extra supervision or model edits.

## Data and execution

Use the C frozen evaluator at four passes and gain 0.625. Lock original C metadata, weights and panel hashes. Score the original held panel first. Then use three precomputed fresh assignments with identical non-cue tokens, demonstration order, underlying questions, targets, group order and lengths. Each panel contains 2,400 questions, 1,200 opposite pairs and 300 groups of eight. The 9,600 prompts must be distinct. Shuffle reassigns the same 100 held words (seed 693101), excluding the original four words for each set. Pools B and C use two further mutually disjoint 100-word project evaluation pools (693102 and 693103). These are new assignments. The vocabularies and grammar have been used in prior diagnostics. The unit of replication is the frozen trajectory.

Require exact reproduction of native, corrected and reversed word, pair and group counts on the original panel. Check fingerprints before and after inference. Use zero training tokens. Abort on missing observations, provenance drift, invalid counts or nonfinite outputs. No outcomes may change the protocol.

## Methods

- **Native** uses unchanged learned attention at every position.
- **Lookup** is primary. At every position i, use only the visible input. Average scalar writes at j ≤ i whose two immediately preceding token IDs equal the last two IDs through i. Use the native length scaling and tanh. Where there is no match, keep the native scalar. Use the result at every recurrent pass. No fixed positions, task parser, labels, evaluation masks or cross-prompt state in retrieval.
- **Corrected** changes only the final native scalar to the equally weighted read from the three supplied evidence locations, exactly as in C. Keep earlier prefix outputs native. Reversed negates that read.
- **Single** repeats the primary lookup with a one-token key. **Blend** uses the training-time 75% bigram read and 25% native scalar after tanh where available. Both operate at all positions and are descriptive controls only.

The final two cue IDs uniquely specify the matching rows in this grammar. Audit whether the visible lookup selects exactly those writes and whether using only its final read with an unchanged native prefix reproduces the corrected answers. That identity is a structural check. The substantive test is the full-sequence computation, including all earlier changes. A win cannot establish learned retrieval or transfer to other grammars.

## Frozen decision

Let N, L and C be the sets of complete groups solved by native, lookup and corrected inference for the same model, age and panel. Use greedy full-vocabulary answers. Every member of a group must be correct. Require all four conditions separately at each age.

1. Informative corrected advantage |C| − |N| ≥ 10 groups. Smaller gaps count as uninformative and remain in the denominator.
2. |L| ≥ 35.
3. Net recovery (|L| − |N|) / (|C| − |N|) ≥ 70%.
4. Recovery of specific missed groups |L ∩ (C ∖ N)| / |C ∖ N| ≥ 70%.

Compare integer counts without rounding or clipping. Report gains and losses relative to native and corrected, as well as both ratios. A trajectory must pass at both late ages. Require at least 9 of 12 on the held panel for recovery. Require at least 9 of the original 12 to pass **jointly on held and all three fresh assignments** for transfer. Otherwise report held-only recovery or failure as applicable. No averaging across ages, panels or secondary controls can reverse the decision. These retrieval criteria concern complete groups and their identity. The C developmental alignment and D screens selected the models and are not substitutes for direct inference scores.
