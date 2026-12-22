# Bi-Liquid BACA v6.8H — Frozen comparisons of 680702 and 680704

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.8G results](BI_LIQUID_V68G.md) · [Receiver design](BI_LIQUID_V68.md)

This exploratory study uses the known v6.8G results to choose the streams and windows. The plan precedes the new interventions. Keep Balanced 6M as default. No optimizer steps, new training data, checkpoint selection or changes to the v6.8G decisions.

## Questions and controls

Where does the response at the first observed rise reside? Does a successful trajectory supply a more useful scalar read, a better receiver for the same scalar, or a combination? In particular, can the successful 672 read by itself rescue the 960 receiver on 680704? Can the responses learned by the two switched histories on 680702 use each other's reads?

Use initialization 6301, frozen reader 1701, the same 2,400 questions (1,200 opposite pairs and 300 complete groups), four passes and gain 0.625. Use the three histories through 1,152 from the frozen v6.8G manifest. Use only archived snapshots. Check the manifest, panel hashes, checkpoint identities, equal weights outside the Core, unchanged model fingerprints, native and corrected identity counts, agreement and signed response D. Require the original receiver's logits to equal direct interventions for each read. Stop on drift.

## Fixed comparisons

For each pair call the first snapshot A and the second B. Retain the stated order even if the gap is negative.

- **Time, 12 pairs.** In each history on each stream compare 1,824 → 1,920 and 2,112 → 2,208. Focus on the two switched histories in the first window of 680702 and on 672 in the second window of 680704. Retain all nine other windows as controls.
- **History, 18 pairs.** At 1,920, 2,208 and 2,304 on each stream compare historical → 960, historical → 672 and 960 → 672.
- **Stream, 9 pairs.** At the same three ages in each history compare 680704 → 680702. These comparisons hold history and age fixed. The historical prefix controls for the possibility that 680702 suffices on its own.

Cross the sources A and B of five quantities independently in every pair. The five bits in order are corrected scalar read, prefix outputs, final question features, recurrent block shared over four passes, and final output projection. The last four form the receiver. Test both reads with all 16 receivers. Keep the original scalar signs. Do not tune their polarity or magnitude. Score reversed reads and forced unit reads only during frozen evaluation.

## Analysis

Report D, complete corrected groups and write–response agreement for all 32 combinations per pair. D averages half the correct-minus-opposite margin change when the corrected read replaces its negation. Inspect both directions of the whole read/receiver cross. Report the interaction in D as BB − AB − BA + AA, with read listed first. This measures how much the gain from changing receivers depends on the supplied read.

For the three focal time windows apply the inherited recurrence screen. With each read held fixed, let G be D of receiver B minus D of receiver A. Recovery is the gain from B recurrence alone on A divided by G. Removal is the loss from restoring A recurrence alone on B divided by G. Require positive G and at least 70% recovery and removal with **both** reads. Report raw values without clipping. Do not interpret ratios from nonpositive or near-zero gaps in control windows.

For an additive description of each D difference, average each component's marginal change over all 120 replacement orders (exact Shapley values). Verify that the five contributions sum to the observed D gap. Treat these as a description of frozen interventions on this panel. Correlated components, nonlinear interactions and incompatible hybrid states limit interpretation. Group counts can behave differently from D.

These interventions can locate functional differences in the saved models. Identifying which training batches produced them would require a new controlled replay. Neither the selected streams nor the many hybrid evaluations supply independent replications.
