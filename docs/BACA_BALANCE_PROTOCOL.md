# Bi-Liquid BACA v5.9 — 3M (Balanced) · Practice protocol

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md)

Issue #60 continues #92. Freeze the design before fitting. This is a development comparison. Keep defaults unchanged and the external benchmark sealed. Use the existing verified filtered story cache, project weights and forward-only synthetic practice. Never train on probes, task-specific entailment labels or benchmark examples.

Start every continuation at the mixed #92 Core for seeds 1701–1703. Train only that neural block at four passes, using the same optimizer and 768 × 32 × 59 next-token budget as #92. Count the entire preserved parent including lexical tables. Keep identical live protected memory sessions in all conditions. Memory events stay outside the optimizer and never enter the reasoning prompt.

Compare game-only and story-only training, games then stories, stories then games, and equal numbers of game and story windows in every batch. The three half-and-half schedules must use the exact same observations, retaining their order within each source. Compare with the same mixed batches after shuffling conditional outcomes within twins. Preserve earlier wheel rehearsal and story order for this control. The fresh game generator must retain the #92 exclusions. Exclude the earlier story training windows and use two disjoint measurement panels, the earlier confirmation panel and an additional panel. Keep each window within a single document.

Use paired comparisons against the starting checkpoint. Report story negative log likelihood by seed, earlier wheel retention and the #92 format probes. Repeat on fresh presentation orders of the original and all three combined-vocabulary conditions. The key reasoning score requires the same group to pass all four versions, eight correct first words per version. Report newline separately. Include evidence-free queries, disabled matching, shuffled training and frozen reader controls. Score reserved formats separately.

For a joint development result require lower story loss on both panels for every seed, no loss of total jointly solved groups on either set of orders, at least 95% of the starting strict wheel pairs, intact live recall and revision on each seed and unchanged protected weights. Also report exact prior groups retained, per-seed losses and whether the matched shuffled control achieves the same result. Do not treat aggregate retention as preservation of every skill. No model selection, scaling or deployment.
