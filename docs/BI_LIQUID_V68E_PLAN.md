# Bi-Liquid BACA v6.8E prospective comparison

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.8D discovery](BI_LIQUID_V68D.md)

Fix the 6301 initialization, reader 1701, original prefixes, AdamW state at each switch, training schedule, 2,304 updates, 4,349,952 targets and the v6.8D evaluation settings. Generate four new rehearsal streams with seeds 680501, 680502, 680503 and 680504. For each stream use historical batches through 672, 960 or 1,152 then take that stream's remaining batches by absolute index. For the fourth arm use the historical 960 prefix, batches 961–1,152 of discovery stream 680201, then the fresh stream. All four arms have the same final 1,152 batches within each comparison.

For each arm average the number of complete corrected groups out of 300 at updates 1,728, 1,824, 1,920, 2,016, 2,112, 2,208 and 2,304. Report the 960 arm minus each neighbor and the original block arm minus 960 for every stream. Count a timing win only when 960 strictly beats both neighbors. Require wins on all four streams for a consistent advantage in this small set. Treat streams as the units of replication. Exclude the discovery stream from the estimate.

As a separate descriptive screen for size, count how often each arm reaches at least half the discovery mean of 69 corrected groups (34.5), endpoint write–response agreement of at least 80% and positive endpoint signed response D. These are study-specific reference points. Report the raw scores even if the screen fails. Check native, reversed and reassigned results separately. Never select a best checkpoint or use evaluation labels for training. Keep Balanced 6M as default.
