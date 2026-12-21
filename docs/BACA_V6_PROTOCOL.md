# Bi-Liquid BACA v6.0 · Paired 3M and 5M continuation protocol (#60)

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md)

Research configuration only. Use the three #93 balanced endpoints (1701–1703). Compare a continued 3M baseline and a 5M system with only the independent Core's shared update widened from 256 to 3,008. Keep its existing weights and initially zero the new outgoing columns. Preserve the frozen v4.9 bank and shared language layers. No selector, bank calls or answer options on the neural path.

Run both widths on identical coherent and shuffled streams, offset 900000. Each fit uses 1,536 updates of 16 new game rows and 16 new filtered story rows, 59 next-token targets per row. Use the prior four passes, fresh AdamW, learning rate 0.001, weight decay 0.01, clipping at 1, 24 warmup and 96 decay steps. No test feedback, task-specific entailment training, external weights, stopping supervision or checkpoint selection. Match tokens and updates, measure time and memory separately.

Primary comparison is the paired change in complete exception groups across all four vocabulary renderings on new permutations of the confirm cases (shuffle seed 600013). Require all eight free answers per group in each rendering. Report exact newline completion separately. Three seeds repeat the same 12 groups. Also measure the existing battery, uniform pooling, query alone, frozen reader, shuffled practice, depth 1/2/4/8, retention, protected sessions and held story loss including a fourth untouched panel. Examine missing demonstrations and short free continuation descriptively. This is a width pilot on a common trained starting point. It cannot establish a scaling law or independent replication.
