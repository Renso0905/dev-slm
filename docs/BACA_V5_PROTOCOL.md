# Bi-Liquid BACA v5.0–5.5 research protocol

Issue #60, stacked on the v4.9 efficiency study. Preserve all frozen exports, the production path and benchmark isolation. Count neural weights plus lexical tables and the largest set of concurrent auxiliary weights against 3,000,000. Do not add external weights, task-specific supervision or benchmark examples to training.

Use three paired starts (1701–1703) from v4.9. Each arm gets exactly 2,048 filtered story windows of 64 predictions, in 64 updates of 32, with four Core passes. Keep the earlier outer32 learning rate, clipping, WSD and sliced vocabulary CE as the reference. Count reference scoring in time and report it separately. Never rank on the sealed suite. Each run is a continuation, not an independent full pretraining run.

## Comparisons

- v5.0 compares the reference Core NorMuon with VS, NSR and MONA. Keep the outer column updates and AdamW groups.
- v5.1 screens bounded Self-RHO weighting, adaptive story ordering, and both. Each story is still used once.
- v5.2 adds token-conditioned attention over depth. Measure 1, 2, 4, 8, 12, 16 and 25 recurrent passes separately.
- v5.3 compares TOP, a two-token MTP control and soft MTP. Use only future text in losses.
- v5.4 contrasts fixed four with adaptive inference on each arm. Never use a gold label or hidden world depth to stop.
- Run full combinations covering every alternative optimizer and both auxiliary proposals with weighting, curriculum and depth attention. These are planned combinations, not a full factorial. Also retest the combination of any individually eligible, compatible changes.
- v5.5 checks the reference and screen winners on disjoint prefixes, separate held-out text and fresh reasoning worlds. If nothing qualifies, include a diagnostic combined recipe for replication, without promoting it.

## Decision rule set before scoring

Use strict paired free answers including termination on the ordered fork, literal and synonym three-hop probes. Every world needs both answers. Score these three panels equally. Keep a baseline of the same seed. Require at least two percentage points pooled improvement, gains on at least two seeds, no seed losing aggregate accuracy, and at most 1% higher mean held-out NLL. Require at least 5% less median training time, peak allocated VRAM or median inference latency. Count a speed gain only if the corresponding other time does not regress by over 5%, and a memory gain only if neither time regresses by over 5%. Do not count comparing a run against itself.

Reject a candidate on any seed with worse revision, retention, context separation, capacity, interference recovery, external fact rebinding, missing-link rejection or multiword output. Require no loss of memory relative to the frozen reader on positive memory tests. Verify again in v5.5. No promotion on partial evidence. These are engineering screening thresholds, not statistical significance or proof of general intelligence.
