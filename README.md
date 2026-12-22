# dev-slm

For the local Unified 2M run, see [continuing training by time or update count](docs/READOUT_TRAINING.md). Use `.\readout.ps1` for status and `.\readout.ps1 --verify` to verify recovery.

See the [unified 2M research roadmap](docs/ROADMAP.md) for curriculum preparation, the proposed pilot and the tests for generalization with external memory.

From-scratch developmental Small Language Model family (**2M → 5M → 10M** parameters) built for pure next-word prediction, recursive latent depth (`Prelude → Looped Core × R → Coda`), and token-ID episodic memory on a single native Windows **RTX 3080 (10 GB)**, evaluated on the external unmodified `entailment-lab` benchmark suite.

## Key Docs
- [Bi-Liquid BACA v7.0 · 100M architecture](docs/BI_LIQUID_V7.md) and [build plan](docs/BI_LIQUID_V7_BUILD.md) propose one recurrent path for language, search and evidence use on a local RTX 3080. The 6M default remains unchanged.
- [Bi-Liquid BACA model names and studies](docs/BI_LIQUID_BACA.md) traces the 3M parent, the 6M variants and the six-seed matcher study. See the [Bi-Liquid BACA v6.0 — 6M (Balanced) field guide](docs/BI_LIQUID_V6_6M_FIELD_GUIDE.md) for the default model.
- [Phase 5U production integration and owner review](docs/PHASE5U.md) covers the ten-source driver, provenance checks and recovery results. [Scorecard](reports/unified_2m_phase5u.json). Phase 6 remains on hold.
- [Phase 5T integration and readiness review](docs/PHASE5T.md) verifies the frozen ten-source rehearsal and lists the outstanding release decisions. [Scorecard](reports/unified_2m_phase5t.json). Phase 6 remains on hold.
- [Phase 5S · Benchmark V2 and bounded retrieval](docs/PHASE5S.md) finalizes the public protocol and compares subject-linked retrieval with earlier search. [Scorecard](reports/unified_2m_phase5s.json). The model stays frozen and Phase 6 remains on hold.
- [Phase 5R training integration rehearsal](docs/PHASE5R.md) covers the ten-source journal, recovery and deterministic RTX 3080 checks. [Scorecard](reports/unified_2m_phase5r.json). Architecture frozen and Phase 6 on hold.
- [Phase 5Q integrated curriculum](docs/PHASE5Q.md) allocates 97,664 windows on the frozen Unified 2M architecture. [Verified allocation and loader counts](reports/unified_2m_phase5q.json). Phase 6 remains on hold.
- [Phase 5P protocol and readiness review](docs/PHASE5P.md) covers the crowded-search failure, proposed study size and evidence required before training. [Scorecard](reports/unified_2m_phase5p.json). Phase 6 remains on hold.
- [Phase 5O public benchmark revision](docs/PHASE5O.md) covers the four 5N corrections, 320 core turns and 116 additional probes. [Challenge scorecard](reports/unified_2m_phase5o.json). Phase 6 remains on hold.
- [Phase 5N challenge audit](docs/PHASE5N.md) reproduces Benchmark V2 and identifies needed changes to role, clarification and search isolation tests. [Audit scorecard](reports/unified_2m_phase5n.json). Phase 6 remains on hold.
- [Benchmark V2 public rehearsal](docs/PHASE5M.md) covers 16 situations, 320 scored responses and the frozen zero-step baseline. [Scorecard](reports/unified_2m_phase5m.json). Phase 6 remains on hold.
- [Benchmark V2 blueprint](docs/PHASE5M_BLUEPRINT.md) and [interactive walkthrough](docs/PHASE5M_OVERVIEW.html) explain the proposed independent assessment of reasoning with newly available evidence.
- [Phase 5L experience generator](docs/PHASE5L.md) covers the independent workshop catalog, memory checks, and training budget analysis. Phase 6 remains on hold.
- [Phase 5K capability design](docs/PHASE5K.md) defines what Unified 2M should learn and how to test reasoning with unfamiliar information. [Skill and evidence map](docs/PHASE5K_MAP.md).
- [Phase 5J review-only candidate](docs/PHASE5J.md) records the forward replay rebuild, readiness results and unresolved decisions. Phase 6 remains on hold.
- [Phase 5H](docs/PHASE5H.md) records the earlier candidate, evidence and incident disclosure.
- [External memory, developmental worlds and frozen evaluation](docs/DEVELOPMENT_SYSTEMS.md) covers the local catalog, observation generator, shortcut audit and single-model battery.
- [Unified 2M model](docs/UNIFIED_2M.md) — one randomly initialized recursive model with working memory, pairwise features, read steering and three output routes
- [docs/STATUS.md](docs/STATUS.md) — **start here:** current best checkpoint, chance levels, stage-gate status, known gaps and next steps
- [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) — mission, scientific-purity invariants, and staged milestones
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — repository layout, core invariants, and RTX 3080 runtime rules
- [docs/SLM_BLUEPRINT.md](docs/SLM_BLUEPRINT.md) — locked v1.2 engineering & scientific blueprint
- [Unified 2M curriculum and training blueprint](docs/UNIFIED_2M_CURRICULUM.md) covers the proposed pilot, external library and frozen-weight generalization tests.
- [docs/M4_M5.md](docs/M4_M5.md) — opt-in associative retrieval, joint evidence reading and frozen 10M results
- [docs/M6_M7.md](docs/M6_M7.md) — bounded recursive reads, persistent sessions, CLI examples and 10M measurements
- [docs/STAGE3.md](docs/STAGE3.md) — checkpoint-selected M4–M7 architecture, matched continuation and entailment results
- [docs/M8.md](docs/M8.md) — eight-stage developmental curriculum, shuffled control and paired transfer results
- [docs/M9.md](docs/M9.md) — counterbalanced relational binding, memory controls and transfer tests
- [docs/M10.md](docs/M10.md) — cue switching, working memory and the three-seed comparison
- [docs/M11.md](docs/M11.md) — optional selective cooperation in the recursive core and paired evaluation
- [docs/M11_SWEEP.md](docs/M11_SWEEP.md) — matched M11 capacity sweep, controls and 2M scratch comparison
- [docs/M11_CUE_FIX.md](docs/M11_CUE_FIX.md) — corrected one-link opposition prompts, matched 10M reruns and per-fact memory keys
- [docs/M12.md](docs/M12.md) — cooperative and additive memory queries, fixed evidence and inference ablations
- [docs/M13.md](docs/M13.md) — five-seed replication of the M12 training gain and a mechanism screen
- [docs/M14_M16C.md](docs/M14_M16C.md) — grouping controls, one-link learning, label copying and development results
- [docs/M16D.md](docs/M16D.md) — frozen evidence selection, restart controls and the direct naming replay

## Local Checks
```powershell
npm test
ruff check .
pytest
```
To include CUDA / RTX 3080 tests locally:
```powershell
pytest -m ""
```
