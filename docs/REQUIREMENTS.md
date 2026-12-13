# Requirements

## Mission
`dev-slm` builds and evaluates a from-scratch, pure next-word-prediction Small Language Model family (**2M → 5M → 10M** inference parameters) trained on a single **RTX 3080 (10 GB, native Windows)** to pass developmental VB-MAPP verbal targets and **Mutual & Combinatorial Entailment** on the external, unmodified `entailment-lab` benchmark suite.

The full locked technical specification lives in [SLM_BLUEPRINT.md](./SLM_BLUEPRINT.md) (v1.2).

## Scientific Purity Invariants
1. **Zero external pretrained weights:** All models (`M0`, `M1`, `M2`, `M3`) train strictly from random initialization.
2. **Unmodified external benchmark:** `G:\entailment-lab` is imported strictly as a read-only evaluation harness and is never edited by `dev-slm`.
3. **Pure self-supervised pretraining:** Pretraining uses only Causal Next-Token Prediction (+ train-only `MTP k=4`) and Prefix-LM on developmental English + `entailment-lab`'s forward-only `word_prediction_corpus` (1–2% replay), with zero task-specific entailment supervision.
4. **True zero-leakage corpus filtering:** External developmental corpora are filtered offline to remove any sentence containing `|i - j| >= 2` derived pairs or inverse-ordered `(B, inv_cue, A)` paraphrases from all 53 held-out entailment chains.
5. **Equal-budget controlled ablations:** `M0` (dense baseline), `M1` (recursive `Prelude → Looped Core × R → Coda`), and `M2` (`M1` + Token-ID Episodic Memory) are compared at matched inference parameter counts (`2M / 5M / 10M`) and matched total training token budgets.
6. **`--no-premises` episodic purity & cross-suite transparency:** Under `--no-premises`, `M2` queries strictly its frozen pretraining episodic store (never `suite.train_premises`), and Entailment evaluations report both the official 53-chain score and the 48-chain strictly isolated subset.

## Staged Milestones
| Stage | Deliverable | Acceptance Gate |
| --- | --- | --- |
| **Stage 0** | Mini-factory scaffold & locked tier configs (`2M / 5M / 10M` + `M0`) | `policy-check.ts`, `npm test`, `ruff`, and exact param-count unit tests pass |
| **Stage 1** | Onset-invariant `V = 4096` BPE tokenizer + offline zero-leakage corpus sharder + `entailment-lab` Mode B/A adapter harness | All tokenizer invariance/prefix tests and 53-chain filter tests pass; dry-run eval produces valid JSON scorecard |
| **Stage 2** | `M0-2M` dense baseline + `M1-2M` recursive model (`Entry-Only LoRA`, `V_0`, `lerp`, `<reg_0..3>`, `Muon/AdamW`, WSD/EMA, `BS=1` CUDAGraph) | Full BPTT + checkpointed CE VRAM/throughput targets pass on RTX 3080; `M1-2M` beats `M0-2M` on 2–3 hop entailment |
| **Stage 3** | `M2-2M` Token-ID Episodic Memory (dedup BM25+Symbol/Dense store, 2-hop GPU pool, pre-RoPE chunked cross-attn + `[NULL_MEM]`) | `M2-2M` lifts `--no-premises` Reversal Curse & factual recall over `M1-2M` at equal training tokens |
| **Stage 4** | Scaling to `5M` and `10M` + Phase 2 `M3` (`MoR` / Context-Gated Diagonal LoRA) | Full 5-pillar scorecard across `2M → 5M → 10M` |
