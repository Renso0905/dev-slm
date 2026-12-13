# Architecture

Canonical technical specification: [SLM_BLUEPRINT.md](./SLM_BLUEPRINT.md) (v1.2).

## Repository Layout

```text
dev-slm/
  docs/
    REQUIREMENTS.md      # Mission, scientific-purity invariants, staged milestones
    ARCHITECTURE.md      # Module boundaries, runtime stack, testing discipline
    SLM_BLUEPRINT.md     # Locked v1.2 architecture, math, systems & eval spec
  dev_slm/
    config.py            # Locked 2M / 5M / 10M & M0-2M / M0-5M / M0-10M specs + exact param accounting
    tokenizer/           # (Stage 1) V=4096 onset-invariant BPE + ByteFallback
    data/                # (Stage 1) 53-chain zero-leakage filter, uint16 sharder, Prefix-LM/<reg> collator
    model/               # (Stage 2) M0 dense + M1 recursive Prelude/Core/Coda + checkpointed MTP CE
    memory/              # (Stage 3) Deduplicated BM25+Symbol/Dense episodic store + 2-hop pool
    train/               # (Stage 2) Muon + AdamW, WSD + EMA, RTX 3080 bf16 autocast trainer
    eval/                # (Stage 1) Read-only entailment-lab Mode B/A adapters & 5-pillar scorecard
  tests/                 # Fast CPU unit tests (default) + @pytest.mark.gpu local RTX 3080 tests
  reports/               # Compact JSON evaluation scorecards (tracked in git)
```

Heavy local artifacts (`data/`, `shards/`, `checkpoints/`, `stores/`, `runs/`) are strictly gitignored.

## Core Design Invariants
1. **Model Topology (`M1/M2`):** `Prelude → Looped Core × R → Coda` with tied factorized embeddings (`RMSNorm_emb(E @ P)` + scalar `logit_gain`), GQA (`head_dim = 64`), Pre-Norm `RMSNorm`, `QK-Norm`, `SwiGLU`, `V_0^local` Value Residual, contractive `lerp` anchor (`r >= 2`), `Entry-Only LoRA` (`r = 1`), and 4 reserved-vocab thinking-boundary tokens `<reg_0..3>`.
2. **Pre-RoPE Cross-Attention & `[NULL_MEM]` (`M2`):** `LOCAL` self-attention applies RoPE; chunked `[MEM]` cross-attention uses pre-RoPE `q_nope` against NoPE `k_mem_nope` plus a single learnable `k_null` (`v_null = 0`, bias `0`) and per-token causal `score(q_live, k_ep_live)` bias.
3. **Native Windows RTX 3080 (10 GB) Runtime:**
   - Master weights and optimizer states stay in `fp32` under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with explicit `weight.to(x.dtype)` in `F.rms_norm`.
   - Attention locks `SDPBackend.EFFICIENT_ATTENTION` with explicit GQA head expansion (never `enable_gqa=True`).
   - Training runs eager with per-loop activation checkpointing and checkpointed `4096`-token `MTP k=4` CE slices (`2.53 GB` peak VRAM at `10M, B=32, T=1024, R=8`); `torch.cuda.CUDAGraph` is used exclusively for `BS=1` inference/evaluation.

## Quality Control & Factory Integration
- `.github/workflows/ci.yml` delegates to `Renso0905/ai-factory/.github/workflows/project-ci.yml@v1`.
- CPU-only CI runs `npm ci`, `npm test`, `ruff check .`, and `pytest` (skipping `@pytest.mark.gpu` via `pyproject.toml`).
- Local RTX 3080 verification runs `pytest -m gpu` and full training/evaluation commands.
