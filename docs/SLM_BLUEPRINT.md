# Developmental SLM Blueprint — v1.2 Locked (Audit-Hardened, 2M → 5M → 10M)

> [!IMPORTANT]
> **North Star:** Build a from-scratch, pure next-word-prediction Small Language Model family (**2M → 5M → 10M** parameters) on a single **RTX 3080 (10 GB, native Windows)** in a dedicated sibling repo (`G:\dev-slm\`) that hits developmental VB-MAPP targets and **Mutual & Combinatorial Entailment** on [entailment-lab](file:///g:/entailment-lab/docs/REQUIREMENTS.md) without modifying the benchmark harness, using task-specific entailment supervision, or loading external pretrained weights.

---

## 1. Locked Core Architecture

### `Prelude → Looped Core × R → Coda` + Chunked Token-ID Episodic Memory + Adaptive Depth

```mermaid
flowchart LR
    T["Input Tokens (V=4096 BPE, T=1024) + Boundary &lt;reg_0..3&gt;"] --> EMB["Tied Factorized Emb: RMSNorm(E @ P)"]
    EMB --> PRE["Prelude Block (1 unique layer: Causal/Prefix-LM LOCAL / Bidir per-Unique-[MEM])"]
    PRE -->|"V_0^local (Attn V) + Contractive Lerp Anchor"| CORE
    PRE -->|"Sentence Spans (4-24 tok) + First-Read Novelty Gate"| MEM["Deduplicated Token-ID Store (BM25+Symbols + Dense)"]
    MEM -->|"1-Hop + 2-Hop Pool Re-encoded Once; K_mem/V_mem Projected Once + [NULL_MEM]"| CORE
    PRE --> CORE["Looped Core (1 shared block x R + Entry-Only LoRA + QK-Norm + Pre-RoPE Chunked MEM Cross-Attn)"]
    CORE -->|"Iterative Latent Refinement &amp; GPU Differentiable Multi-Hop (Full BPTT; Depth-Adaptive R)"| CORE
    CORE --> CODA["Coda Block (1 unique layer, LOCAL + &lt;reg&gt;)"]
    CODA --> HEAD["Tied Output Head: (Norm(h) @ P^T) @ E^T * gain (NTP + Train-Only Checkpointed MTP k=4)"]
```

### Fixed Micro-Architecture Invariants (Phase 1 Core)
- **Tokenizer:** Custom `V = 4096` **onset-invariant `BPE + ByteFallback`** with single-space-absorbing pre-tokenization across BOF, spaces, newlines, and colons, longest-match-first protection for all 10 relational symbols and messy delimiters, and strict case preservation (full spec in **Section 2**).
- **Tied, Factorized Embeddings (`E` & `P`):** Input token embedding `E` (`V × d_emb`) with a constant `d_emb / d_model = 0.25` ratio (`64 / 96 / 128`) projected to `d_model` via `P` (`d_emb × d_model`) and normalized via `x_0 = RMSNorm_emb(E[idx] @ P)`. The output head reuses `P^T` and `E^T` (`logits = ((RMSNorm_final(h) @ P^T) @ E^T) * logit_gain`, single scalar `logit_gain`), keeping embeddings **≤ 14%** of parameters with **zero norm tug-of-war** between input embeddings and logit temperature.
- **Attention, Pre-RoPE Cross-Attn & FFN:** Grouped-Query Attention (**GQA**, constant `head_dim = 64` across all tiers for Ampere Tensor Core efficiency), **SwiGLU**, **Pre-Norm RMSNorm**, and **QK-Norm** (`RMSNorm(head_dim)` on `Q` and `K` before RoPE, mandatory for stability across 8–12 recursion loops):
  - **Pre-RoPE `q_nope` / `k_nope` discipline:** `LOCAL` self-attention applies **RoPE** to `q_nope, k_nope`; `[MEM]` chunked cross-attention uses **pre-RoPE `q_nope`** against **NoPE `k_mem_nope`** (otherwise RoPE-rotated queries against unrotated `[MEM]` keys introduce position-dependent phase scrambling).
  - **Native Windows SDPA rule:** Standard Windows PyTorch wheels (`2.9.1+cu130`) do not compile `FLASH_ATTENTION` and runtime-disable `CUDNN_ATTENTION`, so `Core` uses **`SDPBackend.EFFICIENT_ATTENTION`**. **Never** pass `enable_gqa=True` to `F.scaled_dot_product_attention` (which silently disqualifies `EFFICIENT_ATTENTION` on Windows and forces slow $O(T^2)$ `MATH` fallback); always expand `K/V` heads (`unsqueeze(2).expand(...).reshape(B, H_q, ...)`) explicitly before SDPA.
  - **Fused `RMSNorm` rule under `autocast`:** With `fp32` master weights under `torch.amp.autocast('cuda', dtype=torch.bfloat16)`, explicitly cast `weight.to(x.dtype)` in `F.rms_norm(...)` so PyTorch dispatches to the fused CUDA RMSNorm kernel.
- **Bounded Value Residual (`ResFormer`) + Contractive Prelude Anchor:**
  - `Prelude` caches its **attention Value tensor** $V_0^{\text{local}} = W_{v,\text{pre}}(\text{RMSNorm}_1(x_0))$ (`[B, H_kv, T, 64]`). Every `Core` loop mixes $V_0^{\text{local}}$ into `LOCAL` values via a constrained per-KV-head gate $\alpha_h = \sigma(g_{\alpha,h}) \in (0, 1)$: $V_r = \alpha_h V_r + (1 - \alpha_h) V_0^{\text{local}}$. Retrieved `[MEM]` values come directly from bidirectional `Prelude` re-encoding.
  - Anchor loop inputs $r \ge 2$ to Prelude output $x_{\text{pre}}$ via a **per-channel contractive convex blend (`lerp`)** (skip on $r = 1$ where $h^{(0)} = x_{\text{pre}}$):
    $$h_{\text{in}}^{(r)} = (1 - \beta) h^{(r-1)} + \beta x_{\text{pre}}, \qquad \beta = 0.25\,\sigma(g_\beta) \in (0, 0.25)$$
    Initialized near $\beta \approx 0.10$ ($g_\beta \approx -0.4$), this keeps residual norm strictly bounded across $r = 2 \dots 12+$ and gives an effective horizon spanning 10+ loops without forcing `Core` to cancel additive drift.
- **Thinking-Boundary Register Workspace (`<reg_0..3>`, 4 Slots, Zero Leakage):**
  - Instead of fixed chunk-interval `REG_c` tokens (which suffer intra-chunk staleness on 98% of causal tokens, RoPE/NoPE phase mismatch, loss of `is_causal=True` fast SDPA, and train/eval topology mismatch), reserve **4 control tokens `<reg_0>..<reg_3>`** in `V = 4096` as uniform **thinking-boundary workspace slots**:
    - **Uniform pass-through:** `<reg_0..3>` enter `Embedding → Prelude → Core × R → Coda` like standard tokens (receiving `V_0`, `x_pre`, contiguous 1D RoPE, and full `is_causal=True` SDPA on Causal NTP steps—zero branching or mask hacks).
    - **Prefix-LM (25–30% steps) & `entailment-lab` Evaluation:** Placed immediately after the prompt prefix (`[0..P-1, <reg_0..3>, suffix]`). Both `Prelude` and `Core` apply the shared Prefix-LM mask (`0..P-1` bidirectional; `<reg_0..3>` and suffix causal), giving `<reg_0..3>` `4 × d_model` sequential scratchpad capacity and 4 distinct prompt+`[MEM]` attention reads per loop before scoring/generating after `<reg_3>`.
    - **Causal NTP (70–75% steps):** Insert `<reg_0..3>` at `2–4` natural clause/sentence boundaries (`.` / `?` / `\n`) per `1024`-token doc, masking cross-entropy targets to `-100` on `<reg_0..2>` predictions so the model never wastes probability mass emitting `<reg>` in prose while predicting the next real token cleanly from `<reg_3>`.
- **Entry-Only LoRA (`LoRA_entry` on Loop 1, Phase 1):**
  - Loop `1` applies `W_core + (alpha/r) * (B_entry @ A_entry)` (`r = 8 / 12 / 16` across 2M / 5M / 10M on all 7 Core linears, `B_entry = 0` init); materialize `W_1 = W_core + ΔW_entry` once per step (`< 2 MB` at 10M) for a single Tensor Core GEMM. Loops `2..R` run pure full-rank `W_core` (dropping redundant `LoRA_loop`, while unique **Coda** handles exit specialization on `LOCAL + <reg>`). Pre-merge `W_entry` into a static buffer at inference for zero LoRA runtime overhead.
- **Depth-Adaptive Inference Loops & Per-Loop KV Caching (Phase 1 Inference):**
  - Random-depth training ($R \sim \text{Uniform}[2, 8]$) enables scale-invariant early exit and test-time unrolling ($R = 10\text{–}12$) for 3-hop chains.
  - **Convergence metric:** Measure relative change strictly on the active final prediction position(s) (`<reg_3>` / `ANSWER:`, never averaged over prompt tokens):
    $$1 - \cos\!\left(h_{\text{active}}^{(r)},\, h_{\text{active}}^{(r-1)}\right) < \epsilon$$
  - **Mandatory safeguards & KV cache invariant:**
    1. Enforce $R_{\min} \ge 3$ loops and force $\ge 1$ extra loop after any high-relevance `[MEM]` hit so surface co-occurrence cannot trigger premature exit on double-`OPPOSITE_OF` traps.
    2. **Synchronous Prompt Prefill & Shared-Depth Choice Scoring:** Prompt tokens + `<reg_0..3>` run synchronously to `R_stop` (populating per-loop `(K^{(r)}, V^{(r)})` caches for `r = 1..R_stop`, plus Prelude's `(K_pre, V_pre)`—only `~3.4 MB` total at 10M, `T=512, R=12`). When scoring candidate choices in `episode.choices`, broadcast the shared prompt KV cache across all `N_choices <= 10` candidates and evaluate **all candidates at identical loop depth `R_stop`** so log-probabilities are never distorted by uneven stopping depths. For autoregressive generation (`Intraverbal`, `Sorting`), run decode steps up to `R_prefill` (prefilling prompt at `R_max` when needed).

### Accepted Phase 2 Upgrades (5M–10M, Added After Phase 1 Baselines Pass)
- **Mixture of Recursions (MoR):** Capacity-constrained top-$k$ token-level routing inside `Looped Core` with explicit KV-state freezing for exited tokens—easy syntactic tokens exit at $r = 1$ with zero `[MEM]` cross-attn, while hard reasoning tokens enter loops $2\text{–}8$ and trigger multi-hop episodic reads.
- **Context-Gated Diagonal LoRA (Parameter-Safe Dynamic Frame Operator):** Keep `A` and `B` static low-rank bases (`r = 8–16`) and use a tiny context hypernetwork (`d_model → r`, ~8k params) to predict an $r$-dim diagonal gate $g(x)$: $\Delta W(x) = B\,\text{diag}(g(x))\,A$.
- **2–4 Lane Hyper-Connections (Optional):** Token-local multi-lane residual mixing (<1% params) if narrow cores still show hop-overwrite interference.

---

## 2. Tokenizer Specification (`V = 4096` Onset-Invariant `BPE + ByteFallback`)

Hardened against `entailment-lab`'s messy arrays (`_MESSY_SEPARATORS`), all 10 relational operators (`RELATION_TO_SYMBOL`), Reading case sensitivity (`double-u` vs `W`/`w`), and Episodic Key consistency:

1. **Vocabulary Size & Backend:** `V = 4096` **`BPE` model with `ByteFallback`** (zero `<UNK>` tokens). Do **not** chain HuggingFace `ByteLevel` after `Metaspace` (which shatters `▁` into 3 UTF-8 bytes); apply our custom pre-tokenizer inserting `▁` (`U+2581`) directly into pieces passed to `BPE(byte_fallback=True)`.
2. **Single-Space-Absorbing, Onset-Invariant Pre-Tokenizer:**
   Naive regex splitting on ` +` wastes ~50% of `T = 1024` on standalone space tokens in normal prose, while standard `Metaspace` breaks after `\n` (`"ARRAY:\nwolf"`) and fragments multi-space runs (`"   wolf"`). Instead, tokenize left-to-right via the longest-match-first regex:
   ```text
   (>>|<<|!=|->|<-|⊃|⊂|=|>|<|--|//|\n| +|[A-Za-z]+|[0-9]|[^\sA-Za-z0-9])
   ```
   and normalize word/symbol onsets cleanly:
   - **Absorb 1 leading space into `▁`:** Whenever a space run `" "`×$k$ precedes an `[A-Za-z]+` word or protected relational symbol (`ONSET_SYMBOLS = {>>, <<, !=, ->, <-, ⊃, ⊂, =, >, <}`), emit `[" "*(k-1)]` (if $k > 1$) followed by `"▁" + token`—so `"The cat sat."` becomes `["▁The", "▁cat", "▁sat", "."]` (**zero wasted standalone spaces!**).
   - **Onset invariance without breaking contractions/compounds:** When `[A-Za-z]+` or an `ONSET_SYMBOL` appears at BOF, after `\n`, or after non-joining punctuation (`:`, `;`, `|`, `--`, `//`, etc.), also prefix `"▁" + token`. **Exception:** When immediately preceded by `[A-Za-z]+` + single internal `'` or `-` (`alpha'alpha` / `alpha-alpha`, e.g., `"can't"`, `"John's"`, `"double-u"`, `"pull-out"`), keep the trailing segment bare (`["▁double", "-", "u"]`, `["▁can", "'", "t"]`) so `"u"` in `"double-u"` never collides with standalone `" u"`.
   - **Prefix-free prompt/choice alignment:** Because `:` is isolated before BPE, every `entailment-lab` prompt ending in `"ANSWER:"` has `encode(prompt)` as an **exact token prefix** of `encode(prompt + " " + choice + "\n")`.
3. **Pinned Relational Symbols, Letters & Control Slots:** Reserve 16 control slots (`<bos>`, `<eos>`, `<pad>`, `<reg_0>..<reg_3>`, `<mem_start>`, `<mem_end>`, `<prefix_end>`, plus spare slots) and pin all 10 onset-normalized symbols (`▁=`, `▁>`, `▁<`, `▁>>`, `▁<<`, `▁!=`, `▁⊃`, `▁⊂`, `▁->`, `▁<-`) and all 52 case-sensitive onset letters (`▁A`–`▁Z`, `▁a`–`▁z`) as atomic single IDs alongside single digits (`0`–`9`). Never lowercase during normalization.
4. **Mandatory Tokenizer Unit Tests & Zero-Leakage Fit:** Fit BPE merges strictly on the developmental pretraining corpus (never on held-out eval items). Before training, assert:
   - `encode_word("firefighter") == encode_word(" firefighter") == encode_word("\nfirefighter")[-len_word:] == encode_word("   firefighter")[-len_word:]` (full token-tuple equality for both single- and multi-subword words).
   - All 10 relational symbols (`=`, `>>`, `!=`, `⊃`, `<-`, etc.) and all 52 letters (`A`–`Z`, `a`–`z`) tokenize to single invariant IDs across BOF, spaces, `\n`, and messy separators (`"   |  "`, `"  // "`, `"   ·   "`, `" ;  "`, `"   --  "`).
   - `"double-u"` splits into `["▁double", "-", "u"]` without firing `"▁u"`, and `encode(prompt)` is a strict prefix of `encode(prompt + " " + choice + "\n")` on every suite.

---

## 3. Exact 2M → 5M → 10M Scaling Ladder & Iso-Param `M0` Baselines

Constant tokenizer (`V = 4096`), `head_dim = 64`, `d_emb / d_model = 0.25`, and `d_ff` multiples of 64 across all tiers. Inference parameter counts below include **3 unique blocks + final norm**, **tied factorized embeddings (`V × d_emb + d_emb × d_model + RMSNorm_emb + logit_gain`)**, **Entry-Only LoRA** (`r = 8 / 12 / 16` on all 7 Core linears), **`W_q_mem` + `W_k_mem`** (`2 × d_model × 128`), **`[MEM]` segment emb + `k_null` (`2 × 64`) + `g_tau`**, and per-head/channel $\alpha, \beta$ gates (`<reg_0..3>` occupy 4 of the 16 reserved slots in `V = 4096`; train-only `MTP k=4` projections add `0.049M / 0.111M / 0.197M` and are discarded at inference):

| Tier | `d_model` | `d_emb` (tied) | `d_ff` (SwiGLU) | Heads (Q / KV, `d_h=64`) | 3 Unique Blocks | Emb + LoRA + Mem + Gates | **Inference Params** | Train (`+MTP`) | Effective Depth |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **2M** | 256 | 64 | 448 | 4 / 2 | 1.624M | 0.376M | **2.000M** | 2.050M | 4–12+ layers |
| **5M** | 384 | 96 | 896 | 6 / 2 | 4.279M | 0.606M | **4.886M** | 4.996M | 4–12+ layers |
| **10M** | 512 | 128 | 1472 | 8 / 2 | 8.753M | 0.871M | **9.624M** | 9.821M | 4–12+ layers |

*(Note: `M1` without episodic memory weights—`W_q_mem`, `W_k_mem`, `mem_seg_emb`, `k_null`, `g_tau`—uses `1.934M / 4.787M / 9.492M` inference params.)*

### Exact Iso-Parameter Dense Baselines (`M0`)
Each `M0` uses the exact same `V = 4096` tied factorized embeddings (`RMSNorm_emb` + `logit_gain`), `head_dim = 64`, Pre-Norm RMSNorm, QK-Norm, SwiGLU, `<reg_0..3>` boundary slots, and train-only `MTP k = 4` head (`+0.037M / +0.074M / +0.147M` discarded at inference) so `M0 → M1` cleanly isolates recursive shared depth:

| Baseline Tier | Layers (`L`) | `d_model` | `d_emb` | `d_ff` | Heads (Q / KV) | **Inference Params** |
| --- | ---: | ---: | ---: | ---: | :---: | ---: |
| **M0-2M** | 6 | 192 | 64 | 320 | 3 / 1 | **1.974M** |
| **M0-5M** | 8 | 256 | 96 | 480 | 4 / 2 | **4.945M** |
| **M0-10M** | 8 | 384 | 128 | 640 | 6 / 2 | **9.625M** |

*(Optional scientific reference: add one iso-FLOP 2M control—e.g., `L = 10` unshared blocks at `d = 256`—to separate weight-sharing regularization from raw compute depth.)*

> [!NOTE]
> **Scaling Transfer Discipline:** Because `d_ff / d_model` (`1.75 → 2.33 → 2.88`), `Q:KV` (`2 → 3 → 4`), and `d_key / d_model` (`0.50 → 0.33 → 0.25`) vary across tiers to keep 2M at 2.000M, do **not** rely on blind zero-shot $\mu$P transfer. Use `torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")` (or `"original"` width scaling) and run a short 2–3 point LR sweep when stepping up to 5M and 10M.

---

## 4. Token-ID Episodic Memory Specification

Moves high-entropy factual/premise storage out of the ~2 bits/parameter static weight ceiling and breaks the Reversal Curse under pure next-word prediction.

1. **Sentence-Aligned Segmentation, Deduplication & Novelty-Retained Store (Write):**
   - Segment strictly at **natural sentence/clause boundaries** (`.`, `!`, `?`, `\n`), supporting **4–24 token episodes** so short `entailment-lab` forward premises (`"park contains grove ."`, 5 tokens; `"bear is bigger than wolf ."`, 7 tokens) stay atomic.
   - **Deduplicate on canonical normalized token-ID sequence** and use **first-read / EMA-novelty surprise + corpus IDF rarity** for retention/eviction—**never** a blind rolling FIFO, which would evict early `word_prediction_corpus` facts (`2,030` sentences) after a few million tokens while re-writes are blocked by low surprise on replay! A bounded store of `256k–512k` deduplicated sentences occupies only `~140 MB` (`Token-IDs + bf16 k_ep_index` + sparse BM25 postings) and keeps unique high-IDF developmental facts permanently without special-casing benchmark files.
   - **Hybrid BM25/IDF + Dense Index:**
     - **Whole-Word + Symbol + Compound Lexical Index:** Index reconstructed content words, **hyphenated compounds (`double-u`, `pull-out`)**, AND **all 10 protected relational symbols (`=`, `>`, `<`, `>>`, `<<`, `!=`, `⊃`, `⊂`, `->`, `<-`)** (never strip non-alpha relational symbols!), ranked by BM25/IDF + dense cosine so high-frequency hub words (`park`, `bear`, `tree`) never flood results.
     - **Asymmetric Dense Projectors (`W_k_mem`, `W_q_mem`: `d_model → 128`):** Separate projections bridging `Prelude` episode space (`k_ep_live = W_k_mem(masked_mean(x_ep))`) and `Core` loop query space (`q_live = W_q_mem(h)`). Refresh cached `k_ep_index` every `2,000–5,000` steps (`< 1.5s` for `256k` episodes on RTX 3080) and blend `0.7 BM25 + 0.3 dense` early in Phase 1b, annealing to `0.5 + 0.5`.
2. **Zero-Leakage Chunked Candidates, Live Key Recomputation & `[NULL_MEM]` Cross-Attention (Read):**
   - **Strict Causal Candidate Pool (`C = 64`, `16` chunks at `T = 1024`):**
     - On **Causal NTP**, chunk $c$ (`[cC, (c+1)C)`) retrieves its candidate pool **strictly from prefix tokens $< cC$** (`max(0, cC - 64):cC`)—never from tokens inside chunk $c$ (zero future leakage!).
     - On **Prefix-LM & `entailment-lab` Eval**, query strictly from the **trailing query window** (`max(0, P - 48):P`) of the prompt prefix so 5-shot `teach_episodes` demonstrations never drown out the active test episode (`SAMPLE:`, `CUE:`).
   - **Deduplicated Bidir `Prelude` + Once-Per-Pass KV Projection:** Deduplicate unique `(batch_item, episode_id)` across each microbatch **before** running bidirectional `Prelude` (`+ mem_seg_emb`), saving `2×–3×` Prelude FLOPs. Precompute `[MEM]` `k_mem, v_mem` (`Core`'s `W_k, W_v` after `QKNorm_k`, **NoPE**) **ONCE outside `for r in range(R):`** (handling Loop 1 `ΔW_entry` cleanly once per unique episode), eliminating `(R - 1)/R = 87.5%` of `[MEM]` KV projection FLOPs across `R = 8` loops!
   - **Per-Token Causal Bias + `[NULL_MEM]` Slot in Chunked `EFFICIENT_ATTENTION`:**
     - Keep `Core`'s SwiGLU FFN strictly on `LOCAL + <reg>` (zero FFN over `[MEM]`).
     - Reshape **pre-RoPE `q_nope`** by chunk (`[B * n_chunks, H_q, C, 64]`) and attend to chunk `[MEM]` KV (`[B * n_chunks, H_q, K_mem + 1, 64]`, where the extra slot is **1 learnable `k_null` with `v_null = 0` and bias `0`**).
     - Compute **per-token causal bias** `score(q_live^(r)[b,t], k_ep_live) = tau * cos(q_live^(r)[b,t], k_ep_live)` with bounded learnable $\tau = \tau_{\max}\sigma(g_\tau)$ ($\tau_{\max} = 10.0$), broadcast across each episode's tokens (`[B * n_chunks, 1, C, K_mem + 1]`), and add directly to `SDPA` `attn_mask`. Combine `o_loc + o_mem` before `W_o`. Because `v_null = 0`, irrelevant memories cleanly collapse `o_mem → 0` while `W_q_mem` and `W_k_mem` always get exact non-degenerate gradients.
3. **Cumulative Multi-Hop Retrieval (GPU Training vs. Eval):**
   - **Training (`0` CPU sync stalls):** In the async dataloader, pre-fetch a **`P <= 8` (`<= 96` tokens) 2-hop candidate pool** per chunk (`4` 1-hop hits from `< cC` + `4` 2-hop bridge episodes linked via high-IDF content nouns in the top-2 1-hop hits, e.g. `"park contains grove ."` $\xrightarrow{\text{grove}}$ `"grove contains tree ."`). Re-encode all `P <= 8` candidates once via `Prelude`, and run `q_live^(r) = W_q_mem(h^{(r-1)})` on GPU across loops `r = 1..R`—training `Core` end-to-end to emit a Loop-2 query for hop-2 bridge facts!
   - **Inference (`BS = 1`, `K_ep = 6` buffer):** Loop 1 retrieves top-6 episodes from prompt tail + `q_1`. Loop $r \ge 2$ retains the **top-3 highest-attended prior-hop episodes** (never dropping premises mid-way through a 3-hop `A→B→C→D` chain!) alongside **3 newly fetched episodes** queried by `q_r` + high-IDF non-stopword/non-relation-verb tokens attended in Loop $r-1$.
4. **Anti-Copy-Shortcut & Fair-Budget Guards:**
   - Exclude the current document/local window from retrieval during NTP training.
   - Apply **30–50% Memory Dropout** during training so base weights master grammar, relational operators, and reading.
   - **Equal-Budget Two-Stage Warmup:** Warm up base recursive weights on plain NTP for the first `15%` of tokens (`mem_dropout = 1.0`), then activate episodic reads/writes for the remaining `85%` **within the exact same total training token budget** as `M0` and `M1`.

---

## 5. Training Objective, Optimizer, RTX 3080 Systems & Developmental Curriculum

- **Workspace Layout & Hardware/Kernel Stack (Native Windows, RTX 3080 10 GB):**
  - **Dedicated sibling repo:** Implement inside **`G:\dev-slm\`** (canonical blueprint at `G:\dev-slm\docs\SLM_BLUEPRINT.md`), importing `G:\entailment-lab` strictly as an unmodified external evaluation harness.
  - **Master Precision & Autocast:** Store all master weights and optimizer states in **`fp32`** (`<= 160 MB` total at 10M—never pure `bf16` weights, which stall small LR updates!) and run forward/backward under `torch.amp.autocast('cuda', dtype=torch.bfloat16)` with explicit `weight.to(x.dtype)` in `F.rms_norm`.
  - **Locked Kernel & CUDA Graph Split:**
    - **Training (`B = 32, T = 1024`, `32,768` tok/step):** Use eager PyTorch + **`EFFICIENT_ATTENTION` (expanded GQA heads)** + **per-loop activation checkpointing** (`use_reentrant=False`) + **checkpointed `4096`-token chunked CE** (`MTP k=4`). **Do NOT** apply `torch.cuda.CUDAGraph` / `make_graphed_callables` to training backward: `EFFICIENT_ATTENTION` backward fails stream capture (`cudaErrorStreamCaptureInvalidated`) on Windows PyTorch `2.9.1+cu130`, and `B=32, T=1024` is already compute-bound (`~97k tok/s` and **`2.53 GB` peak VRAM** at `10M, R=8` vs `6.21 GB` without checkpointed CE—fitting cleanly inside Windows WDDM's `~7.7 GB` free headroom; fall back to `B=16 × 2` grad accum if testing `R=10–12`).
    - **Inference / Evaluation (`BS = 1`, bucketed `T = 128/256/512/1024`):** Capture **`torch.cuda.CUDAGraph`** over `Core` steps (`EFFICIENT_ATTENTION` forward succeeds cleanly inside CUDA Graph capture and cuts `2M T=256 R=10` Core latency by **`11.35×`**, from `9.04 ms` to `0.80 ms`).
- **Sequence Length & Full BPTT:**
  - Lock **`max_seq_len = 1024`** (`16 × 64`-token chunks) so Mode B 5-shot `LRFFC` (~300–400 tok) and 3-shot `VP-MTS L3C` 80-word sorting (~500–600 tok) fit cleanly inside trained RoPE positions.
  - Sample $R \sim \text{Uniform}[2, 8]$ and run **full BPTT through all $R$ loops** with per-loop `torch.utils.checkpoint(..., use_reentrant=False)` (`R > 2`) so `LoRA_entry`, `<reg_0..3>`, and Loop 1 retrieval keys receive exact end-to-end gradients.
- **Pretraining Objective (100% Pure Self-Supervised Word Prediction):**
  - **Primary (70–75% steps):** Causal NTP (with 2–4 `<reg_0..3>` boundary thought insertions per doc, target `-100` on `<reg_0..2>`) + **MTP ($k = 4$)** via 3 lightweight train-only projections (`d_model → d_emb`, weight $\lambda_{\text{mtp}} = 0.1\text{–}0.3$, discarded at inference) using **checkpointed chunked CE** (`4096`-token slices in `fp32`). Apply identically to `M0` and `M1–M3`.
  - **Secondary (25–30% steps):** **Prefix-LM** (random prefix `0..P-1` bidirectional, followed by `<reg_0..3>`, then causal suffix `P+4..T`). Mask **both NTP and MTP losses strictly to targets inside the causal suffix (`t + j >= P + 4`)** so bidirectional prefix tokens never leak into MTP targets.
- **Optimization & Guardrails:**
  - **`torch.optim.Muon`** (PyTorch `2.9+`) strictly for full-rank 2D hidden matrices—**always split `W_q, W_k, W_v` and `W_gate, W_up`** before Newton-Schulz orthogonalization (never fuse GQA `QKV` or `Gate+Up`!), using `adjust_lr_fn="match_rms_adamw"` (or `"original"` with 10×–100× smaller decoupled weight decay).
  - **`torch.optim.AdamW`** for `E`, `P`, `LoRA_entry`, `W_q_mem / W_k_mem`, `k_null`, `mem_seg_emb`, `MTP` heads, norms, and $\alpha / \beta / \tau / \text{gain}$ scalars.
  - **WSD (Warmup-Stable-Decay)** schedule + **EMA** (short cooldown window during final decay). **Over-training budget:** 500M–2B tokens (matched equally across `M0`, `M1`, `M2`).
- **Developmental Pretraining Corpus (Zero-Leakage + Explicit Replay):**
  - Clean developmental English ordered simple → complex (BabyLM / CHILDES, TinyStories, Simple English, phonics/alphabet text, multi-paragraph entity narratives) + `entailment-lab`'s forward-only `word_prediction_corpus` (**2,030 sentences / 19,474 words / ~25k tokens** across all 6 suites).
  - **Explicit Replay Ratio (1–2%):** Interleave `word_prediction_corpus` at 1–2% of tokens so `Reading L3A/3B` (`aitch ↔ H/h`, `double-u ↔ W/w`) and `SYMBOL_COORDINATION_CHAINS` (`⊃ ↔ contains`) aren't washed out by 1B general tokens.
  - **True Zero-Leakage Paraphrase Filter:** Beyond `assert_entailment_disjoint`, run a **sentence/window-level co-occurrence & inverse-relation filter** over external corpora removing any sentence containing `|i - j| >= 2` derived pairs or inverse-ordered `(B, inv_cue, A)` paraphrases from all **53 held-out entailment chains** (including symbol-word pairs like `!=..contrary` and `smaller..less`).
  - **Cross-Suite Contamination Transparency:** Note that `entailment-lab`'s unmodified `lrffc` `word_prediction_corpus` naturally contains `|i - j| >= 2` co-occurrences for **5** of the 53 held-out chains (`hier_bakery`, `hier_clinic`, `coord_ocean`, `hier_orchard`, `temp_bread_life`). Report both the official **53-chain** Entailment score and the **48-chain strictly isolated subset** (plus an `entailment`-only corpus control) so cross-suite lexical co-occurrence is never confused with multi-hop derivation.
- **From-Scratch Self-Distillation (Optional Phase 2):**
  - Distill soft logits from our from-scratch **10M** ($R = 12$) model into **2M / 5M** students—preserving zero external pretrained weights.

---

## 6. Phased Ablation Ladder & `entailment-lab` Evaluation Protocol

| Stage | Model Variant | Core Hypothesis Tested |
| --- | --- | --- |
| **M0** | Iso-Param Dense Transformer (`L=6/8`, `<reg_0..3>`, same `MTP k=4`) | Floor across 2M / 5M / 10M |
| **M1** | `Prelude → Looped Core × R → Coda` + `Entry-Only LoRA` + `V_0` Value Residual + Contractive Lerp Anchor + `<reg_0..3>` + Depth-Adaptive Inference ($R_{\min} \ge 3$) | Does shared recursive depth + adaptive test-time unrolling unlock 2–3 hop Combinatorial Entailment & cut opposite-trap errors at iso-parameters? |
| **M2** | M1 + **Token-ID Episodic Memory** (Deduplicated BM25+Symbol/Dense store, bidir Prelude re-encode, once-per-pass KV, `[NULL_MEM]`, per-token `q_live` bias, GPU 2-hop pool) | Does episodic memory break the Reversal Curse (`--no-premises`) and lift 2M–10M factual/relational mastery at equal training tokens? |
| **M3** | M2 + **MoR (capacity-constrained top-$k$ routing)** and/or **Context-Gated Diagonal LoRA** (5M–10M) | Do per-token adaptive recursion and diagonal frame gating beat uniform depth + `Entry-Only LoRA` on wall-clock & accuracy? |

### Evaluation Protocol (Official Benchmark Purity + Diagnostic Separability)
- **Official Choice Scoring (`VP-MTS`, `LRFFC`, `Reading`, `Entailment`) — Mode B (`episode.prompt` Directly):**
  - Evaluate on raw `episode.prompt` (tested with `include_premises=True` and `--no-premises`) using **3–5 rung-matched shots from `teach_episodes`** in-context (and/or a separate reported track using brief LoRA adaptation strictly on `teach_episodes` per [REQUIREMENTS.md](file:///g:/entailment-lab/docs/REQUIREMENTS.md)).
  - **Rung- & MET-Matched Shot Selection:**
    - `Entailment`: select shots strictly from **`suite.met_warmup_chain_ids` `teach_episodes`** matched by `entailment_kind` (`mutual` vs `combinatorial`) and `frame` where available (never injecting held-out forward premises into few-shot prompts under `--no-premises`). For `include_premises=True`, report both `chain_id`-matched premise selection (direct parity with [ollama_reference.py](file:///g:/entailment-lab/entailment_lab/models/ollama_reference.py)) and blind multi-hop lexical premise retrieval over `train_premises`.
    - `VP-MTS`: match `match_type` (`identical` incl. identical-priority trap vs `non_identical`). `Reading`: match `letter_case` (`3A` / `3B`). `LRFFC`: match `presentation` (`PASSAGE` vs `ARRAY`) and `cue_kind`.
  - **Prefix-Free Boundary Scoring:** Score each candidate `choice` in `episode.choices` via **unnormalized chain-rule log-probability sum including the exact prompt-matched trailing boundary token**—appending **`"\n"`** (`prompt + " " + choice + "\n"`) on newline-delimited few-shot prompts (or `<eos>` only on `<eos>`-terminated LoRA-adapted episodes), evaluated at identical `R_stop` via shared prompt KV cache. Never use length-normalized mean or omit the trailing boundary token (which systematically biases prefix pairs like `"frog"` vs `"froglet"`).
- **Diagnostic Cloze Probe (Mode A — Non-Official Ablation Only):**
  - Render natural English cloze templates (`"wolf is smaller than {choice} ."`) strictly as a diagnostic probe to separate latent relational knowledge from `TASK:`/`ARRAY:` instruction-following friction; never report Mode A as an official score.
- **`--no-premises` Episodic Purity Invariant:**
  - Under `--no-premises`, `M2` **must never** index `suite.train_premises` at eval time; it may query strictly the frozen Episodic Store populated organically during pretraining reading.
- **VP-MTS Unmodeled Sorting (`L3A–3C`, Max 3-Shot `teach_episodes`):**
  - Note `vpmts_sort` provides `3` clean `teach_episodes`. Report three clearly separated adapters: (1a) **Static `E` Lexical Clustering** (baseline), (1b) **Within-Prompt Contextual Embedding Clustering** (subword-pooled representations extracted directly from `episode.prompt` + exact equal-size Hungarian/balanced K-means matching satisfying [sorting.py](file:///g:/entailment-lab/entailment_lab/vpmts/sorting.py)), and (2) **End-to-End Generative Sorting** (logging raw valid rate and `constrained_repairs`).
- **Intraverbal (`L2A–3D`):**
  - Direct autoregressive generation conditioned on **rung/schema-matched** `teach_episodes` (`3B` passage, `3C` 8+ word description, `3D` topic, `2A–3A` fill-in/QA).
- **5-Pillar Scorecard:** Theoretical FLOPs **and** RTX 3080 wall-clock tokens/sec (`BS=1` w/ CUDAGraph & `BS=32`), VRAM footprint, official rung mastery (plus 48-chain isolated Entailment + opposite-trap/lure error rates), training GPU-hours, and test-time depth extrapolation ($R = 8 \to 12$).

---

## 7. Locked Decisions: Accepted vs. Rejected / Deferred

### Accepted (Locked into Blueprint)
| Mechanism | Target Phase | Integration Summary |
| --- | --- | --- |
| **Depth-Adaptive Inference Loops + Per-Loop KV Cache** | **Phase 1 (2M–10M)** | Active-token scale-invariant early exit ($R_{\min} \ge 3$), synchronous prefill KV cache, identical `R_stop` across choices, and test-time unrolling ($R = 10\text{–}12$) with contractive lerp anchor. |
| **Thinking-Boundary Register Slots (`<reg_0..3>`)** | **Phase 1 (2M–10M)** | 4 reserved-vocab control tokens placed at prefix boundary $P$ (Prefix-LM/Eval) & sentence boundaries (Causal NTP), preserving `is_causal=True` SDPA, contiguous RoPE, and zero train/eval mismatch. |
| **Entry-Only LoRA (`LoRA_entry`)** | **Phase 1 (2M–10M)** | Adapts Loop 1 entry (`W_core + ΔW_entry` fused per step); drops redundant `LoRA_loop`; pre-merged at inference for zero runtime overhead. |
| **Token-ID Episodic Memory (Pre-RoPE Chunked Cross-Attn)** | **Phase 1 — M2 (2M–10M)** | Deduplicated novelty+IDF store, BM25+Symbol/Dense index, 2-hop GPU candidate pool, deduplicated bidir `Prelude`, once-per-pass `K_mem/V_mem`, `[NULL_MEM]` slot, and per-token causal `q_live` bias. |
| **Checkpointed Chunked CE + Fused `RMSNorm` + `BS=1` CUDAGraph** | **Phase 1 (2M–10M)** | Eliminates `2.15 GB` MTP logit spike (`10M` peak `2.53 GB`), keeps `F.rms_norm` fused under `fp32` master/`bf16` autocast, and accelerates `BS=1` eval `11.35×`. |
| **Mixture of Recursions (MoR)** | **Phase 2 — M3 (5M–10M)** | Capacity-constrained top-$k$ token routing inside `Looped Core` with KV freeze; skips episodic reads on easy syntactic tokens while allocating deep loops to reasoning tokens. |
| **Context-Gated Diagonal LoRA** | **Phase 2 — M3 (5M–10M)** | Parameter-light ($\sim 8\text{k}$) diagonal gate $B\,\text{diag}(g(x))\,A$ modulating static low-rank frame operators across the 5 RFT frames. |

### Rejected / Deferred (Explicitly Excluded from 2M–10M)
| Mechanism | Status | Reason |
| --- | --- | --- |
| **Training `CUDAGraph` / `make_graphed_callables` w/ `EFFICIENT_ATTENTION`** | **Rejected (2M–10M)** | Crashes stream capture (`cudaErrorStreamCaptureInvalidated`) on `EFFICIENT_ATTENTION` backward, breaks `checkpoint` + dynamic `R ~ [2, 8]`, and `B=32, T=1024` is already compute-bound. |
| **Chunk-Interval `REG_c` Tokens** | **Rejected (2M–10M)** | Replaced by `<reg_0..3>` boundary tokens; `REG_c` causes intra-chunk staleness on 98% of NTP tokens, breaks `is_causal=True`/RoPE, and mismatches Prefix-LM/eval prompt boundaries. |
| **Truncated BPTT ($k = 2\text{–}4$)** | **Rejected (2M–10M)** | Starves `LoRA_entry`, early `<reg>` states, and Loop 1 retrieval keys of gradients; full BPTT + per-loop + CE slice checkpointing uses only `2.53 GB` VRAM at 10M. |
| **Redundant `LoRA_loop` / Full Weight-Generating Hypernets** | **Rejected (2M–10M)** | `LoRA_loop` is redundant with shared `W_core`; full LoRA-generating hypernets need 2M–16M params (replaced by `Entry-Only LoRA` and diagonal gating). |
| **Mixture of Experts (MoE)** | **Rejected (2M–10M)** | Starves `d_ff` width inside a 2M–10M total budget and adds routing instability. Revisit only at 50M–200M+ total / 10M active. |
| **Classic Coconut Latent Reasoning** | **Rejected** | Requires supervised CoT-to-latent curriculum fine-tuning (violates pure NTP) and duplicates depth-wise `Looped Core` recursion. |
| **Continuous Depth Batching** | **Deferred (Serving Only)** | Unnecessary scheduling overhead at 2M–10M on a single RTX 3080. Revisit only for high-concurrency serving or 100M+ models. |
| **SATS, `zip2zip++`, Stacked `H-Net`/`DLCM`** | **Rejected (2M–10M)** | Sequence compression jitter hurts exact symbol/letter tasks (`Reading`, `VP-MTS`); activation sparsity hurts dense polysemantic small models. |
| **BitNet 1.58-bit / Pure SSMs (Mamba-only)** | **Rejected (2M–10M)** | No wall-clock gain for 4–20 MB `bf16` models on RTX 3080; pure SSMs lag Attention on exact copying, identical traps, and episodic lookup. |
