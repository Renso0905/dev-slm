# Developmental SLM: as-built reconstruction blueprint

This document describes the system exactly as the code stood at commit `2b90d14` (December 2026, branch
`task/32-phase0-2m-pairwise`). It is written so that an engineer could rebuild the tokenizer, corpus, model,
memory systems, training loops, inference path and evaluation harness from scratch and arrive at the same
numbers.

`docs/SLM_BLUEPRINT.md` (v1.2) is the original **planned** design. It is kept as history. Where the two disagree,
this document and the code win. Section 18 lists the departures. Sections 19 and 20 are the exceptions to "as
built": section 19 records a proposed three-output Coda, and section 20 lists candidate Prelude upgrades. Neither
is implemented.

Conventions used below:

- `d` is `d_model`, `V` the vocabulary size, `T` the sequence length, `B` the batch size, `R` the number of
  Core loops, `H_q` / `H_kv` the query and key/value head counts, `Dh = 64` the head width.
- "Initialized N(0, s)" means a normal distribution with standard deviation `s`.
- File paths are relative to the repository root. Python is run as `.venv\Scripts\python.exe`.
- Numbers quoted for runs come from `runs/*/train_summary.json` and the shard manifests.

---

## Contents

1. [System overview](#1-system-overview)
2. [Runtime and hardware](#2-runtime-and-hardware)
3. [Tokenizer](#3-tokenizer)
4. [Corpus and data pipeline](#4-corpus-and-data-pipeline)
5. [Collator and token layouts](#5-collator-and-token-layouts)
6. [The model](#6-the-model)
7. [Episodic memory (M2/M3)](#7-episodic-memory-m2m3)
8. [Higher memory systems and readers (M4 to M13)](#8-higher-memory-systems-and-readers-m4-to-m13)
9. [Context, caching and inference execution](#9-context-caching-and-inference-execution)
10. [Losses](#10-losses)
11. [Optimizer and schedule](#11-optimizer-and-schedule)
12. [Pretraining trainer](#12-pretraining-trainer)
13. [Continuation trainer](#13-continuation-trainer)
14. [Evaluation](#14-evaluation)
15. [Tools above the model](#15-tools-above-the-model)
16. [Files and formats](#16-files-and-formats)
17. [Reproduction recipe](#17-reproduction-recipe)
18. [Departures from v1.2 and known gaps](#18-departures-from-v12-and-known-gaps)
19. [Planned addition: three-output Coda (M14 and M15)](#19-planned-addition-three-output-coda-m14-and-m15)
20. [Candidate upgrades: Prelude and loop input](#20-candidate-upgrades-prelude-and-loop-input)
21. [Appendix: constant table](#21-appendix-constant-table)

---

## 1. System overview

### 1.1 What the system is

`dev-slm` is a family of very small language models (about 2M and 10M parameters at inference) trained from
random initialization on roughly 600M tokens of simple English. The research question is whether a small
recurrent-depth transformer with an explicit token-level episodic memory can learn relational reasoning
(mutual and combinatorial entailment) that a dense transformer of equal size cannot. The external yardstick is
the `entailment-lab` benchmark, run in its "Mode B" setting (no premises supplied, no session history). The
benchmark repository at `G:\entailment-lab` is read-only and is never modified.

Three hard rules shape every component:

1. **No external weights.** Every parameter starts random. No teacher model, no pretrained embeddings.
2. **No task supervision.** Training is next-token prediction (plus self-supervised auxiliaries). No entailment
   labels are ever used as targets.
3. **Zero leakage.** Every external sentence passes a filter that removes any sentence that could teach one of
   the 53 held-out benchmark chains (section 4.2). Generated text uses vocabulary disjoint from all benchmark
   suites.

A fourth rule applies to experiments: arms that are compared must see equal training token budgets.

### 1.2 Layered view

```
                          ┌──────────────────────────────────────────────────────────┐
  ABOVE THE MODEL         │ Workbench UI (dev_slm/ui) · interact CLI · session CLI    │
                          │ Readers: Legacy(M3) · RecursiveReader(M6) · Session(M7)   │
                          │ Eval backend (TorchSlmEvalBackend) · Mode B adapters      │
                          │ Scorecards · full_eval · teach-adapt LoRA · diagnostics   │
                          └───────────────▲───────────────────────────▲──────────────┘
                                          │ prompts / choices         │ retrieval
                          ┌───────────────┴──────────────┐  ┌─────────┴──────────────┐
  THE MODEL               │ RecursiveSLM                  │  │ Episodic memory         │
                          │  Embed → Prelude → Core×R →   │◄─┤  TokenIdEpisodicStore   │
                          │  Coda → FinalNorm → tied head │  │  (BM25 + dense keys)    │
                          │  + chunked [MEM] cross-attn   │  │  AssociationGraph (M4)  │
                          │  + KV cache / CUDA graphs     │  │  evidence groups (M5)   │
                          └───────────────▲──────────────┘  │  EpisodeJournal (M7)    │
                                          │ batches          └─────────▲──────────────┘
                          ┌───────────────┴──────────────────────────────┴────────────┐
  BELOW THE MODEL         │ Trainer (pretrain, Stage 2) · Continuation trainer (M8–M13)│
                          │ Collator (causal / prefix-LM / FIM) · memory batcher       │
                          │ Async prefetcher · NorMuon + CautiousAdamW · WSD · EMA     │
                          │ uint16 shards · ref-NLL u8 files · frequency floor table   │
                          │ prepare_corpus: HF streams + procedural generators +       │
                          │ zero-leakage filter + WPC replay · DevelopmentalTokenizer  │
                          └────────────────────────────────────────────────────────────┘
```

### 1.3 Repository map

| Path | Role |
|---|---|
| `dev_slm/config.py` | `RecursiveSlmConfig`, `DenseSlmConfig`, tier presets, exact parameter accounting |
| `dev_slm/architecture.py` | `build_reader` (memory policy selection) |
| `dev_slm/tokenizer/pretokenizer.py`, `bpe.py` | Onset/caps pre-tokenizer and the BPE wrapper `DevelopmentalTokenizer` |
| `dev_slm/data/prepare_corpus.py` | Corpus streaming, cleaning, mixing, WSD phases, sharding |
| `dev_slm/data/leakage_filter.py` | 53-chain zero-leakage filter |
| `dev_slm/data/procedural_relations.py`, `procedural_qa.py` | Procedural relational worlds and plain-English QA |
| `dev_slm/data/sharding.py` | `MemmapShardDataset` |
| `dev_slm/data/collator.py` | `DevelopmentalCollator` (causal NTP with registers, prefix-LM, FIM) |
| `dev_slm/data/rho_weights.py` | Self-RHO reference NLL scoring and the frequency-floor table |
| `dev_slm/data/curriculum.py`, `binding.py`, `cue_contrast.py`, `cue_diverse.py` | Continuation curricula (M8, M9, M10) |
| `dev_slm/model/layers.py` | Norm, RoPE, embedding, `TransformerBlock`, chunked CE loss |
| `dev_slm/model/recursive.py` | `RecursiveSLM`, KV cache, memory encoding, losses, CUDA-graph runners |
| `dev_slm/model/dense.py` | `DenseBaselineLM` (M0) |
| `dev_slm/model/cooperation.py` | M11 `CooperativeBranch`, M12 `ReadUpdate`, M13 controls |
| `dev_slm/model/context_field.py` | M7 `ContextField`: the semantic gravity context field (bounded KV cache with mass-weighted wells) |
| `dev_slm/memory/store.py` | `TokenIdEpisodicStore`, BM25 index, retrieval, store builder |
| `dev_slm/memory/batcher.py` | `EpisodicMemoryBatch`, packing, training pools, sleep and memory-copy batches, prefetcher |
| `dev_slm/memory/association.py` | M4 `AssociationGraph`, M5 `evidence_groups` |
| `dev_slm/memory/journal.py` | M7 SQLite `EpisodeJournal` |
| `dev_slm/train/trainer.py` | Pretraining and Stage 2 trainer and CLI |
| `dev_slm/train/optim.py` | NorMuon, CautiousAdamW, hybrid wrapper, WSD schedule, cooldown EMA |
| `dev_slm/train/continuation.py` | Matched continuation trainer and the 2M from-scratch arm |
| `dev_slm/eval/*` | Eval backend, readers, adapters, scorecards, diagnostics, experiment drivers |
| `dev_slm/ui/` | Zero-dependency HTTP workbench |
| `tests/` | CPU tests (`pytest -m "not gpu"`) and GPU tests (`@pytest.mark.gpu`) |

### 1.4 The end-to-end pipeline in one paragraph

Text from four Hugging Face corpora plus two procedural generators is cleaned, filtered for leakage, mixed by
token share into three curriculum phases, tokenized with a custom 8,192-entry BPE, and written as uint16 shards.
An episodic store of short sentences (4 to 24 tokens) is built from the shards and indexed with BM25. A reference
checkpoint scores every shard token to produce per-token reference losses (Self-RHO). The trainer streams
1,025-token windows, turns each batch into one of three layouts (causal with register tokens, prefix-LM, or
fill-in-the-middle), attaches retrieved memory to about half of the steps after a warm-up, samples a loop depth `R` in
[2, 8], and optimizes next-token plus multi-token prediction with deep supervision, a register JEPA loss and a
retrieval InfoNCE loss. Pretraining (500M tokens) is followed by Stage 2 (100M tokens, more prefix-LM and memory
copy) and a 512-step continuation curriculum. Evaluation prompts the model with the benchmark item, retrieves
from the store, and scores each answer choice by summed log-probability at a fixed depth.

---

## 2. Runtime and hardware

| Item | Value |
|---|---|
| Target GPU | NVIDIA RTX 3080 10 GB, native Windows 11 (WDDM) |
| Python | 3.11 or newer (project venv `.venv`) |
| PyTorch | 2.9 or newer; the Windows wheel used is 2.9.1+cu130 |
| Other runtime packages | `numpy`, `scipy` (sparse BM25 matrix), Hugging Face `tokenizers` |
| Optional | `datasets` (only for streaming corpora), `entailment_lab` (benchmark, read-only) |
| Precision | bf16 autocast for forward and backward; fp32 master weights; losses, softmaxes over memory and depth, and key normalization in fp32 |
| Attention kernel | `F.scaled_dot_product_attention` restricted to `SDPBackend.EFFICIENT_ATTENTION` on CUDA. GQA heads are expanded explicitly (`expand_kv_heads`), never with `enable_gqa` |
| Tests | `pytest` with `addopts = -m 'not gpu'`; ruff line length 120 |
| Determinism helpers | `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1` in the experiment drivers |

Memory-heavy steps use activation checkpointing (per Core loop when `R > 2`, per CE slice of 4,096 tokens, per
256-episode slice of the memory encoder) so that the 10M model trains at batch 16 × 1,024 tokens with a peak of
about 3.5 GB.

---

## 3. Tokenizer

The tokenizer (`DevelopmentalTokenizer`) wraps a Hugging Face `tokenizers` BPE model. Its distinctive part is a
custom Python pre-tokenizer that runs before BPE. The current tokenizer is `shards/dev500m_v3_v8k/tokenizer.json`
with `V = 8192`. The code default (`VOCAB_SIZE`) is still 4,096; every current run passes 8,192.

### 3.1 Vocabulary layout

| IDs | Tokens | Use |
|---|---|---|
| 0 | `<bos>` | Beginning of sequence (rarely used; documents are separated by `<eos>`) |
| 1 | `<eos>` | End of every document |
| 2 | `<pad>` | Padding (memory episodes, generation batches) |
| 3–6 | `<reg_0>` … `<reg_3>` | Register tokens (section 5) |
| 7 | `<mem_start>` | Reserved |
| 8 | `<mem_end>` | Reserved |
| 9 | `<prefix_end>` | Reserved |
| 10 | `<ctrl_10>` | FIM sentinel |
| 11 | `<caps>` | Caps-shift marker (older tokenizers named it `<ctrl_11>`; `uses_caps_shift` is true only if `<caps>` exists) |
| 12–15 | `<ctrl_12>` … `<ctrl_15>` | Reserved so later phases never need a new tokenizer |
| 16–271 | `<0x00>` … `<0xFF>` | Byte-fallback tokens |
| 272–8191 | Initial alphabet, then learned merges | — |

### 3.2 Pre-tokenization

The pre-tokenizer splits text with this regex (longest match first):

```
(>>|<<|!=|->|<-|⊃|⊂|=|>|<|--|//|\n| +|[A-Za-z]+|[0-9]|[^\sA-Za-z0-9])
```

The ten **protected relational symbols** are `>> << != -> <- ⊃ ⊂ = > <`. They are the symbols the benchmark uses.

Rules applied to the regex pieces, in order:

1. **Onset marker.** Every ASCII alphabetic word and every protected symbol is emitted with the onset marker
   `▁` (U+2581) in front. This happens at the start of text, after a newline, after punctuation, and after a
   space. The result is that `cat` has one spelling (`▁cat`) wherever it occurs.
2. **Space absorption.** A run of spaces in front of an onset target gives up exactly one space to the onset. A
   single space disappears (`"The cat"` → `▁The ▁cat`). A run of `n > 1` spaces leaves a piece of `n − 1` spaces
   (`"   wolf"` → `"  "`, `▁wolf`). Spaces before punctuation stay as their own piece.
3. **Caps shift.** An ALL-CAPS ASCII word of length ≥ 2 becomes `<caps>` followed by the lowercase word
   (`ANSWER` → `<caps> ▁answer`). Single capital letters stay as they are (`▁A`).
4. **Internal joins.** In `alpha'alpha` or `alpha-alpha`, the trailing word is emitted without the onset
   (`can't` → `▁can ' t`; `double-u` → `▁double - u`). This stops the `u` in `double-u` colliding with `▁u`.
5. Digits are single characters. Newlines are their own pieces.

Pieces are joined with a `\u0000` sentinel. The backend pre-tokenizer is `Split("\u0000", behavior="removed")`,
so BPE merges never cross a piece boundary. `<caps>` pieces are removed from the training stream (the token is
registered as a special token) so BPE never learns merges inside it.

Decoding rebuilds bytes from `<0xNN>` tokens, keeps `<caps>` so that it can re-uppercase the next word, and runs
`detokenize_pieces`, which removes onset markers, restores the absorbed spaces and applies caps.

### 3.3 BPE training

- Model: `BPE(byte_fallback=True)`.
- Trainer: `BpeTrainer(vocab_size=V, min_frequency=2, special_tokens=[16 controls, 256 byte tokens],
  initial_alphabet=[▁, \n, space, ·, ⊃, ⊂, 0–9, A–Z, a–z, all ASCII punctuation])`.
- Training text: for the three-phase corpus, one shared tokenizer is fitted on 50,000 documents sampled from the
  phase-B mix (with procedural worlds) plus the replay corpus. All phases and Stage 2 reuse it.

### 3.4 Pinned merges and the exact vocabulary size

After training, `_ensure_pinned_merges` guarantees that the following strings each exist as **one** token:

- `▁` + each of the 10 protected symbols,
- `▁A` … `▁Z` and `▁a` … `▁z`,
- the delimiters `--`, `//`, and runs of 2, 3 and 4 spaces.

It inserts any missing merge pairs and then removes the lowest-priority learned merges (never controls, byte
tokens, alphabet entries or pinned merges) until the vocabulary is exactly `V`.

### 3.5 Encode and decode API

| Call | Behavior |
|---|---|
| `encode(text, add_bos=False, add_eos=False)` | Pre-tokenize, join with sentinel, BPE encode |
| `encode_word(w)` | IDs of one word or symbol as it appears mid-sentence |
| `decode(ids, skip_special_tokens=True)` | Bytes, caps and onsets restored |
| `bos_id`, `eos_id`, `pad_id`, `reg_ids` | 0, 1, 2, (3, 4, 5, 6) |
| `boundary_token_ids` | IDs of `.`, `?`, `!`, `\n` |

---

## 4. Corpus and data pipeline

Entry point: `python -m dev_slm.data.prepare_corpus`. It produces a directory of uint16 shards plus
`tokenizer.json` and a manifest.

### 4.1 Sources and cleaning

| Source | Stream |
|---|---|
| TinyStories | Hugging Face, streamed |
| SimpleStories | Hugging Face, streamed |
| Simple English Wikipedia (20231101) | Hugging Face, streamed, wiki markup stripped |
| FineWeb-Edu (sample-10BT) | Hugging Face, streamed |
| Procedural relational worlds | `ProceduralRelationalWorldGenerator` (section 4.3) |
| Plain-English QA | `PlainEnglishQAGenerator` (Stage 2 only) |
| WPC replay | `entailment-lab`'s word-prediction corpus, regrouped (section 4.4) |

Each HF stream uses a shuffle buffer of 2,000. Cleaning fixes common mojibake, maps Unicode punctuation (curly
quotes, dashes, ellipses) to ASCII and optionally strips wiki markup. Every external document then goes through
the leakage filter at sentence level (`filter_document`); generated documents are checked whole
(`is_safe_document`) and regenerated (up to 16 tries) if any sentence fails.

### 4.2 Zero-leakage filter

`ZeroLeakageParaphraseFilter` holds the 53 held-out chains (a snapshot in `HELD_OUT_CHAIN_SPECS`, replaced by a
live import of `entailment_lab` when available). Each chain has an id, a frame, an inverse relation and 3 or 4
ordered nodes. The frames are coordination (19 chains, 9 symbolic and 10 word), comparative (10), opposition (8),
hierarchical (8) and temporal (8).

For each sentence the filter extracts lowercase alphabetic words and protected symbols in order, and for every
chain with at least two nodes present:

1. **Combinatorial leak.** If two present nodes are two or more positions apart in the chain (`|i − j| ≥ 2`),
   the sentence is dropped. Such a sentence would state a derived relation directly.
2. **Mutual-inverse leak.** If the sentence contains an inverse cue for the chain's relation (for example
   `smaller`, `less`, `<` for SMALLER_THAN; `after`, `later`, `next`, `<-` for AFTER) and an adjacent pair
   appears in reverse order (`nodes[i+1]` before `nodes[i]`), the sentence is dropped.

The cue sets are `INVERSE_RELATION_CUES` in `leakage_filter.py`. Five chains (`hier_bakery`, `hier_clinic`,
`coord_ocean`, `hier_orchard`, `temp_bread_life`) co-occur naturally in the benchmark's own replay corpus. The
"isolated 48-chain" metric excludes them.

Measured drop counts on the current corpus: phase A 4,661 of 5.78M sentences, phase B 10,204, phase C 1,941.

### 4.3 Procedural generators

Both generators draw words from fixed candidate lists minus a banned set: every alphabetic word in any
`entailment-lab` suite (VP-MTS, sorting, LRFFC, intraverbal, reading, entailment) and every node of the 53
chains (`collect_entailment_lab_banned_words`).

**Relational worlds** (`ProceduralRelationalWorldGenerator`, config `seed=42`, chain length 3–5):

- World kinds and weights: coordination 0.15, comparative 0.19, opposition 0.20, hierarchical 0.14,
  temporal 0.12, list conjunction 0.12, symbol indirection 0.08.
- Each world states adjacent premises (`otter means the same as badger.`), adds distractor premises, shuffles
  them (probability 0.7 in the coordination renderer), optionally appends up to four derived statements, and
  usually (probability 0.8 for coordination) adds a question block with four options formatted as a numbered list (40%), bullets (15%) or a messy delimited array
  (45%, delimiters such as `" | "`, `"  // "`, `" · "`).
- `latent_hop_prob` (0.20/0.45/0.65 by phase) omits the derived statements so the answer must be inferred.
- `multi_turn_prob` (0.20/0.40/0.55 by phase) bundles 2–3 worlds of one kind separated by blank lines.
- Symbol indirection maps invented code words (`kora`, `velo`, …) to letters with case.
- Generated text never pairs protected symbols with English relation words and never uses the benchmark's
  `TASK:` / `ARRAY:` headers.

**Plain-English QA** (`PlainEnglishQAGenerator`, `seed=101`): single fact 0.25, two-hop 0.25, opposite 0.17,
comparison 0.17, counting 0.16. Output is `Passage: … Question: … Answer: …`, with the passage header omitted 25%
of the time, a second question 35% of the time and a full-sentence answer 28% of the time.

### 4.4 Replay of the word-prediction corpus

`load_entailment_lab_word_corpus_grouped` regroups the benchmark's unmodified word-prediction corpus into topic
documents. Premises of held-out chains (adjacent facts only, which the benchmark itself publishes) are repeated
three times and spaced at least 1,536 tokens apart per chain so that no window contains two premises of the same
chain. Replay share is 1.0% / 1.5% / 2.5% by phase and 2% in Stage 2.

### 4.5 Mixing and the three-phase curriculum

Sources are interleaved by **token deficit**: the next document comes from the source furthest below its target
token share. Every document ends with `<eos>`. Two percent of tokens go to validation.

`--build-wsd-curriculum` writes three phase directories with one shared tokenizer, aligned with the WSD learning
rate schedule:

| Phase | Token share | TinyStories | SimpleStories | SimpleWiki | FineWeb-Edu | Procedural | Replay | latent hop | multi-turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A (warm-up and stable start) | 20% | 0.35 | 0.35 | 0.20 | 0.05 | 0.05 | 0.010 | 0.20 | 0.20 |
| B (stable) | 60% | 0.10 | 0.20 | 0.25 | 0.27 | 0.18 | 0.015 | 0.45 | 0.40 |
| C (decay) | 20% | 0.05 | 0.10 | 0.22 | 0.28 | 0.35 | 0.025 | 0.65 | 0.55 |

Actual `dev500m_v3_v8k` (seed 42, `V = 8192`): phase A 98.0M train / 2.0M val, phase B 294.0M / 6.0M,
phase C 98.0M / 2.0M tokens.

Stage 2 corpus `dev100m_v3_v8k_stage2` (seed 4242, 98.0M train tokens): SimpleStories 0.147, SimpleWiki 0.167,
FineWeb-Edu 0.176, procedural 0.147, plain-English QA 0.343, replay 0.02.

### 4.6 Shards

Shards are flat little-endian `uint16` arrays (`train_0000.bin`, …, `val_0000.bin`), at most 50M tokens each.
`MemmapShardDataset` memory-maps them and serves non-overlapping windows of `T + 1 = 1,025` tokens (window `i`
of a shard starts at `i × 1025`). Windows ignore document boundaries; `<eos>` marks them inside the window.

### 4.7 Self-RHO reference losses and the frequency floor

`python -m dev_slm.data.rho_weights --checkpoint … --shard-dir … --out-dir …` scores each shard with an earlier
**own** checkpoint (default `R = 2` for speed, windows of 1,025, batch 32) and writes `<shard>.ref_nll.u8`: one
byte per token, NLL quantized at 0.05 nat (`round(clip(nll, 0, 12.75) × 20)`), aligned 1:1 with the shard.
`ref_nll_meta.json` records the vocabulary size; the trainer refuses a mismatch.

`build_token_freq_floor_table` builds a `[V]` weight table from up to 10M sampled tokens:
`floor = clip((median_p / p)^0.25, 0.25, 1.50)`. It then pins to at least 1.0 all control tokens, all ten
protected symbols, all 52 letters (bare and with a leading space) and 31 relational words (`bigger`, `smaller`,
`same`, `opposite`, `before`, `after`, `inside`, `contains`, `not`, `letter`, …).

Both feed the weighted loss in section 10.2.

---

## 5. Collator and token layouts

`DevelopmentalCollator.collate_batch` picks one layout **per batch** (all rows share it):
FIM with probability `fim_prob`, prefix-LM with probability `prefix_lm_prob`, otherwise causal NTP.
Pretraining uses 0.10 / 0.15; Stage 2 uses 0.15 / 0.25.

Every layout produces `input_ids [B, T]`, `ntp_labels [B, T]`, `mtp_labels [B, 3, T]` (horizons t+2, t+3, t+4),
an optional `[T, T]` boolean allow-mask, `prefix_len`, and per-token reference NLL and floor weights aligned to the
labels. The ignore index is −100.

### 5.1 Causal NTP with registers

The four register tokens `<reg_0..3>` are inserted as a block after 2 to 4 randomly chosen clause boundaries.
A boundary is the **last** token of a run of `. ? ! \n :` tokens, chosen from positions 4 to
`T − 4·4 − 4`. If there are too few boundaries, evenly spaced positions are used.

```
… the fox ran home . <reg_0> <reg_1> <reg_2> <reg_3> Then it slept …
```

- Targets that are register tokens are ignored (the model is never asked to predict a register).
- `<reg_3>` predicts the next real token. MTP targets are ignored at positions holding `<reg_0..2>` and wherever
  the MTP target is itself a register.
- Attention is plain causal (no mask tensor).

The registers give the recurrent core scratch positions at natural boundaries and are the anchor for the JEPA
and InfoNCE losses in prefix-LM batches.

### 5.2 Prefix-LM

A prefix length `P` is drawn uniformly in `[min_p, T − min_p − 4]` with `min_p = min(64, max(8, T/8))` (64 at
`T = 1024`). The row is laid out as:

```
[ window[0:P]  (bidirectional) ][ <reg_0> <reg_1> <reg_2> <reg_3> ][ window[P:…]  (causal) ]
  positions 0 … P−1               positions P … P+3                   positions P+4 … T−1
```

- Allow-mask: `allow[i, j] = (j ≤ i) or (i < P and j < P)`. Registers and the suffix are causal and see the whole
  prefix.
- Labels start at position `P + 3` (`<reg_3>` predicts the first suffix token). Nothing in the prefix is
  supervised.
- Optional sentence shuffling inside the prefix (`prefix_sentence_shuffle_prob`, 0 in all reference runs).

### 5.3 Prefix-FIM (span infilling)

Same `P` and mask as prefix-LM. A span of 4–24 tokens is cut from the prefix region and replaced by the sentinel
`<ctrl_10>`. The suffix begins with the removed span, then the sentinel, then the text that follows the prefix:

```
prefix:  win[0:s] <ctrl_10> win[s+L : P−1+L]
regs:    <reg_0..3>
suffix:  win[s : s+L] <ctrl_10> win[P−1+L : …]
```

All supervised suffix tokens are disjoint from the prefix, so there is no copying shortcut. **Memory is always
disabled on FIM batches** so a removed span can never come back through retrieval.

### 5.4 Masks and dtypes

Allow-masks are converted to additive masks (0 where allowed, −inf elsewhere) in the activation dtype. A
`[T, T]` mask is shared by the batch (FIM and prefix-LM draw one `P` per batch for this reason).

---

## 6. The model

### 6.1 Architecture at a glance

```
ids ─► TiedFactorizedEmbedding ─► x0
x0  ─► Prelude block ───────────► x_pre, v0          (v0 = Prelude's sensory V before mixing)
                     ┌──────────────────────────────────────────────────────────────┐
loop r = 0           │ h_in = x_pre                                                  │
                     │ Core(h_in, entry LoRA on, memory K/V "entry", V0 residual)    │
loop r = 1 … R−1     │ h_in = LoopAttnRes([x_pre, last ≤4 loop outputs])             │
                     │ Core(h_in, ctx-gated LoRA, memory K/V "core", V0 residual)    │
                     └──────────────────────────────────────────────────────────────┘
h_R ─► Coda block ─► FinalNorm ─► tied head (P_inᵀ then Eᵀ) × logit_gain ─► logits
```

There are exactly three transformer blocks: Prelude, Core and Coda. The Core's weights are shared across all
loops. Only the Core reads episodic memory. The model runs `R` loops chosen per call (training: uniform in
[2, 8]; evaluation: usually 8, range 3–12).

### 6.2 Configuration and validation

`RecursiveSlmConfig` fields (defaults in brackets):

- Shape: `tier`, `d_model`, `d_emb`, `d_ff`, `n_q_heads`, `n_kv_heads`, `lora_rank`, `head_dim [64]`,
  `vocab_size [4096]`, `max_seq_len [1024]`.
- Memory: `use_episodic_memory [True]`, `mem_chunk_size [64]`, `mem_key_dim [128]`, `use_null_mem_bias`.
- Auxiliary: `num_register_slots [4]`, `mtp_aux_heads [3]`, `use_reg_jepa`.
- Depth: `r_train_min [2]`, `r_train_max [8]`, `r_eval_min [3]`, `r_eval_max [12]`.
- Positional: `rope_fraction [1.0]`.
- Relational value head: `relational_kv_heads [0]`, `relational_num_symbols [32]`.
- LoRA variants: `use_context_gated_lora`.
- Tier-1 upgrades: `use_gated_attention`, `use_canon_layers`, `canon_kernel_size [4]`, `use_loop_attn_res`,
  `loop_attn_res_window [4]`.
- Reader policy: `memory_policy ["legacy" | "m4_m7"]`, `memory_calls [4]`.
- M10 working memory: `wm_rounds [0]`, `wm_dim [64]`, `wm_heads [4]`, `wm_ff_dim [96]`, `wm_exchange`.
- M11/M12: `scn_percent [0]`, `scn_mode ["dynamic"]`, `read_mode ["off"]`.

`validate()` enforces: `4·d_emb = d_model`; `64·n_q_heads = d_model`; `d_ff % 64 = 0`; `n_q % n_kv = 0`;
rotary dimension even and in [2, 64]; `0 ≤ relational_kv_heads < n_kv_heads`; M12 requires episodic memory with
WM and SCN off; SCN requires WM off; `scn_percent` must be a key of the layout table.

### 6.3 Tiers

Recursive tiers (`RECURSIVE_TIERS` keys `2M`, `5M`, `10M` are the plain M1/M2 models; M1 is the same with
`use_episodic_memory=False`):

| Tier | d | d_emb | d_ff | H_q / H_kv | LoRA r | V | Extras | Inference params | Training params |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| 2M | 256 | 64 | 448 | 4 / 2 | 8 | 4096 | memory | 2,000,388 | 2,049,540 |
| 5M | 384 | 96 | 896 | 6 / 2 | 12 | 4096 | memory | 4,885,764 | 4,996,356 |
| 10M | 512 | 128 | 1472 | 8 / 2 | 16 | 4096 | memory | 9,624,068 | 9,820,676 |
| M3-5M | 384 | 96 | 896 | 6 / 2 | 12 | 4096 | M3 extras (below) | 4,879,364 | 5,137,412 |
| M3-10M | 512 | 128 | 1472 | 8 / 2 | 16 | 4096 | M3 extras | 9,616,900 | 10,075,652 |
| **M3-10M-V8K** (reference) | 512 | 128 | 1408 | 8 / 2 | 16 | 8192 | M3 extras + G1 gated attention + Canon k=4 + Loop-AttnRes W=4 | **9,868,292** | 10,327,044 |
| **M3-2M-V8K** | 256 | 64 | 320 | 4 / 2 | 8 | 8192 | same as M3-10M-V8K | **1,969,412** | 2,084,100 |

"M3 extras" are: learnable null-memory bias, train-only register JEPA predictor, partial RoPE (`rope_fraction
0.75`, 48 rotary channels), one relational KV head with 32 symbols, and context-gated LoRA. All M3 tiers have
episodic memory on.

Dense M0 baselines (`DENSE_BASELINES`):

| Tier | Layers | d | d_emb | d_ff | H_q / H_kv | V | Inference params | Training params |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| M0-2M | 6 | 192 | 64 | 320 | 3 / 1 | 4096 | 1,973,633 | 2,010,497 |
| M0-2M-V8K | 5 | 192 | 64 | 320 | 3 / 1 | 8192 | 1,952,641 | 1,989,505 |
| M0-5M | 8 | 256 | 96 | 480 | 4 / 2 | 4096 | 4,945,409 | 5,019,137 |
| M0-10M | 8 | 384 | 128 | 640 | 6 / 2 | 4096 | 9,625,345 | 9,772,801 |

The M3-10M-V8K optimizer split is Muon 8,421,376, AdamW with decay 838,656 and AdamW without decay 1,067,012
parameters (these include the training-only MTP heads and JEPA predictor). With the M11 branch, M3-2M-V8K grows to
1,983,412 parameters at 50% (dynamic or dense mode) and 1,989,492 at 100%.

### 6.4 Embedding and tied output head

`TiedFactorizedEmbedding(V, d_emb, d)` owns three tensors and a scalar:

| Tensor | Shape | Init |
|---|---|---|
| `E` (`emb.weight`) | `[V, d_emb]` | N(0, 1/√d_emb) |
| `P_in` (`p_in.weight`) | `[d, d_emb]` | N(0, 1/√d_emb) |
| `emb_norm.weight` | `[d]` | ones |
| `logit_gain` | `[1]` | 1.0 |

```
embed(ids)           = RMSNorm_emb( E[ids] @ P_inᵀ )                       # [B, T, d]
project_logits(h)    = ( (h @ P_in) @ Eᵀ ) · logit_gain                   # [B, T, V]
project_logits(h, W) = ( (h @ Wᵀ) @ Eᵀ ) · logit_gain    for MTP head W ∈ [d_emb, d]
```

The output head reuses `P_in` transposed and `E`, so the vocabulary costs `V·d_emb` once. Each of the three MTP
heads is its own `Linear(d, d_emb)` (N(0, 1/√d)) that replaces `P_in` on the output side only.

### 6.5 Normalization and positions

- **FastRMSNorm(dim)**: `F.rms_norm(x, (dim,), weight.to(x.dtype), eps=1e-6)`, weight initialized to ones.
- **Rotary embedding**: `theta = 10000`, `rotary_dim = round(64 · rope_fraction)` (64 for plain tiers, 48 for
  M3 tiers). `inv_freq[i] = theta^(−2i / rotary_dim)`. Channels are rotated in interleaved even/odd pairs:
  `out_even = x_even·cos − x_odd·sin`, `out_odd = x_even·sin + x_odd·cos`, re-interleaved. The last
  `64 − rotary_dim` channels pass through unrotated. The cos/sin cache is built for `max_seq_len` and rebuilt
  when a call needs a longer range (`offset + seq_len`).
- RoPE is applied to local attention Q and K only. **Memory keys and the memory query are not rotated** (NoPE).

### 6.6 The transformer block

One class, `TransformerBlock`, implements the Prelude, the Core, the Coda and every M0 layer. Its seven
"Muon" matrices are kept strictly split so Newton–Schulz orthogonalizes each one on its own:

| Linear | Shape (in → out) |
|---|---|
| `wq` | `d → H_q·64` |
| `wk` | `d → H_kv·64` |
| `wv` | `d → (H_kv − H_rel)·64` (sensory heads only) |
| `wo` | `H_q·64 → d` |
| `w_gate`, `w_up` | `d → d_ff` |
| `w_down` | `d_ff → d` |

All seven are initialized N(0, 1/√in), with `wo` and `w_down` at half that. Optional parts:

| Part | Parameters | Init |
|---|---|---|
| QK-norm | `q_norm`, `k_norm`: RMSNorm over 64 | ones |
| G1 gated attention | `w_attn_gate: d → H_q` | N(0, 1/√d) |
| Relational heads | `w_rel_sym: d → H_rel·32`; `rel_sym_bank [H_rel, 32, 64]` | N(0, 1/√d); N(0, 1/√64) |
| Canon-A, Canon-C | depthwise `Conv1d(d, d, k=4, groups=d, bias=False)` | N(0, 0.02/√k) |
| Entry LoRA (Core only) | `lora_a[name] [r, in]`, `lora_b[name] [out, r]` for all 7 linears | A Kaiming-uniform (a=√5), B zeros |
| Context gate (Core only) | `w_ctx_gate: d → r` | N(0, 0.02/√d) |
| M11 branch | `CooperativeBranch` (section 8.6) | output zeros |
| M12 branch | `ReadUpdate` or control (section 8.7) | output zeros |

**Applying a linear** (`_apply_linear(x, name, use_entry_lora, ctx_gate)`):

```
if lora_rank == 0:            y = x @ Wᵀ
elif use_entry_lora:          y = x @ (W + B·A)ᵀ                 # loop 1; can be pre-merged for inference
elif ctx_gate is not None:    y = x @ Wᵀ + ((x @ Aᵀ) ⊙ g) @ Bᵀ   # loops 2..R, per-token diagonal LoRA
else:                         y = x @ Wᵀ
```

The same `A`, `B` pair serves both roles: the full low-rank update on loop 1, and a token-gated diagonal
version on later loops. The LoRA scale is 1.0.

**Forward pass** (`forward_cached`), for input `x [B, Tq, d]`:

```
h      = n1(x)
h      = h + CanonA(h)                         # if enabled; causal depthwise conv, masked by token_mask
g      = 0.25·tanh(h @ W_ctxᵀ)                 # Core loops 2..R only, else None
q      = q_norm( lin(h, "wq") ).view(B, Tq, H_q, 64)        # "q_nope"
k      = k_norm( lin(h, "wk") ).view(B, Tq, H_kv, 64)
v_sens = lin(h, "wv").view(B, Tq, H_kv − H_rel, 64)
if v0 given:  v_sens_mixed = α ⊙ v_sens + (1 − α) ⊙ v0[:, :H_sens]     # V0 value residual, sensory heads only
v_rel  = softmax(h @ W_relᵀ over 32 symbols) @ rel_sym_bank            # relational heads, never V0-mixed
v      = concat(v_sens_mixed, v_rel)                                   # [B, H_kv, Tq, 64]
q_r, k_r = RoPE(q, offset), RoPE(k, offset)
k_full, v_full = concat(past_k, k_r), concat(past_v, v)               # KV cache
o_loc  = SDPA(q_r, expand(k_full), expand(v_full), mask)              # causal, offset-causal or explicit mask
if memory:                                                             # Core only
    q_m  = M12.steer(q, read_state) if M12 else q                     # pre-RoPE query
    o_mem = SDPA(q_m, K_mem, V_mem, additive_bias)                    # per chunk, see 7.9
    read_state = M12(q_m, o_mem, read_state)
    o = o_loc + o_mem
o      = o ⊙ sigmoid(h @ W_gateᵀ)  per head                           # G1 gate, if enabled
x      = x + lin(o, "wo")
h2     = n2(x);  h2 = h2 + CanonC(h2)
g2     = 0.25·tanh(h2 @ W_ctxᵀ)                                        # loops 2..R only
f      = SiLU(lin(h2, "w_gate")) ⊙ lin(h2, "w_up")
x      = x + lin(f, "w_down")
x      = x + SCN(h2, f)                                                # M11, if enabled
return x, v_sens (pre-mix, if asked), present_kv, present_conv
```

Mask selection inside SDPA: an explicit allow-mask (prefix-LM, FIM, memory encoder) always wins and disables
`is_causal`; with a cache and `Tq > 1` a causal offset mask is built; with a cache and `Tq = 1` no mask is used;
otherwise `is_causal=True`.

Canon state: each conv keeps the last `k − 1 = 3` input columns (`[B, d, 3]`) so cached decoding continues the
convolution exactly. `conv_end_pos` lets the caller pick which columns to keep (used by bucketed CUDA graphs and by
scoring at a fixed prompt end).

### 6.7 Prelude

The Prelude is one `TransformerBlock` with no LoRA, no relational head, no memory, no SCN and no M12. It is
called with `return_v0=True`, so it returns its output `x_pre` and its **sensory value projection before any
mixing** `v0 [B, H_sens, T, 64]`. The Prelude is also the encoder for memory episodes (section 7.8), the dense
query encoder (7.10) and the word-embedding probe (`embed_words`).

Section 20 lists four candidate upgrades for the Prelude and the loop input: a loop-path norm, per-loop identity,
a depth-change measurement and two more Canon positions. None is implemented.

### 6.8 Core recursion

The Core block is applied `R` times with shared weights. Per loop `r` (0-based):

| Loop | Input `h_in` | LoRA | Memory K/V | Context gate |
|---|---|---|---|---|
| `r = 0` | `x_pre` | entry LoRA (`W + BA`) | `k_mem_entry`, `v_mem_entry` (projected with entry LoRA) | off |
| `r ≥ 1` | `LoopInput(x_pre, recent states)` | diagonal LoRA gated per token | `k_mem_core`, `v_mem_core` | on |

Every loop receives `v0` and the value-residual gate `α = sigmoid(g_alpha)` (`g_alpha [H_sens]`, initialized 0,
so α starts at 0.5).

**Loop input.** With Loop-AttnRes (all V8K tiers), the input to loop `r ≥ 1` is a softmax over depth:

```
S       = stack([x_pre, h_{r−W}, …, h_{r−1}], dim=2)     # [B, T, M, d], M ≤ 1 + W, W = 4
scores  = depth_norm(S) · w_depth_q                       # fp32, [B, T, M]
h_in    = Σ_m softmax(scores)_m · S_m                     # computed in fp32, cast back
```

`w_depth_q [d]` starts at zero, so the first steps average the sources uniformly. Without Loop-AttnRes the input
is a lerp toward the Prelude output: `h_in = (1 − β)·h_{r−1} + β·x_pre`, with `β = 0.25·sigmoid(g_beta)` and
`g_beta [d]` initialized to −0.4.

**Memory bias query.** The memory attention bias for loop `r` is computed from `h_in` (section 7.9).

**Early exit** (inference only, when `adaptive_eps` is given): after at least `r_min` loops (default
`r_eval_min = 3`), stop when `1 − cos(h_r[active_pos], h_{r−1}[active_pos]) < eps` for every row. The reference
evaluation uses fixed depth (no early exit).

### 6.9 Coda, final norm and logits

The Coda is one plain `TransformerBlock` (like the Prelude). Then `hidden = final_norm(coda(h_R))` and
`logits = project_logits(hidden)`. The Coda and final norm are also run on the midpoint loop state for deep
supervision (section 10.3).

A proposed **three-output Coda** would add a learned router and a pointer into the retrieved evidence, so the
model could also copy one source token or a 2–12 token span instead of only generating. It is not implemented;
section 19 specifies it.

### 6.10 Model-level parameters

| Parameter | Shape | Init | Purpose |
|---|---|---|---|
| `g_alpha` | `[H_sens]` | 0 | V0 residual gate |
| `w_depth_q`, `depth_norm` | `[d]`, `[d]` | 0, ones | Loop-AttnRes (or `g_beta [d]` = −0.4 without it) |
| `w_q_mem`, `w_k_mem` | `d → 128` each | N(0, 1/√d) | Memory query and key projections |
| `mem_seg_emb` | `[d]` | 0 | Added to every memory token state |
| `k_null` | `[H_kv, 64]` | N(0, 1/√64) | Key of the null memory slot |
| `g_tau` | scalar | −0.4 | Memory bias temperature `τ = 10·sigmoid(g_tau)` (≈ 4.0 at init) |
| `null_mem_bias` | scalar | 2.0 | Logit bias of the null slot (M3) |
| `final_norm` | `[d]` | ones | — |
| `mtp_heads` | 3 × `d → d_emb` | N(0, 1/√d) | Train-only |
| `jepa_pred` | `d → d` | N(0, 1/√d) | Train-only (M3) |

`inference_parameters()` excludes the MTP heads and the JEPA predictor.

### 6.11 Exact parameter accounting

`estimate_recursive_params(cfg)` reproduces the instantiated count exactly. With `H_sens = H_kv − H_rel`:

```
one_block   = 2d·(H_q·64) + d·(H_kv·64) + d·(H_sens·64)      # wq, wo, wk, wv
            + 3·d·d_ff                                        # gate, up, down
            + 2d + 2·64                                       # n1, n2, q_norm, k_norm
            + (d·H_q if G1) + (2·d·k if Canon)
rel_delta   = H_rel·(d·32 + 32·64)                            # Core only
blocks      = 3·one_block + rel_delta + d                     # + final norm
tied_emb    = V·d_emb + d_emb·d + d + 1
entry_lora  = Σ over the 7 Core linears of r·(in + out)  (+ d·r for the context gate)
gates       = H_sens + (2d with Loop-AttnRes, else d)
episodic    = 2·d·128 + d + H_kv·64 + 1 (+1 for the null bias)
scn         = 16·(2d + groups) + 18·edges                     # M11, 0 when off
read        = 32·(3d + 32)                                    # M12 additive/cooperative
inference   = blocks + tied_emb + entry_lora + gates + episodic + wm + scn + read
train_only  = 3·d·d_emb (MTP) + d² (JEPA)
```

For M3-10M-V8K: blocks 8,468,352 + embedding 1,114,625 + LoRA 152,576 + gates 1,025 + episodic 131,714 =
**9,868,292**; training adds MTP 196,608 and JEPA 262,144 for 10,327,044.

### 6.12 Dense baseline (M0)

`DenseBaselineLM` is the anchor: the same `TiedFactorizedEmbedding`, `n_layers` plain `TransformerBlock`s (full
RoPE, no LoRA, no memory, no G1 or Canon), a final norm and three MTP heads. It is trained with the same trainer,
collator and losses minus memory, deep supervision and JEPA.

---

## 7. Episodic memory (M2/M3)

The model's long-term episodic memory is an external store of short token sequences ("episodes"). Retrieval
happens on the CPU outside the network. The retrieved tokens are re-encoded by the Prelude on the fly and read by
the Core through an extra attention term. No episode content is stored in the weights; the weights hold only the
projections and biases listed in 6.10. Section 7.0 first places this memory among all the other places the system
keeps information.

### 7.0 Memory systems at a glance

The system keeps information in many places, with lifetimes from one forward pass to permanent. This table lists
every one, including those documented in other sections. "Learned" means the system has trained parameters.
"Fixed rule" means it is code with no parameters of its own (it may still call the learned model). "Reference"
means the system is part of the current reference pipeline; "opt-in" and "experimental" systems are off unless
selected.

**Lasting: in the weights or on disk**

| System | What it holds or does | Lasts | Learned or fixed rule | Status | Section |
|---|---|---|---|---|---|
| Parametric memory | Knowledge and processing skills in the weights: embeddings, Prelude, Core with its entry LoRA, Coda, memory projections | Until the weights change (`checkpoint_final.pt`) | Learned by next-token training and the auxiliary losses | Reference | §6, §10–12 |
| Token-ID episodic store | Original observations as exact token IDs plus text, 4–24 tokens each, with pinned replay sentences and premises | Disk (`episodic_store.json`). Built once before training; never edited by training or evaluation | Fixed rule (the builder) | Reference | §7.1, §7.2 |
| Hybrid retrieval index | BM25 term index and dense keys, combined into one score | BM25 matrix: RAM, rebuilt from the store when needed. Dense keys: disk (`episodic_keys.npz`, saved with each checkpoint) | BM25 is a fixed rule; dense keys come from the learned Prelude and `W_k_mem` | Reference (BM25 only in training; hybrid at evaluation) | §7.1, §7.3, §7.10 |
| Observation journal (M7) | Exact text and tokens of explicit session observations, as 48-token spans with a term index and replaceable slots | Disk (one SQLite file per session) | Fixed rule | Experimental | §8.4 |

**Session**

| System | What it holds or does | Lasts | Learned or fixed rule | Status | Section |
|---|---|---|---|---|---|
| Semantic gravity context field (M7) | Compressed attention history: 8 anchors, 64 mass-weighted wells and 384 exact recent positions per stream | One session in RAM; rebuilt from the journal when the session reopens | Fixed rule, no parameters | Experimental in sessions; used by the continuation trainer's integrated arms | §9.6 |

**One request**

| System | What it holds or does | Lasts | Learned or fixed rule | Status | Section |
|---|---|---|---|---|---|
| KV cache | Keys, values and convolution states of the prompt: one cache for the Prelude, one per Core loop, one for the Coda | One prompt or generation | Fixed rule | Reference | §9.2 |
| Associative graph (M4) | Each term's strongest observations from the BM25 postings, walked to reach indirectly related observations | RAM cache of 4,096 terms, reconstructable from the store. **Must be rebuilt after the store changes; the code refuses to run otherwise** | Fixed rule (its ranking uses the learned dense keys) | Used in continuation training (integrated policy); opt-in at evaluation | §8.1 |
| Evidence binding (M5) | Retrieved observations that share rare endpoint terms, packed into one temporary episode so the Prelude encodes them together | One request | Fixed rule (joint encoding by the learned Prelude) | Same as M4 | §8.2 |
| Recursive retrieval (M6) | Search, re-scoring and verification, with the model itself ranking bridge terms | One request (trace in `reader.trace`) | Fixed rule that calls the learned model | Experimental; a verified one-step version runs on exploration steps of continuation training | §8.3 |

**One forward pass**

| System | What it holds or does | Lasts | Learned or fixed rule | Status | Section |
|---|---|---|---|---|---|
| Episodic cross-attention | The Core's read of the re-encoded retrieved tokens, with a relevance bias and a "read nothing" slot | One forward pass (memory K/V encoded once per prompt) | Learned (`W_q_mem`, `W_k_mem`, `mem_seg_emb`, `k_null`, temperature, null bias) | Reference | §7.8, §7.9 |
| Recurrent latent state | The Core state carried from loop to loop: Loop-AttnRes mixes the Prelude output with the last 4 loop states, and the V0 residual feeds the Prelude's values into every loop | One forward pass | Learned (depth query, value gate) | Reference | §6.8 |
| M11 fact keys | A separate bias key for each fact packed into one memory episode | One forward pass | Fixed rule (pooling) over learned states | Opt-in | §8.6 |
| Working-memory refiner (M10) | Rounds of attention among the retrieved tokens before the Core reads them | One forward pass | Learned | Experimental, opt-in | §8.5 |
| Memory query steering (M12) | A small state from each memory read that shifts the next loop's memory query | One forward pass; never cached | Learned | Experimental. The best checkpoint trains with it and removes it for evaluation | §8.7 |

**Training only**

| System | What it holds or does | When | Learned or fixed rule | Status | Section |
|---|---|---|---|---|---|
| Sleep replay | Pairs of store observations sharing a bridge term; the second must be fetched from memory | 8% of steps after the memory warm-up | Training procedure | Reference | §7.6 |
| Memory-copy batches | Copy an answer out of memory, or ignore memory that holds only distractors | 14% of memory steps in Stage 2 | Training procedure | Reference (Stage 2) | §7.7 |
| InfoNCE key alignment | Trains the query and key projections so the correct episode scores highest | Batches with a known positive episode | Training loss | Reference | §7.11 |
| Dense key refresh | Re-encodes every stored episode with the trained model and saves the keys | End of training | Uses the learned model | Reference | §7.10 |

**Proposed, not implemented.** The three-output Coda (section 19) would add one more forward-pass system: a
source pointer over the same 96 memory positions, which needs each position's original token ID, record and
offset carried through packing.

**Lifecycle rules.**

- **What gets written.** The store is written once, by the builder. Training never adds, edits or evicts
  episodes. Training writes only the model weights and the dense keys, and the keys are saved next to the
  checkpoint (`episodic_keys.npz`), so a store's keys always come from the weights being evaluated. The journal
  is written only by an explicit `observe()`.
- **Nothing generated is stored.** M6 drafts, child prompts, queries and replayed spans are discarded after each
  request. Model output never enters the store or the journal.
- **Derived structures can be rebuilt.** The BM25 matrix is rebuilt lazily from the store. The M4 graph must be
  rebuilt after any store edit. The context field is rebuilt from the journal when a session reopens or a slot
  is replaced.
- **Short-lived state never leaks between requests.** The M12 read state is local to one forward pass. KV caches
  are discarded after each prompt. Session questions branch from the field's cache without modifying it.

**How the systems combine for one question.**

```
prompt ──► query text ──► hybrid index (or M4 graph walk) ──► episode IDs ──► M5 grouping (opt-in)
                                                                    │
                                                                    ▼
                          Prelude re-encodes the episodes ──► memory K/V + bias keys (M11 / M10 opt-in)
                                                                    │
prompt ──► Prelude ──► Core × R ◄───────────────────────────────────┘ cross-attention on every loop
                       │  recurrent latent state carried across loops; M12 steering (opt-in)
                       ▼
                       Coda ──► choice scores; continuations reuse the KV cache at the same depth

session:  semantic gravity field (compressed history) + journal recall (replayed into the KV cache or memory)
M6:       if the top two scores are close: explore the graph, re-score, accept only if verified
```

### 7.1 The store (`TokenIdEpisodicStore`)

Each episode holds `token_ids` (4 to 24 tokens; up to 32 for pinned premises), its `text`, a surprise value, a
pinned flag, cached index terms and bridge terms, and an optional dense key.

| Component | Detail |
|---|---|
| Deduplication | By exact token tuple |
| Index terms | Whole words, hyphenated compounds and the 10 protected symbols, lowercased; stopwords removed; header words (`TASK`, `ARRAY`, `ANSWER`, …) stripped |
| BM25 | `k1 = 1.5`, `b = 0.75`, `idf = ln((N − df + 0.5)/(df + 0.5) + 1)`; stored as a SciPy CSR matrix `[terms × episodes]`, rebuilt lazily |
| Bridge terms | Each episode caches its top-3 terms by idf, excluding a bridge stop list |
| Dense keys | Optional fp16, L2-normalized `[128]` vectors (`set_dense_key`) |
| Hybrid score | `w·bm25/max_bm25 + (1 − w)·cos(q, key)`; with no dense query it is BM25 only (evaluation uses `w = 0.6`) |
| Retention | `surprise × max(0.1, mean idf of terms)` |
| Eviction | When full (`max_episodes = 262,144`), sample 64 unpinned episodes and evict the lowest retention |
| Window search | A 4-gram head index finds every episode contained verbatim in a token window (searched over the window's uint32 bytes); used for self-window exclusion |
| Persistence | `episodic_store.json` (episodes) and `episodic_keys.npz` (dense keys) |

### 7.2 Building the store

`python -m dev_slm.memory.store --shard-dir … --out-dir …` runs `build_clean_episodic_store`:

1. Pinned episodes: every sentence of the regrouped word-prediction replay corpus plus the published adjacent
   premises of the held-out chains (section 4.4), surprise 5.0, up to 32 tokens, never evicted.
2. Shard sentences: up to 20,000 windows of 512 tokens, evenly strided and taken round-robin across all
   `train_*.bin` shards (a curriculum root is expanded to all three phases), are decoded into complete
   sentences. A sentence is kept if it is 4–24 tokens long (long sentences are dropped, not cut), ends in `.`,
   `!` or `?`, does not start with a lowercase letter, and has at least two distinct content terms. Surprise 1.0.
   The shards were already leakage-filtered.
3. Building stops when the store reaches 262,144 episodes.

Reference stores: `stores/dev500m_v3_v8k_store` (pretraining) and `stores/dev100m_v3_v8k_stage2_store`
(Stage 2), about 65 MB of JSON each.

### 7.3 Retrieval primitives

| Function | Behavior |
|---|---|
| `retrieve(query, k, dense_query=None, bm25_weight=0.7)` | Single query, hybrid score |
| `retrieve_batch(queries, …)` | Vectorized BM25 over the CSR matrix, optional dense, optional per-query exclusion windows, `max_query_terms`, `min_bm25_score` floor |
| `retrieve_two_hop_batch(queries, hop1_k=4, hop2_k=4)` | Hop 1 returns up to 4 episodes; the bridge terms of the top 2 hits form a second query that returns up to 4 more |
| `retrieve_two_hop_pool` | Same for one query, used at evaluation (3 + 3) |
| `retrieve_cumulative_next_hop` | Keeps the current 3 and fetches 3 more from their bridges (evaluation when `R ≥ 4`) |
| `sample_sleep_bridge_pairs` | Samples `(e1, e2)` pairs that share a bridge term, banning the 175 held-out node words and re-checking the pair with the leakage filter |

### 7.4 Memory batch layout

`EpisodicMemoryBatch` (all integer tensors, built on the CPU, moved to the GPU):

| Field | Shape | Meaning |
|---|---|---|
| `unique_ep_ids` | `[U, L_ep]` | Token IDs of each distinct episode in the batch, padded with `<pad>` |
| `unique_ep_mask` | `[U, L_ep]` | Valid-token mask |
| `chunk_tok_flat_idx` | `[B, n_chunks, K_mem]` | Index into the flattened `[U·L_ep]` token grid for each memory slot |
| `chunk_tok_ep_idx` | `[B, n_chunks, K_mem]` | Which unique episode each slot came from |
| `chunk_tok_valid` | `[B, n_chunks, K_mem]` | Slot validity |
| `chunk_size` | int | Query tokens per chunk `C` |
| `target_pos_ep_idx` | `[B]` or None | Positive episode for InfoNCE (−1 for none) |

`pack_chunk_episodes` deduplicates episode IDs across the whole batch, then for each `(row, chunk)` packs the
retrieved episodes' tokens in retrieval order into at most `K_mem` slots (96 in the reference runs). The episode
that crosses the limit contributes only its first tokens; later episodes are dropped. Every unique episode is
still encoded whole by the Prelude, so a truncated episode's visible slots carry context from its hidden tail. The sequence is split
into `n_chunks = ceil(T / C)` chunks; every query token in chunk `c` reads only chunk `c`'s memory pool.

### 7.5 Training pools

`build_training_memory_batch` builds the pools for ordinary batches. It is causal by construction:

- **Causal rows.** Chunk `c` queries with the decoded text of the previous chunk window `[cC − C, cC)`.
  Chunk 0 gets no memory.
- **Prefix-LM rows.** Every chunk that starts before `P + 4` queries with the last 48 prefix tokens
  (`[max(0, P − 48), P)`); later chunks query causally as above.
- **Self-window exclusion.** Any episode that occurs verbatim inside the row's own 1,024-token window is
  excluded, so memory can never become a copy of the text being predicted.
- Queries use at most 12 terms. On stores with ≥ 1,000 episodes a BM25 floor of `1.45·ln(N)` returns nothing for
  weak matches, so the null slot stays calibrated.
- Retrieval is two-hop (4 + 4). In the reference runs it is **BM25 only**; the trainer passes
  `bm25_weight = 0.7 − 0.2·progress`, but dense queries are only supplied when `use_dense_mem_train` is set
  (it is false in every reference run).
- Chunk size `C = 128` in all reference runs (the `TrainConfig` default is 256 and the config constant 64).

### 7.6 Sleep bridge batches

With probability 0.08 per step (after memory warm-up) the trainer replaces the batch with a sleep batch built from
store pairs `(e1, e2)` that share a bridge term. Layout (prefix-LM, at most 128 tokens):

```
[ e1 (left-padded to shared P) ][ <reg_0..3> ][ e2 <eos> ]     memory pool: e2 + 5 unrelated store episodes
```

Only `e2 <eos>` is supervised, and `e2` is absent from the prefix, so the model must fetch it from memory.
`target_pos_ep_idx` marks `e2` for InfoNCE.

### 7.7 Memory-copy batches

On a memory-active, non-sleep step, a batch becomes a memory-copy batch with probability `mem_copy_prob` (0 in
the 10M pretraining run, 0.14 in Stage 2; the CLI default is 0.22 when a store is given). Rows are generated from
the plain-English QA word pools in a private scratch store:

- **Positive rows (62.5%)**: 1–2 answer-bearing facts plus 2–4 distractors go to memory; the prompt asks a
  question whose answer must be copied (22% structured SAMPLE/CUE/ARRAY-style prompts, 43% one-hop, 35% two-hop).
  `target_pos_ep_idx` points at the fact.
- **Negative rows (37.5%)**: memory holds only distractors (including surface-entity decoys); the question is
  answerable from an in-context passage. `target_pos_ep_idx = −1`. These teach the null slot when to silence
  memory.
- At least one row of each kind per batch; rows up to 256 tokens; a per-row 3-D allow-mask.

### 7.8 Encoding memory inside the model

`encode_episodic_memory(mem_batch)` runs once per forward pass:

```
for the unique episodes [U, L_ep]:
    x0    = embed(ids)
    allow = (mask ⊗ mask) | I                       # bidirectional within the episode
    x_ep  = Prelude(x0, allow, token_mask=mask) ⊙ mask
    (training: activation-checkpointed in slices of 256 episodes)
k_ep_live  = normalize( W_k_mem · masked_mean(x_ep) )          # [U, 128], fp32
x_tag      = x_ep + mem_seg_emb
(K_entry, V_entry) = Core.project_mem_kv(x_tag, entry LoRA on)  # n1 → wk → k_norm (no RoPE); wv (+ relational V)
(K_core,  V_core)  = Core.project_mem_kv(x_tag, entry LoRA off)
gather by chunk_tok_flat_idx → [B·n_chunks, H_kv, K_mem, 64]
append the null slot: key = Core.k_norm(k_null), value = 0     → K_mem + 1 slots
expand KV heads to H_q
```

Positions inside an episode get RoPE inside the Prelude (positions 0…L−1), but the Core's memory keys are taken
before RoPE. Optional variants replace the per-slot key used for the bias: M11 fact keys (8.6) and the M10
refiner (8.5).

### 7.9 Memory cross-attention and the bias

The memory read adds a second attention term inside the Core, using the **pre-RoPE** query `q_nope` and the
memory K/V of the current chunk:

```
q_live  = normalize( W_q_mem · h_in )                        # per query token, [*, 128], fp32
k_tok   = k_ep_live[chunk_tok_ep_idx]                        # each slot inherits its episode's key
bias    = τ · cos(q_live, k_tok)          τ = 10·sigmoid(g_tau)
bias[invalid slot] = −inf
bias[null slot]    = 0 + null_mem_bias                       # M3 only
o_mem   = SDPA(q_nope, K_mem, V_mem, attn_mask = bias)       # no causal mask: memory is all "past"
o       = o_loc + o_mem
```

With one chunk (evaluation) the query is used as is. With several chunks the query is zero-padded to
`n_chunks · C` positions and reshaped to `[B·n_chunks, H_q, C, 64]` so each chunk attends to its own pool in one
SDPA call; the output is reshaped back and trimmed.

The bias is an episode-level relevance prior added to the token-level attention logits. The null slot has value
zero, so attention mass on it means "read nothing". `null_mem_bias` starts at +2.0 (memory nearly silent) and is
clamped to [−2.5, 1.5] after every optimizer step; Stage 2 resets it to 0.5 at load
(`--reset-null-mem-bias`). After Stage 2 it was 0.578.

### 7.10 Dense query and key refresh

- `encode_query_vector(ids)`: mean of the last 16 Prelude states, then `normalize(W_q_mem ·)` in fp32.
- `refresh_store_dense_keys(store)`: re-encodes every episode with the bidirectional Prelude and writes
  `normalize(W_k_mem · masked_mean)` as its dense key. The trainer calls it at the end of training (and at
  warm-up and every `mem_refresh_every = 2000` steps only when `use_dense_mem_train` is on). The result ships as
  `episodic_keys.npz` next to the checkpoint, and evaluation loads it into the store.

### 7.11 InfoNCE key alignment

When a batch has `target_pos_ep_idx` (sleep and memory-copy batches), three query states are aligned with the
live episode keys:

```
q_pos = P + 3 (last register) for prefix batches, else T − 1
L_core   = InfoNCE( W_q_mem · h_core_final[q_pos], k_ep_live, target )
L_pool   = InfoNCE( W_q_mem · mean(x_pre[P−16 : P]),  k_ep_live, target )
L_qpos   = InfoNCE( W_q_mem · x_pre[q_pos],          k_ep_live, target )
InfoNCE  = CE( normalize(q) · k_ep_liveᵀ / 0.1 ) + 0.05 · mean_{i≠j} (k_i · k_j)²
L_nce    = 0.5·L_core + 0.25·L_pool + 0.25·L_qpos            (weight 0.1 in the total loss)
```

The pool term matches `encode_query_vector`, so dense retrieval keys trained this way are usable at inference.
The uniformity term keeps the keys from collapsing into a cone.

---

## 8. Higher memory systems and readers (M4 to M13)

Sections 7.1–7.11 are the memory the network is trained with. The systems below sit on top of it. M4–M7 are
inference-time policies around a frozen model; M10–M13 add small trainable branches during the continuation
stage. `build_reader` (`dev_slm/architecture.py`) selects the policy: `memory_policy="legacy"` gives the plain
`TorchSlmEvalBackend` (M3 retrieval); `"m4_m7"` gives `RecursiveReader`, or `SessionReader` when a session path
is supplied.

### 8.1 M4: association graph retrieval

`AssociationGraph(store)` is a bounded random walk over the store's BM25 postings. Nothing is generated or
written back.

- **Neighbors of a term**: the episodes in its posting list, weighted by `BM25 × salience` where salience is the
  episode's first-read surprise clipped to [1, 5]; top 12, keeping only those ≥ 0.4 × the best weight. Cached
  (LRU 4,096 terms).
- **Anchors**: query terms present in the store, weighted `min(3, count) × idf`; top 8, normalized to a seed
  distribution.
- **Walk**: three alternating term → episode → term steps. Episode mass is spread from each term over its
  neighbors. From the 12 heaviest episodes, mass flows to their non-anchor terms whose degree is 2–8 (rare
  bridges, no hubs), proportional to idf. The next frontier is 25% restart to the seed plus 75% over the top 8
  bridge terms.
- **Ranking**: accumulated mass × (1 + 0.3 × cos(dense query, episode key)).
- **Selection**: the first episode must be a direct (step-1) hit; others are added while they fit the token
  budget (96), score at least 3% of the first, and the limit (8) is not reached. Episodes are never truncated.

### 8.2 M5: evidence groups (binding)

`evidence_groups(store, ids, query, budget, max_group_tokens=32)` links retrieved episodes that share a rare
**endpoint** term (the first or last content term of each episode, minus query terms) occurring in at most three
of the retrieved episodes. Greedy chaining from each root builds groups of up to 32 tokens.
`pack_bound_evidence` concatenates each group into one temporary episode, so related facts are encoded together
in one bidirectional Prelude pass and share one key. Source records are never edited.

### 8.3 M6: recursive reader

`RecursiveReader(max_calls=4, confidence_gap=2.0)` enables M4 and M5 and wraps scoring:

1. Score the choices directly. If the margin between the top two scores is ≥ 2.0 nats, return.
2. Otherwise explore: collect endpoint terms of the current sources that lead to unseen episodes, keep the 6
   rarest, and ask the model itself to rank them with a short child prompt `"Topic: {focus}\nRelated:"`
   (continuations `" {term}\n"`). Retrieve with the winning term through M4, keep the root, the pivot's evidence
   group and up to two novel episodes (at most 8 episodes within the token budget), and recurse while calls
   remain. One call is reserved for verification.
3. Re-score with the explored sources. Accept if the answer agrees with the direct one or the margin grew;
   otherwise keep the direct scores.

`generate` does the same with a draft and a revision (two reserved calls). The whole trace is kept in
`reader.trace`.

### 8.4 M7: sessions, the journal and the context field

**EpisodeJournal** (SQLite, one file per session): tables `metadata`, `turns` (with an optional unique active
`slot` for replaceable facts), `spans` (48-token pieces of each turn) and `postings` (term → span). The
tokenizer's SHA-256 is stored and checked on open. `recall(query, budget=96)` ranks active spans by matched
query terms (up to 32 most recent postings per term) and returns up to 4 spans within the budget.

**ContextField**, the semantic gravity context field, streams a long history through the frozen model at fixed
depth in a bounded `RecursiveKVCache`: 8 anchor positions, 64 mass-weighted wells per head and stream, and the
384 most recent tokens kept exact, for a cap of 584 positions. Section 9.6 describes it in full.

**SessionReader** combines them: `observe(text, slot=None)` appends to the journal and streams into the field
(replacing a slot rebuilds the field from the journal). Before each question it recalls spans and chooses a
channel: `memory` (spans go into the episodic cross-attention, only if a recalled span is still in the recent
window with ≥ 2 shared query terms and fits `mem_k_tokens`), or `kv` (spans are appended to a copy of the field
cache). The question is then answered through the M6 reader over the field cache. Nothing generated is stored.

### 8.5 M10: working-memory refiner (opt-in, `wm_rounds > 0`)

`WorkingMemoryRefiner(d, wm_dim=64, wm_heads=4, wm_ff_dim=96, rounds, exchange)` refines the gathered memory
token states `[B·n_chunks, K_mem, d]` before K/V projection:

```
z = W_down(norm_in(x)) (+ W_q_ctx(query_ctx), the mean of the first prompt states)
repeat rounds:  z += W_o(SelfAttn(norm_attn(z)))  (+0.25·query bias);  z = (z + FF(norm_ff(z))) ⊙ valid
x' = x + W_up(norm_out(z)) ⊙ valid                   # W_up zero-initialized: exact identity at start
key per slot = normalize((1 − g)·episode key + g·normalize(W_k_mem x')),  g = sigmoid(tok_key_gate), init −4
```

`exchange=False` masks attention to the diagonal, a parameter-matched control without message passing.

### 8.6 M11: cooperative branch and fact keys

**CooperativeBranch** (`scn_percent ∈ {25, 50, 75, 100}`, Core only) adds a gated pairwise residual next to the
SwiGLU without replacing any of its outputs. The `d_ff` feed-forward features `f = SiLU(gate)·up` are split by
`SCN_LAYOUTS` (d_ff 1408) or `SCN_SMALL_LAYOUTS` (d_ff 320) into `(singles, duals, quads, octos)`: the first
`singles` units are left alone, the rest form groups of 2, 4 and 8 units. Every pair inside a group is an edge.

```
gate_e   = sigmoid( W_gate · (W_context · h2) + b ),  b init −1     # rank 16 context
edge_e   = tanh(f_i) · tanh(f_j) · gate_e · strength_e,  strength ~ N(0, 1)
group_g  = Σ_{e∈g} edge_e / √pairs_g
out      = W_out · (W_joint · groups)                                # W_out [d, 16] zero-initialized
x        = x + out
```

Parameters: `16·(2d + groups) + 18·edges`. Modes: `dynamic` (above), `static` (gate from a constant context),
`quad` (all grouped units in groups of 4), `dense` (an equal-parameter plain MLP `d → 16 → width → 16 → d`, the
control). For d_ff 320 at 50%: 160 singles, 28 pairs, 14 quads, 6 octets.

**Fact keys** (the M11 cue fix): when several facts are packed into one memory episode, `fact_ids` (aligned with
the packed slots) make each slot's bias key the mean over its own fact's tokens instead of the whole episode's
mean; slots of a single-fact episode reuse the episode key exactly. This lets the bias distinguish facts encoded
in one joint Prelude pass.

### 8.7 M12 read steering and M13 controls

`read_mode` attaches a module to the Core that carries a small state across loops (`ReadState`, local to one
forward pass, never cached):

```
ReadUpdate (rank 32):
    q = tanh(W_query · q_nope_flat);  e = tanh(W_evidence · rms_norm(o_mem_flat));  p = tanh(W_history · prev)
    mixed = q + e + p                      (cooperative mode adds q⊙e + p⊙(q + e))
    state = 0.5·(prev + rms_norm(mixed))
steer (next loop, before the memory read):
    q_nope ← q_nope + tanh(W_out · state)  # W_out zero-initialized
```

Parameters: `32·(3d + 32)` (50,176 at d = 512). M13 adds two controls: `scalar` (`ScalarReadUpdate`, same size,
a plain MLP of the current query and evidence with no carried state) and `noise` (`QueryNoise`, no weights:
Gaussian noise on the memory query on loops 2–8 with the per-loop RMS of the trained additive branch,
`NOISE_RMS`, training only). `branch_ramp` and the `RAMP` table reproduce the additive branch's growth for the
`--read-ramp` control.

The current best checkpoint, `runs/m12_1701/additive-inference`, was **trained with the additive branch and
evaluated with it removed** (9,868,292 parameters, Mode B 588/1,452). M13 replicated the effect over five seeds
(mean +47.8 answers over the matched baseline).

---

## 9. Context, caching and inference execution

### 9.1 Context limits

- Trained window: 1,024 positions (`max_seq_len`). RoPE caches extend on demand, but quality beyond 1,024 is
  untested.
- Evaluation prompts are truncated from the left to `max_seq_len − 4 − 16` tokens, leaving room for the four
  registers and a 16-token continuation.
- Memory adds at most `K_mem = 96` tokens of cross-attention per chunk; it does not consume positions.
- Longer histories use the semantic gravity context field (9.6), which the M7 sessions (8.4) and the
  continuation trainer's compacted history (13.1) are both built on.

### 9.2 RecursiveKVCache

```
RecursiveKVCache(
    prelude_kv:  (K, V)                         # [B, H_kv, T_past, 64] each, keys already rotated
    core_kvs:    [(K, V)] * loops_run           # one cache per Core loop: each loop sees a different input
    coda_kv:     (K, V)
    num_loops:   loops_run
    prelude_conv, core_convs, coda_conv: (canon_a_state, canon_c_state) each [B, d, 3]
)
```

A cached call must use `num_loops ≤ cache.num_loops`. `expand_batch(n)` repeats a batch-1 cache for scoring
several continuations from one prompt prefill. Memory K/V are not part of the cache: they are re-encoded once per
prompt (`EncodedEpisodicMemory`, which also has `expand_batch`) and passed with every call.

### 9.3 Entry LoRA merge

`merge_entry_lora_for_inference()` precomputes `W + B·A` for the seven Core linears so loop 1 costs the same as
any other loop. The merged weights are used only in eval mode.

### 9.4 CUDA graphs (inference, batch 1)

`CUDAGraphEvalRunner` captures static graphs per shape bucket; training never uses graphs.

| Bucket | Shapes | Graphs |
|---|---|---|
| Prefill | sequence 128, 256, 512, 1024 (pad up), with or without memory (`k_mem`) | `loop1` and `loopN` |
| Tail | batch {4, 8} × length {4, 8} (scoring continuations against an expanded cache) | `loop1` and `loopN` |

Each bucket allocates static input, mask, memory and cache buffers, warms up three iterations on a side stream,
and captures with autocast disabled (bf16 activations, branch linears cast fp32 weights themselves). The
Loop-AttnRes depth history lives in a ring buffer with mask slots (`_DepthAttnGraphBuffer`) so the same `loopN`
graph serves every loop index. `CUDAGraphCoreRunner` is an older Core-only variant.

### 9.5 Early exit

Available through `adaptive_eps` (6.8). Scoring keeps continuation tails at the **same** `loops_run` as the
prompt prefill, so choices are always compared at equal depth.

### 9.6 Semantic gravity context field (`ContextField`)

`dev_slm/model/context_field.py` lets a frozen model carry an unbounded history in a bounded KV cache, with no
retraining and no new parameters. The repository's docs call it "SGF-inspired" (semantic gravity field). Old
tokens are not dropped. They fall into a fixed set of **wells**. Each well is the centroid of the keys and values
it has absorbed, and its **mass** is the number of original tokens it represents. Mass works as inertia: a heavy
well barely moves when new tokens fall in, so long-standing themes in the history stay stable while recent text
stays exact.

**Configuration.** `FieldConfig(anchor=8, wells=64, recent=384, block=128)`, capacity
`8 + 64 + 384 + 128 = 584` positions.

| Region | Cache positions | Size | Content | On compaction |
|---|---|---:|---|---|
| Anchor | 0–7 | 8 | The first 8 tokens of the history | Never touched: exact keys, values and positions |
| Wells | 8–71 | 64 | Mass-weighted centroids | Absorb the outgoing tokens, then re-rotated to these slots |
| Recent | 72–455 | 384 | The latest tokens, exact | Values unchanged; keys re-rotated to their new positions |
| Pending | 456–583 | 128 | Newly ingested tokens, exact | Become recent at the next compaction |

Until the history first reaches 584 tokens, the field is the ordinary exact cache. After that, its length moves
between 456 and 584 positions, and each compaction folds exactly `block = 128` tokens into the wells.

**Streams.** Every attention stream keeps its own wells: the Prelude, each of the `R` Core loops (each loop sees a
different input, so its cache differs) and the Coda. That is `R + 2` streams, ten at the reference depth `R = 8`.
Heads and batch rows are also independent; nothing is averaged across heads, loops or samples. Wells are stored
as `[(R + 2)·B, H_kv, 64, 64]` key and value tensors in fp32, with mass `[(R + 2)·B, H_kv, 64, 1]`.

**Algorithm.**

```
ingest(ids):                       # frozen model (eval mode), fixed depth R, same autocast as decoding
    while ids remain:
        if positions == 584: compress()
        take = min(remaining, 584 − positions)
        forward_hidden(ids[:take], num_loops=R, past_cache=cache, use_cache=True)   # exact causal update

compress():
    K, V = concatenate all streams along the batch axis      # [(R+2)·B, H_kv, 584, 64]
    raw  = RoPE⁻¹(K) at positions 0..583                     # undo rotation; non-rotary channels unchanged
    if first compaction:
        wells_k, wells_v = raw[:, :, 8:72], V[:, :, 8:72];  mass = 1
    in_k, in_v = raw[:, :, 72:200], V[:, :, 72:200]          # the 128 oldest exact non-anchor tokens
    # fp32, autocast off
    j(t)  = argmax_j cos(in_k[t], wells_k[j])                # capture by the nearest well
    n_j   = mass_j + #{t : j(t) = j}
    wells_k[j] = (mass_j · wells_k[j] + Σ_{t→j} in_k[t]) / n_j
    wells_v[j] = (mass_j · wells_v[j] + Σ_{t→j} in_v[t]) / n_j
    mass_j     = n_j
    K' = [ K[:, :, 0:8] ,  RoPE(concat(wells_k, raw[:, :, 200:584])) at positions 8..455 ]
    V' = [ V[:, :, 0:8] ,  wells_v ,  V[:, :, 200:584] ]
    split K', V' back into streams; keep every Canon convolution state exactly
```

Merging happens in pre-RoPE space, so a well has no single original position. It is re-phased to a fixed slot
in 8–71. Only the rotary channels are re-phased (48 of 64 on M3 tiers); the remaining channels are never
touched.

**Which parts of the gravity picture are literal.**

- Literal: wells are centroids weighted by mass, mass counts absorbed tokens, and a well's step toward new
  tokens is `count / (mass + count)`. Heavier wells move less.
- Simplified: capture uses the nearest well by cosine only, with no pull that grows with mass. Attention gets no
  mass term (no log-mass bias), so a well holding 500 tokens has the same attention prior as one token. The
  number of wells is fixed at 64; wells never split, decay or release tokens. Capture is decided per head and per
  stream, so one token can fall into different wells in different heads.

**Invariants** (tested in `tests/test_recursive_context.py` and asserted by `dev_slm/eval/context_probe.py`):

- Below capacity, the field equals the uncompacted cache bit for bit.
- Mass is conserved: for every stream and head, `Σ_j mass_j = 64 + 128 × compactions = tokens − positions + 64`.
- Anchor keys and values, recent values and convolution states are identical to the uncompacted cache.
  Re-phasing leaves the non-rotary channels unchanged and preserves key norms.
- Keys and values stay finite.
- History positions never exceed 583, so every rotary phase stays inside the trained range.

**Position budget.** The 584-position cap applies to stored history only. The question, any replayed history,
the four registers and the answer use the positions after the field, and together they must stay under 1,024.
`SessionReader` checks `584 + recall_tokens + 4 < 1024` and rejects a prompt longer than `1024 − 4 − 16`
tokens; long text has to be streamed in with `observe()` first.

**Requirements.** The model must be in eval mode and `loops ≥ 1`, with a capacity no larger than
`max_seq_len`. Ingest calls must keep a constant batch size and run under the same autocast policy as decoding.
Later calls must use the same depth, because the cache holds exactly `R` Core streams.

**Where it is used.**

- M7 sessions (8.4). Opening a session streams the active journal turns into a new field. `observe()` ingests a
  new turn, and replacing a slot rebuilds the field from the journal. Each question branches from the field's
  cache; replayed spans, the query and drafts are discarded afterwards, so the field only ever contains explicit
  observations.
- The continuation trainer (13.1). Integrated arms ingest the 640-token history, which gives exactly one
  compaction and 512 positions (8 + 64 + 384 + 56). The legacy control uses the exact cache of the last 512
  tokens, so both arms attend over the same number of past positions.

**Measured results** (10M Stage 2 model, `R = 8`, from `docs/M6_M7.md` and `reports/m7_stage2.json`). The
delayed-recall test stored 20 observations, then streamed repeated distractor text to 17,062 tokens. Four choices
per trial:

| Context supplied to the same model | Correct |
|---|---:|
| Empty | 6/20 |
| Recent 550 tokens alone | 9/20 |
| Compressed field alone | 10/20 |
| Field and episodic cross-attention recall | 11/20 |
| Field and exact KV replay | 15/20 |
| Reopened session | 15/20 |

| Observed tokens | Live positions | Compactions | Field tensors | SQLite file |
|---:|---:|---:|---:|---:|
| 4,588 | 492 | 32 | 3,240,960 bytes | 118,784 bytes |
| 17,062 | 550 | 129 | 3,537,920 bytes | 352,256 bytes |

The field alone recovers about as much as the last 550 exact tokens; most of the gain comes from replaying the
recalled source. This is a small repeated-distractor test, not evidence of general long-context reasoning.

To reproduce: `python -m dev_slm.eval.context_probe --run runs/m3_10m_v8k_stage2_100m --tokens 16384 --output
runs/m7_context.json`.

---

## 10. Losses

### 10.1 Main loss: NTP + MTP

`checkpointed_mtp_ce_loss` flattens the final hidden states and processes them in slices of 4,096 tokens under
activation checkpointing, computing logits in fp32:

```
L_main = CE_ntp + (0.2 / 3) · Σ_{k=2..4} CE_mtp(t + k)
```

Each CE is a (weighted) mean over its valid targets. MTP heads predict t+2, t+3, t+4 through their own
`d → d_emb` projections and the shared `E`. The MTP weight is 0.2 in pretraining; validation uses NTP only.

### 10.2 Token weighting: frequency floor and Self-RHO

When a reference NLL and/or the floor table is supplied, each target gets

```
w_t = clip( floor[target_t] + 0.5 · clip(L_θ,t − L_ref,t, 0, 2),  0.2, 2.0 )   (detached)
CE  = Σ w_t · L_θ,t / Σ w_t
```

so tokens the current model finds harder than the reference get up to double weight, and very frequent function
words get as little as a quarter. Without a reference, `w_t = clip(floor, 0.2, 2.0)`. Stage 2 runs without a
reference NLL but keeps the floor.

### 10.3 Deep supervision

When `R ≥ 4`, the Core state after loop `mid = max(2, min(R − 1, ⌊R/2⌋))` (1-based; never loop 1, so the entry
LoRA stays specialized) is passed through the Coda and final norm (checkpointed) and scored with NTP only:

```
L = (1 − w)·L_main + w·L_mid,   w = 0.3 (capped at 0.5)
```

### 10.4 Register JEPA (M3, prefix batches)

```
h_reg = mean(h_core_final[P : P+2])                 # <reg_0>, <reg_1>
z_tgt = mean(x_pre[P+4 : P+36]).detach()            # next 32 suffix positions, Prelude space
z_hat = jepa_pred(h_reg)
L_jepa = (1 − cos(z_hat, z_tgt)) + 0.05 · mean(relu(1 − std_batch(z_hat)))
L += 0.02 · L_jepa
```

`<reg_2>` and `<reg_3>` are left for next-token prediction.

### 10.5 Other terms

- **InfoNCE** (7.11): `+0.1 · L_nce` on batches with a positive episode.
- **Fixed-point** (off in all runs): for `R ≥ 6`, `1 − cos(h_R, h_{R−1}.detach())`.

### 10.6 Validation loss

At the end of training: the EMA weights, at least 64 evenly strided validation windows, causal layout, `R = 8`,
NTP only, no memory. Reported values: pretraining 2.224, Stage 2 1.967 (different validation sets; M10 reports
the Stage 2 checkpoint at 1.640 on the continuation validation windows).

---

## 11. Optimizer and schedule

### 11.1 Parameter groups

`parameter_groups_for_optim()` returns three groups:

| Group | Contents | Optimizer |
|---|---|---|
| Muon | The 7 split linears of the Prelude, Core and Coda | NorMuon |
| AdamW, decay | `P_in`, LoRA A/B, G1 gates, context gate, relational symbol weights and bank, MTP heads, JEPA predictor, `w_q_mem`, `w_k_mem`, M10 matrices, M11 2-D weights, M12 weights | CautiousAdamW, wd 0.1 |
| AdamW, no decay | `E`, all norms, `logit_gain`, Canon convs, M11 1-D weights, `g_alpha`, `g_beta` or `w_depth_q`, `mem_seg_emb`, `k_null`, `g_tau`, `null_mem_bias`, M10 norms and key gate | CautiousAdamW, wd 0 |

### 11.2 NorMuon

For each 2-D weight `W` with gradient `G`:

```
M  = 0.95·M + 0.05·G                                     # momentum buffer (EMA form)
U  = 0.05·G + 0.95·M                                     # Nesterov
O  = NewtonSchulz5(U)                                    # bf16; transpose first if rows > cols
       X ← U / max(‖U‖_F, 1e-7)
       repeat 5:  A = XXᵀ;  X ← a·X + (b·A + c·A²)·X     # (a, b, c) = (3.4445, −4.7750, 2.0315)
v  = 0.95·v + 0.05·mean_over_cols(O²)                    # [rows, 1] second moment, fp32
v̂  = v / (1 − 0.95^t)
O' = O · rsqrt(v̂ + 1e-8),  rescaled so ‖O'‖_F = ‖O‖_F   # NorMuon row normalization
W ← W − lr·wd·W   only where O'·W > 0                    # cautious decoupled decay, base lr
W ← W − lr·0.2·√max(rows, cols) · O'                     # "match_rms_adamw" LR adjustment
```

### 11.3 CautiousAdamW and the hybrid wrapper

AdamW with betas (0.9, 0.95), eps 1e-8 and both bias corrections
(`update = (m / (1 − β1^t)) / (√v / √(1 − β2^t) + eps)`), with the same cautious decay mask (decay only where
the update and the parameter agree in sign). `HybridMuonAdamW` steps both optimizers with one schedule and supports a per-branch LR
group (`lr_scale`, used for the M11/M12 branches: ×10 in continuation, ×1 from scratch).

### 11.4 WSD schedule

```
step < warmup:                  lr = peak · (step + 1) / warmup          # 0-based step
warmup ≤ step < total − decay:  lr = peak
last `decay` steps:             lr = peak · (0.05 + 0.95 · 0.5·(1 + cos(π·progress))),
                                progress = (step − (total − decay)) / decay
```

Defaults when not given on the CLI: `warmup = min(400, total/20)`, `decay = 20% of total`.

### 11.5 Cooldown EMA

`CooldownEMA` starts at the decay start and updates after every optimizer step with decay
`min(0.995, (n − 1)/n)` (`n` = updates so far), so it is a plain average at first and an EMA later. The EMA weights
are copied into the model at the end of training and are what `checkpoint_final.pt` contains.

### 11.6 Per-step housekeeping

Gradient clipping at global norm 1.0; `clamp_null_mem_bias(−2.5, 1.5)` after each step; EMA update.

---

## 12. Pretraining trainer

Entry point: `python -m dev_slm.train.trainer`. The same trainer runs pretraining, Stage 2 and the M0 baselines.

### 12.1 Configuration

Main CLI flags and defaults (`TrainConfig` mirrors them):

| Flag | Default | Notes |
|---|---|---|
| `--shards-dir` | required | A shard directory, or a WSD curriculum root containing `curriculum_manifest.json` |
| `--phase-a-shards-dir`, `--anneal-shards-dir`, `--phase-a-frac` | auto from the manifest, 0.20 | Phase directories |
| `--out-dir` | required | Checkpoints, keys and summary |
| `--arch`, `--tier` | `m0`/`m1`/`m2`/`m3`, `10M` | Tier names from section 6.3 |
| `--store-dir` | none | Episodic store (M2/M3) |
| `--total-steps`, `--warmup-steps`, `--decay-steps` | 1,000, `min(400, total/20)`, 20% of total | WSD |
| `--batch-size`, `--grad-accum-steps` | 16, 2 | 32 windows × 1,024 tokens per optimizer step |
| `--lr` | 1e-3 | Peak LR for both optimizers |
| `--prefix-lm-prob`, `--fim-prob` | 0.15, 0.10 | Layout mix |
| `--deep-supervision`, `--deep-sup-weight` | on, 0.30 | |
| `--jepa-weight`, `--fixed-point-weight` | 0.02, 0 | JEPA requires `use_reg_jepa` (forced on for `m3`) |
| `--mem-warmup-frac`, `--mem-dropout` | 0.15, 0.50 | |
| `--mem-chunk-size`, `--mem-k-tokens` | 256, 96 | Reference runs pass 128 |
| `--mem-copy-prob` | 0.22 for `m2`/`m3` with a store, else 0 | 10M pretraining ran without it; the 2M recipe passes 0 |
| `--sleep-replay-prob` | 0.08 | |
| `--infonce-weight` | 0.10 | Only on batches with a positive episode |
| `--clamp-null-mem-bias` | on, [−2.5, 1.5] | |
| `--init-from-checkpoint`, `--reset-null-mem-bias` (value 0.5) | — | Stage 2 |
| `--use-freq-floor`, `--use-normuon`, `--use-cautious-wd` | on | |
| `--ref-nll-dir` | none | Self-RHO |
| `--scn-percent`, `--scn-mode`, `--scn-lr-mult` | 0, dynamic, 1.0 | M11 branch from scratch |
| `--log-every`, `--save-every` | 100, 1,000 | |
| `--resume`, `--print-progress`, `--seed` | —, —, 42 | |

Fixed in `TrainConfig`: `seq_len 1024`, `weight_decay 0.1`, `grad_clip 1.0`, `mtp_weight 0.2`,
`ce_chunk_tokens 4096`, `r_train 2..8`, `ema_decay 0.995`, bf16 autocast, async prefetch on.

### 12.2 Curriculum phases

```
phase_a_end  = round(total · 0.20)
anneal_start = total − decay_steps            (WSD decay start)
step < phase_a_end           → phase A shards (and phase A ref-NLL)
step ≥ anneal_start          → phase C shards
otherwise                    → phase B shards
```

Validation always uses the phase-B validation shard. All phases must share the tokenizer; the trainer checks each
stage manifest's vocabulary size and the ref-NLL metadata.

### 12.3 One optimizer step

```
plan = sample_step_plan(step):
    R          ~ U{2, …, 8}                                # one depth for the whole step
    in_mem     = store given and step ≥ mem_warmup_steps (= total · 0.15)
    is_sleep   = in_mem and rand < 0.08
    mem_active = is_sleep or (in_mem and rand ≥ mem_dropout)  # ~50% of steps after warm-up
    is_copy    = mem_active and not is_sleep and rand < mem_copy_prob
    bm25_w     = 0.7 − 0.2·progress_since_warmup           # inert without dense queries
    micro-batches: grad_accum × (batch_size random window indices, sampled with replacement, + a seed)

for each micro-batch (prepared on CPU worker threads, 2 in flight):
    if is_copy:      batch, mem = memory-copy batch
    elif is_sleep:   batch, mem = sleep bridge batch (falls back to ordinary if too few pairs)
    else:            batch = collator(windows, ref_nll, floor)
                     mem   = training pools if mem_active and batch is not FIM
    loss = model.compute_loss(batch, R, mem, deep supervision, JEPA (prefix batches), InfoNCE (if targets))
    (loss / grad_accum).backward()

clip grad norm 1.0 → optimizer step (LR = peak × WSD multiplier) → clamp null bias → EMA update
```

`tokens_seen` counts input positions, so sleep (≤ 128) and memory-copy (≤ 256) batches count fewer than 1,024 per
row. That is why the reference runs report 469M and 85.9M tokens for 15,259 and 3,052 steps of 32,768 nominal
tokens.

### 12.4 Logging, checkpoints and resume

- Every `log_every` steps: loss, LR, tokens, throughput, sampled `R`, phase and `null_mem_bias` are appended to
  the history and `train_summary.json` is rewritten atomically. With an M11 branch, a branch-health probe records
  the residual RMS per loop.
- Every `save_every` steps: `checkpoint_latest.pt` with the model, optimizer and EMA states, `next_step`,
  tokens seen, elapsed time, history and the Python, torch and CUDA RNG states (atomic write). `--resume`
  restarts from it.
- End of training: apply the EMA weights; refresh the store's dense keys and save `episodic_keys.npz`; compute
  validation loss (section 10.6); write `checkpoint_final.pt` = `{arch, tier, model_cfg, model_state_dict,
  summary}` and the final `train_summary.json`.

### 12.5 Reference runs

| Run | Init | Data | Steps (warm-up / decay) | LR | Layout mix | Memory | Result |
|---|---|---|---|---|---|---|---|
| `runs/m3_10m_v8k_500m` | random, seed 42 | `dev500m_v3_v8k` A→B→C, ref-NLL | 15,259 (400 / 3,052) | 1e-3 | prefix 0.15, FIM 0.10 | store `dev500m_v3_v8k_store`, chunk 128, K 96, warm-up 0.15, dropout 0.5, sleep 0.08, no memory copy | val 2.224; 469M tokens; 3.09 GPU-h; 42k tok/s; peak 3.47 GB |
| `runs/m3_10m_v8k_stage2_100m` | the run above | `dev100m_v3_v8k_stage2`, no ref-NLL | 3,052 (150 / 900) | 3e-4 | prefix 0.25, FIM 0.15 | store `dev100m_v3_v8k_stage2_store`, warm-up 0, memory copy 0.14, null bias reset 0.5 | val 1.967; null bias 0.578; 85.9M tokens; 1.53 GPU-h |

---

## 13. Continuation trainer

`python -m dev_slm.train.continuation` runs the matched 512-step continuation experiments (M8–M13) and the 2M
from-scratch arm. All arms of an experiment share the source checkpoint, data order, depth schedule and token
budget.

### 13.1 Window layout

Each Stage 2 shard window is cut to `HISTORY 640 + PREFIX 64 + TARGET 384 = 1,088` tokens:

```
[ history 640 ]  → detached KV cache: context field (9.6) compacted to exactly 512 positions (integrated arms)
                   or the plain cache of the last 512 tokens (legacy control)
[ prefix 64 ][ <reg_0..3> ][ target 383 inputs ]   prefix-LM mask; 384 targets; plain NTP CE, no MTP
```

- **Memory query**: the decoded prefix minus 8 tokens at each end (`tokens[HISTORY+8 : HISTORY+PREFIX−8]`). The
  integrated policy uses M4 retrieval with a dense query from the same tokens and packs M5 evidence groups; the
  legacy control uses two-hop BM25 (4 + 4, up to 16 terms) with one episode per group. Self-window exclusion is
  applied to every source. Budget 96 tokens; the pool is one chunk covering prefix, registers and target.
- **Exploration**: on exploration steps, the first row's sources are expanded with an M6-style bridge search and
  kept only if a verification pass on the visible prefix agrees (`verify_expansion`).

### 13.2 Step schedule

```
depth per step ~ U{4, …, 8}  (seeded, shared by all arms)
LR: WSD(total = steps, warmup = steps/10, decay = steps/3), peak 6e-5 (1e-3 from scratch), batch 8
step mod 4 = 0: ordinary window + history cache + memory read
step mod 4 = 1: ordinary window + memory read with exploration
step mod 4 = 2, 3: curriculum batch (when a curriculum is selected), else ordinary window
                   (mod 4 = 3 ordinary windows get no memory)
```

Both optimizers are rebuilt (`HybridMuonAdamW`, same groups as section 11) with gradient clipping at 1.0 and the
null-bias clamp. Branch parameters (M11, M12) get `--scn-lr-mult` (default 10, or 1 from scratch) or
`--read-lr-mult` (10).

### 13.3 Curricula

| `--curriculum` | Module | Content |
|---|---|---|
| `ordered`, `shuffled` | `curriculum.py` (M8) | Eight stages of unlabelled small-world scenes (identity, pairs, perspectives, two links, three links, mixed, novel names, episodic). Six frames: before/after, bigger/smaller, faster/slower, contains/inside, same-as, opposite. `ordered` presents stages in order; `shuffled` permutes batches within each depth stratum |
| `bound`, `roles` | `binding.py` (M9) | Counterbalanced accounts of two independent paths (prefix 20, target 24); `roles` is the matched control with links broken |
| `cue_bound`, `cue_roles` | `cue_contrast.py` (M10-A) | Within-group cue contrast: the memory token multiset is held fixed while the cue or link switches (prefix 20, target 6, micro-batches of 128 rows) |
| `cue_diverse_bound`, `cue_diverse_roles` | `cue_diverse.py` (M10-1b) | The same with diverse phrasings, prefix lengths 12/20/32/64 across four micro-batches, one-link mutual pairs, two-link immediate-vs-derived contrasts and switch cubes; no `TASK:`, `ARRAY:`, `Question:`, `Answer:` or `?` |

All curriculum text uses the procedural entity and code-word lists minus the banned set, passes the leakage
filter, and is generated from a private RNG per batch so content is independent of presentation order. Each
curriculum writes an audit (row counts, rejections and SHA-256 digests of order and exposure) into
`train_summary.json`.

The reference 10M path is Stage 2 → `cue_diverse_bound` (M10-1b), then the M11 one-link fix and the M12 additive
branch (trained on, removed at inference).

### 13.4 Branches and the 2M arm

- `attach_scn(model, percent, mode)` and `attach_read_update(model, mode)` add an M11 or M12 branch to a loaded
  checkpoint. Both branches start with a zero output projection, so the model is unchanged at step 0.
- `configure_read_training` implements the M13 options: `--read-freeze none|inputs|all`, `--read-out-std` (random
  output start instead of zero) and `--read-ramp`.
- `--scratch-2m` starts from a fresh M3-2M-V8K model (hashing the shared random initialization), uses peak LR
  1e-3 and requires `cue_diverse_bound` with integrated memory.
- `--control` selects the legacy memory policy (no M4/M5/M6, no ContextField).

Outputs: `checkpoint_final.pt`, `episodic_keys.npz`, `train_summary.json` in the `--output` directory (which must
not exist).

---

## 14. Evaluation

### 14.1 `TorchSlmEvalBackend`

The backend implements the three calls the benchmark adapters need: `score_continuations`, `generate` and
`embed_words`.

**Prompt layout.** The prompt is encoded, truncated from the left to `max_seq_len − 4 − 16` tokens, and the four
registers are appended. It is run as a prefix-LM: the prompt is the bidirectional prefix, the registers and
continuations are causal.

```
[ prompt (bidirectional) ][ <reg_0..3> ][ continuation tokens … ]
```

**Memory at evaluation.**

1. Query text: `extract_episodic_query_text(prompt)` takes the last block of the prompt, strips `ARRAY:` and
   `ANSWER:` lines, and repeats the `SAMPLE` word three times to weight it.
2. Legacy (M3) retrieval: hybrid two-hop pool (3 + 3) with BM25 weight 0.6 on the query text and 0.4 on a
   dense query (`encode_query_vector` over the prompt-plus-registers prefix, matched against the trained keys in
   `episodic_keys.npz`), BM25 floor `1.2·ln(N)` on stores of ≥ 1,000 episodes; for `R ≥ 4` a cumulative next
   hop adds bridge episodes; at most 8 episodes within `mem_k_tokens = 96`.
3. Optional M4 (`associative_retrieval=True`) and M5 (`bind_evidence=True`) replace step 2.
4. One chunk covers the whole prompt plus registers; memory is encoded once per prompt.

**Scoring.** The prompt is prefilled once at `eval_loops` (8 by default; R12 is also reported). The first token of
each continuation is scored from the prefill's last position. The remaining tokens of all continuations are
scored in one batched pass against the prompt cache expanded to the number of choices, at the same `loops_run`.
The score is the **unnormalized sum** of token log-probabilities. Choices are formatted as `" {choice}\n"`.
CUDA graphs are used when available (batch 1).

**Generation.** Greedy decoding with the KV cache at the same depth, stopping at `<eos>`, at a newline once
something has been generated (`stop_on_newline=True` by default), or at `max_new_tokens` (32).

**Word embeddings.** `embed_words` returns static rows of `E` or contextual Prelude states inside a prompt.

### 14.2 Benchmark adapters (Mode B)

`ModeBChoiceAdapter` builds a few-shot prompt (4 shots) from the suite's own teach episodes. For entailment,
shots come from the MET warm-up chains matched by kind and frame. **Mode B sets `include_premises=False`**: the
held-out chain premises are never written into the prompt, so the only route to them is the episodic store's
pinned premises and what training absorbed. (With premises on, `blind_multihop` expands premises lexically from
the sample word for up to 3 hops, without oracle chain labels.) Other adapters cover sorting (balanced k-means
over static or contextual embeddings, or generative), and the generative intraverbal task.

The headline entailment numbers count correct answers over 1,452 Mode B trials: 702 mutual and 750 combinatorial,
over 53 chains; the isolated metric uses 48 chains (1,332 trials).

### 14.3 Scorecards and full evaluation

- `run_five_pillar_eval` runs all six unmodified suites (VP-MTS, sorting, LRFFC, intraverbal, reading,
  entailment) and writes a JSON scorecard, including the isolated 48-chain slice.
- `python -m dev_slm.eval.full_eval --ckpt … --tokenizer … --store-dir … --keys-path … --out-path …` runs R8,
  R12 and R8 without memory, plus a teach-adapted variant.

### 14.4 Teach adaptation

`teach_adapt.py` attaches rank-4 LoRA (alpha 4) hooks to the Core and Coda linears (Prelude frozen) and trains
for up to 30–60 steps (batch 8, LR 1.5e-4, label smoothing 0.1, early stop at loss 0.75) **only on the suite's
disjoint teach episodes**, then merges the LoRA. It is a separate, labelled measurement, never part of Mode B
headline numbers.

### 14.5 Diagnostics and experiment drivers

| Module | Purpose |
|---|---|
| `m10_diagnostics.py` | Fixed-evidence probes (one-link cue pairs, two-link contrasts, bridge near/far), world-bootstrap intervals |
| `m11.py`, `m11_sweep.py`, `cue_fix.py` | M11 decision runs, capacity sweeps, branch-off checks |
| `m12.py`, `m13.py`, `read_replay.py` | M12/M13 runs, branch removal, replay of reads |
| `fact_keys.py` | Frozen-weight test of fact keys vs episode keys |
| `continuation.py` (eval) | Shared Mode B evaluation of continuation runs (`chains` = `"decide"`, `"confirm"` or `"all"`) |
| `memory_ablation.py`, `context_probe.py`, `recursive_probe.py`, `curriculum_probe.py`, `binding_probe.py`, `binding_transfer.py`, `capabilities.py` | Targeted probes |
| `chain_split.py` | The fixed decide/confirm split of the held-out chains (salted SHA-256 order within each frame, alternating; stored in `chain_split_2m.json`; 27 decide / 26 confirm chains) |
| `pairwise_2m.py` | The issue #32 driver (section 15.3) |

---

## 15. Tools above the model

### 15.1 Workbench UI

`python -m dev_slm.ui --host 127.0.0.1 --port 7860 --runs-dir runs --shards-dir shards --stores-dir stores`
serves a zero-dependency HTTP UI (`dev_slm/ui/index.html`). Endpoints: `/api/health`, `/api/runs` (discovered runs
and compact eval summaries), `/api/stores`, `/api/generate` (cached model loading, side-by-side generation through
`build_reader`) and `/api/memory_search` (store retrieval inspection).

### 15.2 Interactive CLI and sessions

`python -m dev_slm.eval.interact --run m3_10m_v8k_stage2_100m [--session NAME --observe TEXT --slot S]
[--explore --calls 4] --prompt TEXT [--choice A --choice B] [--tokens 32]` generates or scores with the chosen run.
`--session` opens an M7 session under `runs/sessions`; only `--observe` writes to it. `--explore` loads the frozen
store and enables M6.

### 15.3 The 2M pairwise driver (issue #32)

`python -m dev_slm.eval.pairwise_2m run|confirm|collect|plan` runs, per arm and seed, the full recipe at 2M scale:
pretraining (15,259 steps, chunk 128, memory copy 0, ref-NLL), Stage 2 (3,052 steps, warm-up 150, decay 900,
LR 3e-4, prefix 0.25, FIM 0.15, memory copy 0.14, null-bias reset), the 512-step `cue_diverse_bound` curriculum
(M12 off), and decide-chain diagnostics. Arms: `baseline` (1,969,412), `pairwise50` (1,983,412), `dense50`
(1,983,412), optional `pairwise100` (1,989,492) and `m0` (1,952,641). Seeds 1701–1703. The pre-registered rule:
`pairwise50` must beat both `baseline` and `dense50` on a primary metric (fixed-evidence complete answers or
Stage 2 validation loss) by more than twice the pooled seed SD. `confirm` runs Mode B on the confirm chains once,
after the decision.

---

## 16. Files and formats

| File | Format | Written by |
|---|---|---|
| `shards/<name>/tokenizer.json` | HF `tokenizers` JSON | `prepare_corpus` |
| `shards/<name>/curriculum_manifest.json` | schema `dev-slm-wsd-curriculum-v1`: vocab size, target tokens, seed, phase fractions, per-phase train/val tokens | `prepare_corpus --build-wsd-curriculum` |
| `shards/<name>/<phase>/manifest.json` | sources, shares, filter statistics, token counts, vocab size | `prepare_corpus` |
| `shards/<name>/<phase>/train_0000.bin`, `val_0000.bin` | flat little-endian uint16, ≤ 50M tokens, documents end in `<eos>` | `prepare_corpus` |
| `shards/<name>_ref_nll/<phase>/<shard>.ref_nll.u8` | uint8 per token, NLL × 20, aligned with the shard | `rho_weights` |
| `.../ref_nll_meta.json` | vocab size and scoring settings | `rho_weights` |
| `stores/<name>/episodic_store.json` | episodes (tokens, text, surprise, pinned, terms) | `memory.store` |
| `<run>/episodic_keys.npz` | dense keys per episode id (fp16, 128-d) | trainer, continuation |
| `<run>/checkpoint_final.pt` | `{arch, tier, model_cfg, model_state_dict, summary}` (EMA weights) | trainer, continuation |
| `<run>/checkpoint_latest.pt` | model, optimizer and EMA states, `next_step`, tokens, elapsed time, history, RNG states | trainer |
| `<run>/train_summary.json` | config, phases, history, val loss, tokens, GPU-hours, peak VRAM, parameter accounting, optimizer split | trainer, continuation |
| `reports/*.json` | compact scorecards (committed) | eval drivers |
| `runs/sessions/<name>.sqlite` | M7 journal | `SessionReader` |

`load_checkpoint_model` rebuilds `RecursiveSLM` or `DenseBaselineLM` from `model_cfg`; config fields added after
a checkpoint was written take their defaults, so older checkpoints keep loading. Datasets, shards, checkpoints and stores are never committed.

---

## 17. Reproduction recipe

All commands run from the repository root in PowerShell with the project venv.

```powershell
$py = '.\.venv\Scripts\python.exe'
```

1. **Corpus, tokenizer and shards** (streams Hugging Face datasets; about 500M tokens):

```powershell
& $py -m dev_slm.data.prepare_corpus --out-dir shards/dev500m_v3_v8k --build-wsd-curriculum --use-hf --target-tokens 500000000 --vocab-size 8192 --seed 42
```

2. **Stage 2 corpus** reusing the tokenizer. Its `manifest.json` records seed 4242, target 100M tokens,
procedural ratio 0.15, plain-QA ratio 0.35 and replay 0.02, with no TinyStories (realized shares in section 4.5):

```powershell
& $py -m dev_slm.data.prepare_corpus --out-dir shards/dev100m_v3_v8k_stage2 --use-hf --tokenizer-path shards/dev500m_v3_v8k/tokenizer.json --target-tokens 100000000 --seed 4242 --procedural-ratio 0.15 --plain-qa-ratio 0.35 --replay-ratio 0.02 --tinystories-share 0.0
```

The remaining source shares (SimpleStories, SimpleWiki, FineWeb-Edu) were set so the realized mix matches
section 4.5; check them against the manifest's `source_shares` before relying on this command.

3. **Episodic stores**:

```powershell
& $py -m dev_slm.memory.store --shard-dir shards/dev500m_v3_v8k --out-dir stores/dev500m_v3_v8k_store
```

```powershell
& $py -m dev_slm.memory.store --shard-dir shards/dev100m_v3_v8k_stage2 --out-dir stores/dev100m_v3_v8k_stage2_store
```

4. **Self-RHO reference losses** from an earlier own checkpoint with the same tokenizer, one output directory per
phase:

```powershell
& $py -m dev_slm.data.rho_weights --checkpoint <reference>/checkpoint_final.pt --shard-dir shards/dev500m_v3_v8k/phase_b --out-dir shards/dev500m_v3_v8k_ref_nll/phase_b
```

5. **Pretraining** (10M reference):

```powershell
& $py -m dev_slm.train.trainer --shards-dir shards/dev500m_v3_v8k --out-dir runs/m3_10m_v8k_500m --arch m3 --tier M3-10M-V8K --total-steps 15259 --warmup-steps 400 --decay-steps 3052 --batch-size 16 --grad-accum-steps 2 --lr 1e-3 --mem-chunk-size 128 --mem-copy-prob 0.0 --ref-nll-dir shards/dev500m_v3_v8k_ref_nll --store-dir stores/dev500m_v3_v8k_store --seed 42 --resume --print-progress
```

6. **Stage 2**:

```powershell
& $py -m dev_slm.train.trainer --shards-dir shards/dev100m_v3_v8k_stage2 --out-dir runs/m3_10m_v8k_stage2_100m --arch m3 --tier M3-10M-V8K --total-steps 3052 --warmup-steps 150 --decay-steps 900 --batch-size 16 --grad-accum-steps 2 --lr 3e-4 --prefix-lm-prob 0.25 --fim-prob 0.15 --mem-warmup-frac 0.0 --mem-copy-prob 0.14 --mem-chunk-size 128 --init-from-checkpoint runs/m3_10m_v8k_500m/checkpoint_final.pt --reset-null-mem-bias --store-dir stores/dev100m_v3_v8k_stage2_store --seed 42 --resume --print-progress
```

7. **Continuation curriculum** (M10-1b; add `--read-mode additive` for the M12 arm, then evaluate with the branch
removed):

```powershell
& $py -m dev_slm.train.continuation --source runs/m3_10m_v8k_stage2_100m --curriculum cue_diverse_bound --steps 512 --seed 1701 --output runs/m10b_1701
```

8. **Evaluation**:

```powershell
& $py -m dev_slm.eval.full_eval --ckpt runs/m3_10m_v8k_stage2_100m/checkpoint_final.pt --tokenizer shards/dev500m_v3_v8k/tokenizer.json --store-dir stores/dev100m_v3_v8k_stage2_store --keys-path runs/m3_10m_v8k_stage2_100m/episodic_keys.npz --out-path runs/m3_10m_v8k_stage2_100m/eval_full.json
```

9. **Tests**:

```powershell
& $py -m pytest -m "not gpu"
```

The 2M version of steps 5–7 for all arms is `pairwise_2m.py plan` (prints the commands) and `run`.

Checks that a rebuild is faithful:

- `estimate_recursive_params(RECURSIVE_M3_TIERS["M3-10M-V8K"])["inference_total"] == 9,868,292` and the
  instantiated model's `inference_parameters()` sum matches.
- Phase token counts match the manifest (98.0M / 294.0M / 98.0M).
- Pretraining validation loss is close to 2.224 and Stage 2 close to 1.967 with the same seeds.

---

## 18. Departures from v1.2 and known gaps

**Built differently from `SLM_BLUEPRINT.md` v1.2:**

- Vocabulary 8,192 instead of 4,096 for every current run (the code default is still 4,096).
- New in the block: G1 head-wise attention gate, Canon-A/Canon-C depthwise convolutions, Loop-AttnRes depth
  attention instead of the β lerp, one relational KV head with a 32-symbol bank, context-gated diagonal LoRA on
  loops 2..R, partial RoPE 0.75 on M3 tiers. The reference `d_ff` is 1,408 (1,472 in v1.2's 10M).
- Training memory uses chunk size 128 and is BM25-only; evaluation uses one chunk and hybrid dense + BM25.
- Memory is disabled on FIM batches; sleep bridge and memory-copy batches were added; InfoNCE has three terms.
- The full pipeline is pretraining → Stage 2 → a 512-step continuation curriculum, with M4–M7 inference policies
  and M10–M13 branches as opt-in additions.

**Known gaps and cautions** (see `docs/STATUS.md` for the live list):

- No checkpoint has passed any of the benchmark's six mastery gates. The best Mode B score is 588/1,452
  (40.50%), from training with the additive M12 branch and removing it at inference.
- Two-link cue switching on unseen phrasing stays near the floor; combinatorial accuracy trails mutual.
- M6 exploration and M7 sessions are experimental and did not improve entailment.
- The 60M scale has not been trained. The 2M pairwise test (issue #32) is in progress.
- Quality beyond 1,024 positions is untested.
- `SLM_BLUEPRINT.md` and `ARCHITECTURE.md` still describe the planned design and are out of date.
- The model can only generate output tokens; it cannot copy a name from memory. The three-output Coda (section
  19) is proposed to address this and is not implemented.

---

## 19. Planned addition: three-output Coda (M14 and M15)

> **Status: proposal, not implemented.** Nothing in this section exists in the code at `2b90d14`. It records
> design proposal v1.0, "Three-output Coda" (16 December 2026), and maps it onto the code described in sections
> 6 to 14 so it can be built against this blueprint. M14 and M15 are working names. Every setting, name and
> threshold here is a proposal. The proposal targets the existing 2M and 10M models on one 10 GB RTX 3080.
> Section 19.10 lists the points where the proposal is silent or the current code forces a choice.

### 19.1 What changes

Today the normalized Coda output goes through one tied head (6.9), so every output token must be **generated**
from the 8,192-token vocabulary. The proposal keeps the Prelude, the recursive Core, the Coda and the tied head
unchanged. It adds two ways to answer by pointing into the retrieved evidence, and a learned router that mixes
the three ways at every output decision:

| Route | Emits | Mechanism |
|---|---|---|
| A. Generate | 1 ID | The existing tied head: `P_vocab = softmax(project_logits(h))` |
| B. Copy token | 1 ID | A pointer selects one eligible source position `i` and emits its original ID |
| C. Copy span | 2 to 12 IDs | A pointer selects a start `i` and an end `j` inside one source record and emits `ID[i..j]` in order |

All three routes write to **one output stream**. Every emitted ID, whichever route produced it, is fed back
through the model and advances the KV and convolution caches exactly like a generated token (19.8).

Worked example from the proposal. The stored observation is "John owns a brown dog named Korvalix." and the
question asks for the pet's name and species:

| Route | Visible text | What the model does |
|---|---|---|
| Generate | His pet is a | Predicts the next words through the tied head |
| Copy token | dog | Selects the one source ID for "dog" |
| Generate | named | Connects the two facts in ordinary language |
| Copy span | Korvalix | Emits the four source IDs for `K` / `or` / `val` / `ix` in order |
| Generate | . | Finishes the sentence and predicts when to stop |

The motivation is that copying separates **selecting** the right evidence from **spelling** it. Exploratory
probes (19.2) found the model often produces the right first token of an unfamiliar name but not the rest.

The work is built in two stages:

- **M14** sets a baseline with no architecture change: developmental retention, category bias and evidence
  coverage (19.3).
- **M15** adds copying: a small, controlled token pointer first, then spans once source boundaries and cache
  updates pass their tests (19.4 to 19.8). It scales to 10M only if the model selects the right entity and
  keeps its spelling (19.9).

### 19.2 Baseline evidence to reproduce first

These are exploratory results from 16 December. They come from the local M3 `eval_full.json` files, the M12
additive-inference export, and probes that ran in memory **without saved per-item logs**. Reproduce them before
choosing a model.

**Category understanding** (10M checkpoints):

| Checkpoint | Intraverbal | Contextual sorting |
|---|---:|---:|
| M3 with 4,096 tokens | 13/500 | 48.1% |
| M3 with 8,192 tokens | 3/500 | 38.5% |
| Stage 2 with 8,192 tokens | 8/500 | 37.7% |
| M12 reference export | 9/500 | 38.4% |

Intraverbal used eight loops, four demonstrations and the legacy reader. Sorting averages 64 clustering starts
on the same quick-test items; those starts measure clustering sensitivity, not training-seed variation. The 4K
model answered "tool" verbatim on 86 of 92 direct category questions, and all ten correct answers were tools.
Contextual sorting uses Prelude embeddings and bypasses the Coda, so it checks semantic organization
independently of the output head.

**Evidence and answer selection** (M12 weights fixed):

- A recognized answer appeared in the packed sources on 91 of 92 category questions under legacy retrieval and
  40 of 92 under recursive retrieval. Text overlap can come from an unrelated fact, so the subject and relation
  must be verified before counting a retrieval success.
- In a two-dog probe the correct name ranked first on 26 of 48 questions, and both owners' names were correct in
  only 2 of 24 paired cases. Swapping owners and evidence order exposes a preference for one name.

**Exact reproduction.** With one relevant observation supplied directly, M12 generated the correct first token
for 10 of 12 unfamiliar names, but only one complete name appeared. It produced "Korgs" for Korvalix and
"Terval" for Tervalon.

**First decision.** If a model copies a supplied name but fails when a second dog appears, the problem is
selection. If it picks the right source and truncates the name, the problem is span boundaries and decoding.

### 19.3 M14: matched retention continuation

All arms start from the same Stage 2 checkpoint (`runs/m3_10m_v8k_stage2_100m`). Changes to the training mix
are kept separate from changes to retrieval and output. Vocabulary, optimizer, batch sizes, learning rate,
prompt format, memory budget and evaluation seeds stay fixed within each comparison.

| Arm | Scored target tokens | Purpose |
|---|---|---|
| Reference | No updates | Measure the starting checkpoint |
| Current recipe | 100% current mix | Reproduce the corrected relational curriculum and its original prose batches |
| Retention recipe | 80% current mix, 20% developmental replay | Replace a fifth of the scored budget with broader language examples |
| Exposure control | 80% current mix, 20% ordinary prose | Test whether reducing relational exposure alone explains the effect |

- Recipe: the continuation trainer (section 13) with the `cue_diverse_bound` curriculum and M12 steering off.
- Budget: 512 updates of 3,072 scored tokens, which is 1,572,864 per trained arm. This matches the continuation
  trainer's batch of 8 windows × 384 target tokens.
- The replacement share is rounded to whole training examples, and the achieved shares are logged. Both
  replacement arms reuse the same retained 80%.
- Checkpoints are compared at steps 0, 128, 256 and 512.

**What to replay.** Varied language: everyday prose, short exchanges, fill-ins and passages from permitted,
filtered sources, including category membership, features and functions phrased in different ways. Common
answers are balanced so "tool" cannot dominate. New synthetic material uses independent items and templates and
excludes benchmark questions, answer lists, held-out chains and their paraphrases. The forward-only corpus
policy (4.2) and its separate replay accounting are kept.

**Checking the cause.** Each frozen checkpoint is crossed with both readers (legacy and M6) and with memory off.
A second comparison freezes the evidence IDs. Answer coverage is recorded before and after packing, broken down
into retrieval, truncation and replacement.

**What to report.** Raw Intraverbal accuracy by rung, direct category accuracy by class, the most frequent reply,
the number of distinct answers, static and contextual sorting, and prose loss. Eight-label rankings and
bias-corrected scores go in a diagnostic appendix, and any calibration is fitted on development data only.

Vocabulary, objective weights and architecture changed together in the older runs. Those factors are separated
one at a time only after this matched continuation. A new Coda can still affect sorting indirectly through
shared training.

### 19.4 Source provenance

A pointer needs a reliable map from each source state to the original token. The map is built once for each
selected set of evidence. The output layer must **never** point into a compressed centroid (such as a context
field well, 9.6) or rebuild source IDs by re-tokenizing displayed text.

**Phase 1: episodic evidence only.** Sources are the positions of the existing memory pool: the same `K_mem = 96`
packed positions the Core already reads (7.4), with the same gather index `chunk_tok_flat_idx`. Each packed
position carries:

| Field | Meaning | Required check |
|---|---|---|
| `token_id` | Original vocabulary ID | Matches the source record at its offset |
| `source_kind`, `record_id` | Episode, passage or journal record | Identifies one original observation |
| `offset`, `version` | Position in the record, and its revision | Offset rises by one inside a span; version stays fixed |
| `valid`, `visible` | Padding and permission masks | Applied before every normalization |
| `k_start`, `k_end` | Projected Prelude states | Gathered with the same packed index as the ID |

What the current code already has, and what is missing:

- `pack_chunk_episodes` (7.4) builds the token tensor `unique_ep_ids` `[U, max_ep_len]` and the flat index
  `u_idx · max_ep_len + offset`. So `token_id` is `unique_ep_ids.flatten()[chunk_tok_flat_idx]` and `offset` is
  the flat index minus `u_idx · max_ep_len`. The batch does **not** keep the store episode ID of each unique
  episode, so `record_id` must be added.
- `encode_episodic_memory` keeps only the projected memory K/V and the episode index of each packed position
  (`EncodedEpisodicMemory`, 7.8). The pointer needs three more per-position tensors, encoded once per prompt like
  the memory K/V: the source IDs, the eligibility mask and the projected start/end keys.
- M5's `pack_bound_evidence` (8.2) concatenates a group's observations into a temporary episode in a throwaway
  store, which loses the original records. Provenance must be recorded before grouping, so that each window
  position maps back to `(record_id, offset)` and no span crosses the join between two observations.
- Packing truncates the episode that crosses `K_mem` (7.4). Only visible positions are sources. A name cut off by
  packing can be completed only by generation, so the M14 coverage report must count truncation separately.
- Training pools already exclude any store episode that occurs verbatim in the row's own window
  (`exclude_self_window=True`, 7.5), which covers "never copy from the row's own target window".

**Phase 2, only after the episodic tests pass.**

- **Local passage.** Original visible passage tokens and user observations become sources, using causal states
  for streamed text. A separate mask removes instructions, few-shot examples and answer arrays. The first test
  uses a shared 96-position cap and reports how positions are split between sources.
- **Journal (M7).** Enabled only in explicit interactive sessions and kept closed during benchmarks. On a
  correction, the old version leaves retrieval and copying, its cached keys are invalidated and the affected
  history is rebuilt. Both recall channels (memory and KV replay, 8.4) must keep provenance.

**Hard boundaries.**

- A span stays inside one original record, uses consecutive offsets and contains only eligible positions.
- Ineligible: padding, special tokens, registers, the null memory slot, superseded facts, demonstrations, answer
  arrays and labels.
- No future text, including the training row's own target window or its duplicate in the store.
- A passage may legitimately contain the answer: its visible text is kept, but a held-out answer field is
  excluded.
- Under no-premises evaluation (Mode B, 14.2) the episodic source is the frozen pretraining store. Benchmark
  premises are never injected.

**Failure behaviour.** A position that cannot be traced to an eligible source is masked. With no eligible
positions the router is forced to generate. With only isolated tokens (no legal pair) span copying is disabled.

### 19.5 Router and pointer

Inputs for one output decision at position `t`:

- `h = final_norm(coda(h_R))[t]`, the same normalized state the tied head reads (6.9).
- `x[i]`, the contextual Prelude states of the eligible source positions in that position's memory pool. In
  training each 128-token chunk has its own pool (7.5), so position `t` uses pool `⌊t / 128⌋`, the same pool the
  Core reads at that position. At evaluation there is one pool per prompt.

```
g    = softmax(mask(W_router h + b_router))              # 3 routes: generate, token, span
a[i] = dot(Q_start h, K_start x[i]) / sqrt(r)            # start score, shared by token and span copying
b[j] = dot(Q_end h,   K_end x[j])   / sqrt(r)            # end score
T[i]    = softmax over eligible positions of a           # token pointer
S[i, j] = softmax over valid pairs of (a[i] + b[j])      # span pointer, normalized jointly over pairs
```

- `Q_start`, `Q_end` map `d → r`; `K_start`, `K_end` map `d → r`. All four are bias-free. `W_router` is
  `3 × d` with a bias of 3. The rank is `r = 16` for the 2M pilot and `r = 32` for 10M.
- A **valid pair** has length `j − i + 1` between 2 and 12, both ends in the same record with consecutive
  offsets, and every position from `i` to `j` eligible. Within one record, packed positions are contiguous, so
  the valid pairs form a band of at most 11 lengths per start. That gives at most 990 pairs over 96 positions
  before record masks.
- A one-token answer always has the token route when it is enabled. An occurrence longer than 12 IDs is copied
  with several actions.
- **Router mask.** The token route is masked when no position is eligible, and the span route when no valid pair
  exists or the arm has no span route. When everything is masked, `g = (1, 0, 0)` and the output equals the
  baseline head.
- **Initialization.** `W_router = 0` with biases `(2, 0, 0)`, so generation starts with about 79% of the mass
  wherever sources exist. Pointer projections use the normal linear initialization. Actual route usage and
  gradients are monitored.
- Keys are computed once per prompt from the gathered source states, alongside the memory K/V. Only the
  allowed length band is scored. Pointer scores and all log-sums use fp32.

**One word can have several sources.** The probability of one emitted ID `y` is the generator's share plus every
matching pointer position. If the same token appears twice in the sources, both count:

```
P(emit one ID y)          = g[G] · P_vocab(y) + g[T] · Σ_{i : ID[i] = y} T[i]
P(copy source i through j) = g[S] · S[i, j]
```

Longer actions get their own probability in the sequence calculation (19.7).

### 19.6 Parameter budget

Four bias-free `d × r` projections plus a three-way router with bias cost `4·d·r + 3·d + 3` inference
parameters. Pointer and router weights are used at inference, so they count against the tier cap. The 10M
baseline is the M12 reference with the training-only steering branch removed (9,868,292, section 6.3).

| Model | d / r | Baseline | Added | Total | Margin under cap |
|---|---|---:|---:|---:|---:|
| 2M pilot (M3-2M-V8K) | 256 / 16 | 1,969,412 | 17,155 | 1,986,567 | 13,433 |
| 10M (M12 reference) | 512 / 32 | 9,868,292 | 67,075 | 9,935,367 | 64,633 |

Per-arm counts follow from the matched controls in 19.9. These are derived from the formulas and still have to be
asserted against instantiated models in tests:

| Arm | Added parameters | 2M (`r = 16`) | 10M (`r = 32`) |
|---|---|---:|---:|
| G | 0 | 0 | 0 |
| T, and its control | `2·d·r + 2·d + 2` | 8,706 | 33,794 |
| S, and its control | `4·d·r + 2·d + 2` | 16,898 | 66,562 |
| TS, and G+ | `4·d·r + 3·d + 3` | 17,155 | 67,075 |

Any future router features are counted separately.

**Runtime.** At `r = 32` and 96 sources the two pointer dot products cost 6,144 multiply-accumulates per query.
Key projections, normalization, vocabulary logits and cache updates add to that.

### 19.7 Training objective: exact sequence loss

A correct target can be generated, copied one token at a time, copied as a span, or assembled from several
routes. The loss sums the probabilities of **every** valid way to produce it.

The sum is exact because the model's state depends only on the emitted token prefix: a span that emits
`y[t..t+L−1]` leaves the caches exactly where generating those tokens one by one would. The selected evidence is
frozen for the response, and no route-specific state persists between actions. So one ordinary teacher-forced
forward pass gives every quantity the sum needs. The model forward does not change; only the final loss term
does.

In label space (the collator's `ntp_labels`, where `y[t]` is the token after position `t` and `−100` means
ignored, 5.1):

```
# per position t, from the same forward pass, in fp32
e[t]    = log( g[G]·P_vocab(y[t]) + g[T]·Σ_{i : ID[i] = y[t]} T[i] )                        # one-ID actions
s[t, L] = log( g[S] · Σ_{valid (i, i+L−1) with ID[i..i+L−1] = y[t..t+L−1]} S[i, i+L−1] )    # L = 2..12; −inf if none

# segments: maximal runs of scored labels; a segment also ends after an <eos> label
for each segment [a, b):
    F[a] = 0;  F[a+1 .. b] = −inf
    for t in a .. b−1:
        F[t+1] = logaddexp(F[t+1], F[t] + e[t])
        for L in 2..12 with t + L ≤ b:
            F[t+L] = logaddexp(F[t+L], F[t] + s[t, L])
    seq_logp += F[b]

loss_final = − Σ seq_logp / (number of scored labels)
```

Rules:

- Normalize over **all** legal actions before looking at target matches, and never renormalize using the
  remaining gold length.
- The scored stop boundary is included. Special IDs are ineligible sources, so `<eos>` and other stop tokens can
  only be generated, and no span can cross them.
- Split at ignored labels and at example boundaries. Carry the forward state across computation chunks: compute
  `e` and `s` in the same 4,096-token chunks as `checkpointed_mtp_ce_loss`, keep them as `[B, T]` and
  `[B, T, 11]` fp32 tensors, and run the sum over the whole sequence afterwards.
- If the token and span routes carry no mass (feature off, or no eligible sources), `e[t] = log P_vocab(y[t])` and
  every `s = −inf`, so the loss equals ordinary next-token cross-entropy exactly.

**Loss integration.** Only the final next-token term changes, and only in enabled arms. Deep supervision on the
midpoint state (10.3), the auxiliary MTP heads (10.1), register JEPA (10.4) and the retrieval losses (7.11)
stay the same in every arm. Self-RHO reference weighting (10.2) is disabled for the comparison unless a
consistent sequence objective is specified.

**Policy boundary.** Token copying alone still fits ordinary next-token likelihood. Variable-length actions
introduce a sequence objective, which is an experimental extension of the locked training specification. The
original path stays available.

### 19.8 Decoding and scoring

1. **Action choice.** Actions that emit the same ID sequence are merged. Decoding starts with greedy action
   selection. A small beam is compared on development data with a fixed emitted-token budget.
2. **Commit.** All IDs of the selected action are committed in order. Position, attention KV caches (one per
   stream, 9.2) and Canon convolution states advance for every ID. A span is fed as one cached multi-token call
   with a causal mask inside it, like a prefill. It must match token-by-token replay.
3. **Limits.** A span may not exceed the remaining generation budget or cross a stop boundary (generation stops on
   `<eos>` or a newline, 14.1). Routing resumes only after the whole action is consumed.
4. **Forced-choice scoring.** Every candidate is scored with the same sequence sum (19.7), including the same
   terminating delimiter (" choice\n", 14.1). Answer options stay outside the copy pool; in phase 1 that holds
   automatically, because options are in the prompt and sources come only from memory. Evidence is frozen across
   candidates, which the current backend already does by encoding memory once per prompt (9.2).

**CUDA graphs.** Pointer arms run in eager mode first. The existing graph buckets (9.4) cover continuation tails
of length 4 or 8, not span commits of up to 12 IDs. Graphs are enabled for pointer arms only after numerical
agreement with eager decoding.

### 19.9 Experiments and decision gates

The retention recipe is frozen before heads are compared. 2M pilots train from initialization: first a short
engineering screen, then matched training for the selected comparisons. Architecture, examples, scored tokens,
source limits, held-out splits and seed order stay aligned.

| Arm | Routes | Question |
|---|---|---|
| G | Generate | What does the unmodified baseline achieve? |
| G+ | Generate with added capacity | Does extra capacity alone explain a gain? |
| T | Generate and copy one ID | Does a position pointer improve factual recall? |
| S | Generate and copy 2 to 12 IDs | Does committing to a whole span help? |
| TS | All three | Does the combined router beat the simpler arms? |

**Matched capacity controls.** They add the same number of parameters without any pointer:

- G+ (matches TS): two bias-free rank-`r` residual projections and a three-way gate over the original state and
  both alternatives.
- T's control: one low-rank residual and a two-way gate.
- S's control: two projections and a two-way gate over the original state and their combined residual.
- Counts are recorded for every arm (19.6).

**Training examples.** The existing memory-copy sampler (7.7) is adapted: name lengths vary, ownership is
swapped, and some passages have the answer absent from memory. These examples go into the same scored budget in
every arm. Matches come from exact target IDs, never from route labels.

**Fixed evidence before open retrieval.**

- **Reproduction.** 256 held-out names in each length band of 1, 2–4, 5–8 and 9–12 IDs, with one correct
  observation supplied. Record first-token success, the exact normalized answer, exact source IDs, span start
  and end errors, and whether the answer was embedded in extra text.
- **Selection.** 256 independent worlds with two owners and equally long names. Ask about each owner, swap the
  names, then reverse the evidence order. Score both answers per assignment and all eight per world. Count
  correct-looking names given to the wrong owner.
- **Corrections and abstention.** Replace a fact, add irrelevant passages, remove support or offer conflicting
  evidence. Measure stale copies, unsupported copies, and answers when generation is required. Separately verify
  that invalidated records are never addressable.
- **Transfer.** Repeat with real retrieval and track source recall, selection given support, and answer
  exactness. Assess prose, Intraverbal, sorting, VP-MTS, LRFFC, Reading, and mutual and combinatorial
  entailment. At final evaluation, report the official 53-chain and the isolated 48-chain results separately.

**Split discipline.** Confirmation uses fresh names, phrasing and worlds. The pairwise study's reserved chains
(the confirm half of `chain_split_2m.json`, 14.5) are excluded from development. Model selection uses only
development items, and previously inspected suites are labelled as regression checks.

**Gates for scaling to 10M.**

| Gate | Requirement |
|---|---|
| Benefit | Across seeds 1701, 1702 and 1703: a mean gain of at least 10 percentage points over both G and the arm's matched capacity control on exact reproduction of 5–12 ID names; a positive gain in every seed; and a paired 95% bootstrap interval above zero over held-out worlds. Seed variation is reported separately. |
| Retention | At most a 2 percentage point mean decline versus G on paired owner selection, Intraverbal, contextual sorting, or either entailment family. Prose loss within 0.03 nats per token of G. Uncertainty is reported, and inconclusive cases are marked for replication. |
| Deployment | Zero illegal copies, measured peak memory below 10 GB, and inference parameters below the tier cap. Throughput and latency are recorded. |

If TS shows no consistent extra benefit, T or S is preferred. If no arm passes, the original checkpoint stays.

### 19.10 Build order, required tests and open points

Everything is built behind a configuration that is **off by default**. With it off, no modules are created,
the state dict is unchanged, old checkpoints load as before (6.2), and the scoring interface and outputs stay
identical. No benchmark edits, external pretrained weights or supervision from benchmark answers enter the plan.

| Order | Code under `dev_slm/` | Deliverable |
|---|---|---|
| 1 | `eval/scorecard.py`, `eval/adapters.py` | Reproducible M14 baseline, per-item outcomes and a response-bias report |
| 2 | `memory/batcher.py`, `memory/association.py` | Original record IDs, offsets and masks carried through packing and M5 grouping |
| 3 | `config.py`, `model/recursive.py`, new `model/pointer.py` | Feature flags, exact parameter counts, projected keys, router and banded span scores |
| 4 | `model/layers.py`, `train/trainer.py` | Sequence loss, matched controls, gradient and memory telemetry |
| 5 | `eval/torch_backend.py`, `eval/recursive_reader.py`, `eval/session.py` | Eager decoding, forced-choice parity, replacement handling and trace logs |

**Tests required before any training.**

- Route probabilities sum to 1. Duplicate IDs, empty source sets, repeated spans and invalid boundaries are
  handled.
- The forward sum and its gradients match brute-force enumeration of all action sequences on short strings.
- Perturbing future labels leaves earlier predictions identical.
- Cached and uncached outputs match, including convolution state, and a committed span matches token-by-token
  replay.
- Old checkpoints give identical outputs with the feature off.
- With token and span mass at zero, the loss equals next-token cross-entropy.
- The instantiated parameter count equals the 19.6 formula for every arm.
- Runs start in eager mode; CUDA graphs come only after numerical agreement.

**Open points** (the proposal does not settle these, or the current code forces a choice):

1. **Which source states.** The Prelude encodes episodes bidirectionally into `x_ep` (7.8). The memory K/V use
   `x_ep` plus the `[MEM]` segment embedding, and M10 (8.5) replaces them with refined states. The pointer should
   pick one, most simply the untagged `x_ep` gathered with `chunk_tok_flat_idx`.
2. **`<caps>` is a control token inside text.** ID 11 marks ALL-CAPS words (3.2). Excluding every special token
   would make ALL-CAPS words uncopyable, so it needs an explicit allow rule or an accepted limitation.
3. **Router warm start.** With biases `(2, 0, 0)`, generation holds about 79% of the mass wherever sources
   exist, so at initialization a token that only the generator can produce costs up to `−ln 0.79 ≈ 0.24` nats
   more than in the baseline. Exact baseline equivalence holds only when the feature is off or no source is
   eligible.
4. **Frequency floor.** The proposal disables Self-RHO reference weighting. It does not say whether the
   frequency floor (10.2) stays in the comparison.
5. **Chunked pools.** Training uses one memory pool per 128-token chunk, so source tensors, eligibility and
   span bands are per chunk, and a decision at position `t` must use the pool of chunk `⌊t / 128⌋`.
6. **Cost of the sum.** The sequence sum is sequential over positions (1,024 steps of 12 updates per window). It
   needs a vectorized loop over the batch, or a custom forward-backward, to keep step time reasonable.

---

## 20. Candidate upgrades: Prelude and loop input

> **Status: candidates, not implemented and not scheduled.** These are four ideas from recent papers for the
> Prelude and the place where it feeds the Core loops. The evidence figures are quoted as reported by the papers
> or by summaries of them, and were not re-checked for this document; two of them came from summaries rather than
> the papers' tables, as noted. All the evidence comes from much larger models (100M parameters and up) or from
> synthetic tasks; none was measured at 2M to 10M. The code facts, shapes and parameter counts below were checked
> against this repository.

### 20.1 What the Prelude feeds today

The Prelude output `x_pre` (6.7) has several readers. An upgrade must say which of them it changes:

| Reader | What it takes | Section |
|---|---|---|
| Core loop `r = 0` | `h_in = x_pre`, raw | 6.8 |
| Core loops `r ≥ 1` | `x_pre` as one source of the softmax depth mix | 6.8 |
| Value residual | The Prelude's sensory values `v0`, fed to every loop | 6.6, 6.8 |
| Register JEPA target | Detached mean of `x_pre` over the 32 positions after the registers | 10.4 |
| M10 query context | Mean of `x_pre` over the query positions | 8.5 |
| Episode encoder | The same Prelude block run bidirectionally over memory episodes, giving `x_ep` | 7.8 |
| InfoNCE pool and dense keys | Episode means of `x_ep`, projected by `W_k_mem` | 7.10, 7.11 |
| Dense query, word-embedding probe, contextual sorting | Prelude states | 7.10, 14.5 |

The memory K/V projection applies the Core's own `n1` RMSNorm first, so it does not depend on the scale of
`x_ep`.

Parameter headroom under the tier caps:

| Model | Inference params | Headroom | Headroom with the three-output Coda TS (19.6) |
|---|---:|---:|---:|
| M3-2M-V8K | 1,969,412 | 30,588 | 13,433 |
| M3-10M-V8K (M12 reference) | 9,868,292 | 131,708 | 64,633 |

The M11 branch at 2M uses part of the same headroom (1,983,412 parameters at 50%, 1,989,492 at 100%, 6.3).

### 20.2 Upgrade 1: normalize the Prelude output on the loop path (Parcae, April 2026)

**Idea.** Parcae applies a LayerNorm to the Prelude output and limits how strongly that output is fed back into
each loop.

**Reported evidence.** The norm alone cut validation loss from 2.98 to 2.95 and stopped late-training loss spikes,
in models from 100M to 1.3B parameters. The paper also found that choosing loop depth per sequence instead of per
batch removed spikes.

**Fit with this model.**

- The injection limit is largely in place already. Loops `r ≥ 1` take a softmax mix of `x_pre` and recent
  states, so the weight on `x_pre` can never exceed 1. What is missing is control of its **scale**: `x_pre` is
  the Prelude's raw residual stream, and loop `r = 0` receives it unmixed.
- Depth here is sampled **per batch**: one `R ~ U{2..8}` for every row of a step (12.3). Per-sequence depth would
  run each step to the batch's largest `R` and freeze rows that reached their own depth, using the same row
  masking as early exit (6.8).

**Build.** `x_loop = RMSNorm_pre(x_pre)` replaces `x_pre` only as the input of loop 0 and as the `x_pre` source
of the depth mix. The JEPA target, M10 query context, episode encoder, InfoNCE pool, dense keys and value
residual keep the raw Prelude states, so retrieval and the auxiliary losses do not change.

**Cost.** One RMSNorm weight vector: 256 parameters at 2M, 512 at 10M (a LayerNorm with bias would double that).

**Caveat.** Unlike upgrade 2, the norm changes the function at initialization: `RMSNorm(x_pre) ≠ x_pre`. It fits
from-scratch arms such as the 2M pairwise test (issue #32). To warm-start from an existing checkpoint, blend it
in instead: `x_loop = x_pre + λ·(RMSNorm_pre(x_pre) − x_pre)` with a learned `λ` starting at 0. That blend is a
suggestion, not part of Parcae.

### 20.3 Upgrade 2: give each loop its own identity at the loop input

**Reported evidence.**

- **Hyperloop** (April 2026): a learned per-loop embedding plus per-loop gates. A 135.7M looped model went from
  perplexity 14.85 to 14.40, beating a 238M plain transformer (14.65).
- **HelixLoop** (posted 15 December 2026): a gate at each loop exit, initialized so training starts exactly at
  the old model. At 140M, validation loss went from 2.780 to 2.750.
- **Multi-Head Attention Residuals** (July 2026, optional): splits the depth mix into heads over channel groups.
  It adds no parameters but gained only 0.001 to 0.028 in loss.

**Fit with this model.** Today the only loop-specific parts are the entry LoRA and entry memory K/V on loop
`r = 0` (6.8). Loops `r ≥ 1` share one depth query `w_depth_q [d]` and get no signal saying which loop they are.

**Build, all parts starting exactly at the current model:**

| Part | Shape | Initialization | Effect |
|---|---|---|---|
| Per-loop depth query | `w_depth_q[r]`, one `[d]` vector for each of `r = 1 … 7` | Copies of the current `w_depth_q` | Early loops can lean on `x_pre`, later loops on recent states |
| Per-loop embedding | `e_loop[r]`, one `[d]` vector for each of `r = 0 … 7`, added to `h_in` | Zero | Tells the shared Core block which loop it is running |
| Per-loop exit gate | `γ[r]`, scalar or `[d]`: `h_r = h_in + γ[r] ⊙ (Core(h_in) − h_in)` | One | Lets each loop scale its own update (HelixLoop) |

Because each part starts at the current function, it can warm-start from existing checkpoints as well as train
from scratch. The embedding is added to `h_in`, so it also shifts the memory bias query, which is computed from
`h_in` (7.9).

**Cost** (inference parameters):

| Part | 2M (`d = 256`) | 10M (`d = 512`) |
|---|---:|---:|
| Per-loop depth queries (6 extra vectors) | 1,536 | 3,072 |
| Per-loop embeddings (8 vectors) | 2,048 | 4,096 |
| Exit gates, scalar or per channel | 8 or 2,048 | 8 or 4,096 |
| Multi-head depth mix | 0 | 0 |

**Catches.**

- **Loops beyond training.** Training uses at most 8 loops (`r = 0 … 7`), but full evaluation also reports R12
  (`r_eval_max = 12`, 14.3). Loops 9 to 12 (`r = 8 … 11`) must reuse loop 8's parameters, for example by indexing
  with `min(r, 7)`.
- **Uneven training.** With `R ~ U{2..8}`, loop `r` runs only on steps where `R > r`. Loops 0 and 1 run on every
  step, but loop 7 runs on only 1 step in 7. Its own parameters get about a seventh of the updates of the
  early loops.
- **Inference plumbing.** The per-loop parameters must be indexed by loop number in the cached Core step
  (`_core_loop_step_cached`) and in the CUDA graph runner, where one `loopN` graph currently serves every loop
  index (9.4). That graph would need the loop's parameters as an input buffer.

### 20.4 Upgrade 3: measure whether one Prelude block is enough (ETD, ICLR 2026)

**Idea.** ETD sets the encoder depth at the point where the layer-to-layer change in hidden states flattens out.

**Reported evidence.** On OLMo-2 1B, 1 encoder layer instead of 7 lost roughly 2 to 3.5 points on several
benchmarks. This figure came from a summary of the paper's table, not the table itself.

**Why not simply add a block.** One more Prelude block costs exactly 446,080 parameters at 2M (22.7% of
1,969,412) and 2,827,392 at 10M (28.7% of 9,868,292), far beyond the headroom in 20.1. Loop `r = 0`, with its
entry LoRA and entry memory K/V, already acts as a cheap second Prelude layer.

**Free test on an existing checkpoint.** Measure how much the hidden state changes at each step of
`x0 → x_pre → h_0 → h_1 → … → h_{R−1}`: the mean `1 − cos` and relative norm change per token, on validation
windows, at 8 and 12 loops, with memory on and off. The early-exit code already computes `1 − cos` between
consecutive loop states (6.8), but no script runs this sweep yet. If the change at the first Core loop
(`x_pre → h_0`) is much larger than at later loops, the first loop is still doing encoder work, which suggests
the Prelude is too small.

### 20.5 Upgrade 4: add the two missing Canon positions to the Prelude (Physics of LMs 4.1, v2 July 2026)

**Idea.** Every block here already has Canon-A (after `n1`, before attention) and Canon-C (after `n2`, before the
MLP), both causal depthwise convolutions of width 4 with no bias, applied as `x + conv(x)` (6.6). The paper's
full setup adds **Canon-B** on the Q/K/V projections and **Canon-D** inside the MLP.

**Reported evidence.** Per a summary of the paper, one layer with RoPE plus Canon learns perfect copying at width
16, against 128 or more without Canon. Copying and binding are this model's weak spot (19.2). The evidence comes
from synthetic tasks, and nothing in it tests looped models.

**Cost in the Prelude only** (width-4 kernels, no bias, using the checked projection widths: Q is `H_q × 64`, K
and V are each `H_kv × 64`):

| Position | Channels at 2M | Params at 2M | Channels at 10M | Params at 10M |
|---|---:|---:|---:|---:|
| Canon-B on Q, K, V | 256 + 128 + 128 | 2,048 | 512 + 128 + 128 | 3,072 |
| Canon-D on the SwiGLU gate and up projections | 2 × 320 | 2,560 | 2 × 1,408 | 11,264 |
| Canon-D after gating instead | 320 | 1,280 | 1,408 | 5,632 |
| **Total (B + D on gate and up)** | | **4,608** | | **14,336** |

So "under 5K" holds at 2M; at 10M the cost is 8,704 to 14,336, depending on where Canon-D sits.

**Catches.**

- **New cache state.** Every Canon position keeps a rolling 3-step state for cached decoding. Canon-B and Canon-D
  add two states to the Prelude's entry in `RecursiveKVCache` (9.2), with 512 and 640 channels at 2M. The CUDA
  graph buffers (9.4), the context field (which keeps convolution states exactly, 9.6) and the session code must
  carry them.
- **Bidirectional episodes.** The Prelude encodes memory episodes with bidirectional attention, but its Canon
  convolutions stay causal. Canon-B and Canon-D would keep that mix.
- **Value residual.** Canon-B on V changes `v0`, which the Prelude passes to every Core loop (6.8), so the change
  reaches all loops and not just the Prelude.

### 20.6 Budget and suggested order

All the small upgrades together fit under every cap. Using per-channel exit gates and Canon-D on both projections,
they cost:

| Upgrade | 2M | 10M |
|---|---:|---:|
| 1. Loop-path norm | 256 | 512 |
| 2. Per-loop depth queries, embeddings and exit gates | 5,632 | 11,264 |
| 4. Canon-B and Canon-D in the Prelude | 4,608 | 14,336 |
| **Total** | **10,496** | **26,112** |

That is under the 13,433 (2M) and 64,633 (10M) left after the three-output Coda. At 2M it is also under the
headroom left by the M11 branch at 50% (16,588) and, by 12 parameters, at 100% (10,508), but not under both the
M11 branch and the three-output Coda together. Upgrade 3 is a measurement, so its only cost is
evaluation time.

A suggested order, cheapest and least confounded first:

1. Run the free depth-change measurement (20.4) on the existing 2M and 10M checkpoints.
2. Try the per-loop identity (20.3). It starts exactly at the current model, so it can warm-start.
3. Try the loop-path norm (20.2) in from-scratch 2M arms, or warm-started through the `λ` blend.
4. Try the Canon positions (20.5) last, since their evidence is synthetic and they touch the cache format.

Each comparison must keep the project's rules: equal training token budgets across arms, a matched-capacity
control where parameters are added, the decide/confirm chain split (14.5), and an exact parameter count asserted
in tests.

---

## 21. Appendix: constant table

Constants of the as-built system. The proposed three-output Coda's settings (rank 16 or 32, span lengths 2 to
12, router biases 2/0/0, seeds 1701 to 1703) are in section 19, and the candidate Prelude upgrades' costs are in
section 20, not here.

| Constant | Value | Where |
|---|---|---|
| `V` | 8,192 (code default 4,096) | tokenizer, config |
| Control tokens | 16 (IDs 0–15) | `pretokenizer.CONTROL_TOKENS` |
| Byte tokens | 256 (IDs 16–271) | `bpe.py` |
| `T` | 1,024 (+1 for labels) | config, sharding |
| Head width | 64 | config |
| RoPE theta | 10,000; fraction 1.0 or 0.75 | `layers.py` |
| Registers | 4; inserted after 2–4 boundaries | collator |
| MTP | 3 heads, t+2..t+4, weight 0.2 | config, loss |
| Prefix length | U[64, T − 68] at T = 1024 | collator |
| FIM span | 4–24 tokens, sentinel ID 10 | collator |
| R (train / eval) | U{2..8} / 8 (3–12) | config |
| Loop-AttnRes window | 4 | config |
| β (no AttnRes) | 0.25·σ(g_beta), g_beta = −0.4 | recursive.py |
| V0 gate | σ(g_alpha), g_alpha = 0 | recursive.py |
| Context gate | 0.25·tanh(W x) | layers.py |
| Memory key dim | 128 | config |
| Memory chunk (train / eval) | 128 / whole prompt | trainer CLI, backend |
| K_mem | 96 tokens + 1 null slot | trainer, backend |
| Memory temperature | 10·σ(g_tau), g_tau = −0.4 | recursive.py |
| Null bias | init 2.0, clamp [−2.5, 1.5], Stage 2 reset 0.5 | recursive.py, trainer |
| Episode length | 4–24 tokens (pinned ≤ 32) | store |
| BM25 | k1 1.5, b 0.75 | store |
| BM25 floor | 1.45·ln N (train, N ≥ 1k), 1.2·ln N (eval) | batcher, backend |
| Two-hop | 4 + 4 (train), 3 + 3 (eval) | batcher, backend |
| Store capacity | 262,144 episodes; eviction sample 64 | store |
| Memory warm-up / dropout | 0.15 / 0.5 | trainer |
| Sleep / memory copy | 0.08 / 0.14 (Stage 2) | trainer |
| InfoNCE | τ 0.1, uniformity 0.05, weight 0.1, mix 0.5/0.25/0.25 | recursive.py |
| Deep supervision | weight 0.3 at loop max(2, min(R−1, R/2)) | recursive.py |
| JEPA | weight 0.02, regs 0–1 → next 32 suffix tokens, variance 0.05 | recursive.py |
| Self-RHO | w = clip(floor + 0.5·clip(excess, 0, 2), 0.2, 2.0) | layers.py |
| Frequency floor | clip((median_p/p)^0.25, 0.25, 1.5), pinned ≥ 1 | rho_weights.py |
| NorMuon | momentum 0.95 Nesterov, NS5 (3.4445, −4.7750, 2.0315), β2 0.95, LR × 0.2·√max(m, n) | optim.py |
| AdamW | (0.9, 0.95), eps 1e-8, wd 0.1, cautious | optim.py |
| WSD | warm-up linear, cosine decay to 0.05 | optim.py |
| EMA | 0.995 from decay start | optim.py |
| Grad clip | 1.0 | trainer |
| Semantic gravity context field | anchor 8, wells 64, recent 384, block 128 (capacity 584); 128 tokens folded per compaction | context_field.py |
| M6 | 4 calls, confidence gap 2.0 nats | recursive_reader.py |
| M4 | 12 neighbors, 3 steps, restart 0.25, bridge degree 2–8, budget 96, limit 8 | association.py |
| M5 | rare endpoints (≤ 3 uses), groups ≤ 32 tokens | association.py |
| M11 | rank 16, gate bias −1, layouts in `SCN_LAYOUTS` / `SCN_SMALL_LAYOUTS` | cooperation.py |
| M12 | rank 32, state 0.5·(prev + rms_norm(mixed)) | cooperation.py |
| Continuation | 640 / 64 / 384 window, batch 8, 512 steps, LR 6e-5 (1e-3 scratch), depth U{4..8} | continuation.py |
