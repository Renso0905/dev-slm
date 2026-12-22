# Bi-Liquid BACA v7.0 · 100M architecture

**Design proposal for [#134](https://github.com/Renso0905/dev-slm/issues/134)** · [Build plan and experiments](BI_LIQUID_V7_BUILD.md) · [Research roadmap](ROADMAP.md)

**Can the same frozen model solve a new problem after its library changes?** The decisive case requires two searches. A first record identifies a part, a second record gives its operating rule, and the model must apply that rule to a new situation. Changing the part should change the search and the answer. Shuffling the records should change neither. Withhold the rule and the model should request it.

Target **99,944,896 unique inference parameters**, including 54.41M in five recurrent blocks and another 15.39M in working memory, retrieval and associated controls. A single path produces ordinary text and evidence-based answers. External records stay replaceable. Train from random initialization on one native Windows RTX 3080 with 10 GiB. Hardware fit and learned behavior remain unverified.

This proposal supersedes the proposed **6M v7 design**. The [v6.0 default](BI_LIQUID_V6_BALANCED.md), historical tiers, [locked v1.2 specification](SLM_BLUEPRINT.md) and sealed evaluations remain intact. The 100M figure describes model size. The training budget is a separate decision. Matching a 7B reference on defined tasks is a research target.

## 1. Evidence behind the design

| Finding | Design decision | Remaining risk |
|---|---|---|
| [v6.0 field guide](BI_LIQUID_V6_6M_FIELD_GUIDE.md) shows that ordinary generation bypasses the reader. Repeated passes reuse the same scalar. | Expose the same retrieval and copy path to every normal request. Recompute queries each round. | Search can disrupt easy language tasks. Measure empty and misleading reads. |
| [Unified 6M](BI_LIQUID_SCALE6.md) reached 50.22% fresh story accuracy and 0/36 conditional groups. [v6.3 3M](BI_LIQUID_V63_RESCUE.md) reached 63/72 familiar groups in a different study. | Preserve a small causal matcher alongside vector evidence. Track language and reasoning independently. | Different training histories preclude a causal comparison. |
| [v6.3 expansion](BI_LIQUID_V63_EXPANSION.md) recovered more groups at four passes than two. [v6.7 Early](BI_LIQUID_V67.md) increased native familiar reorders from 466 to 500 of 576, but reserved groups rose only from 6 to 10 of 1,800. | Train at several depths. Test early symbol remapping separately. | More computation can reinforce a shortcut. Report unfamiliar formats. |
| [v6.9F](BI_LIQUID_V69F.md) found +33.50 groups for diverse starts versus repeats and +0.54 for repeats versus one example. | Counterbalance diversity, repetition and order. | Showing every start can reveal a complete wheel. Test partial coverage on larger sets. |

### The v6.9I decision

**Include the replicated rule as a switchable read policy.** Keep learned relevance scoring as the default for arbitrary records. The [frozen plan](https://github.com/Renso0905/dev-slm/blob/ca9e2b6752ed3e62fade79ed05bff10e229ec387/docs/BI_LIQUID_V69I_PLAN.md) and [replication](https://github.com/Renso0905/dev-slm/blob/ee1b16e2fc6e02a0bb190067660d15793ff2439c/docs/BI_LIQUID_V69I.md) tested equal total weight per **starting symbol** among demonstrations already matched by a visible two-token key. All 12 fresh matchers and streams shared the 1703 reader and pooled wheel. The unit of replication is a trajectory.

| Automatic read, mean over two ages × 12 runs | Equal per example | Equal per start |
|---|---:|---:|
| Each method’s own minimum over 15 skewed layouts, groups /300 | 78.88 | 89.96 |
| Same groups solved across all 15 layouts, /300 | 57.96 | 82.46 |
| Mean on balanced layouts, /300 | 93.47 | 93.45 |

The joint criterion passed exactly at **9/12**. The separate weakest-symbol hypothesis failed. In 32/360 paired skewed comparisons the score declined. Run 698101 solved only 0–2 groups per skewed panel at its last automatic per-start check. Keep weak runs. The study establishes a limited robustness benefit after a match. It leaves autonomous relevance discovery open. The [v6.9G broader test](https://github.com/Renso0905/dev-slm/blob/fe9a5fe293514b9d3cd3727962f782f3031324eb/docs/BI_LIQUID_V69G.md) also failed its joint threshold.

For a visible key, let `J` contain only already observed matching writes, `s(j)` be the symbol immediately before the matched key, `n_s` its count within `J` and `K` the number of distinct starts. Use `w_j = 1 / (K × n_s(j))`. In a 4/1/1 mix, each of the four repeated moves gets 1/12 and each singleton gets 1/3. Preserve the original length scale and tanh for the wheel replay. Fall back to learned matching when no match exists. Never inspect future counts.

**Translation to books is a new experiment.** For duplicate assertions from a shared origin, try grouping by visible provenance and normalized assertion within a valid edition. Remove retired records first. For fixed relevance logits `a_j` try `softmax(a_j − log n_group(j))` over records, then distribute each record’s mass over its valid tokens. This equals uniform group weighting only for equal logits. If provenance is unknown, leave records ungrouped. Keep independent observations, legitimate frequency evidence, conflicting versions and distinct outcomes separate. No answer labels, hidden world identifiers or solver-assigned roles may define a group.

## 2. One path from prompt to answer

```mermaid
flowchart TD
    P["Visible prompt · tied embedding · Prelude"] --> H["Token states and 16 temporary slots"]
    H --> C["Five different causal blocks, shared across rounds"]
    C --> Q["New query from current state"]
    Q --> S["Scoped lexical and dense search"]
    L[("Local books and event journal")] --> S
    S --> R["Rerank and pack evidence or return empty"]
    R --> W["Read evidence and update slots"]
    C --> W
    W --> F["Feed slots back into token states"]
    F -->|"Rounds remain"| C
    F -->|"Final round"| O["Coda · generate or copy a token"]
    O --> A["Answer, clarification or abstention"]
```

**Example inference contract.** `predict(visible_ids, boundary, scope, index_version, rounds, read_policy)` returns next-token probabilities, a temporary decode cache and a trace of calls, eligible record IDs, selected IDs, editions, scores and emitted copy origins. Keep traces local. `commit(observation, scope, event_time)` is a separate authorized operation. The caller supplies scope and budgets. It never chooses a second answering model or supplies support locations outside diagnostics.

The index provides candidates. The network learns to score them and predict the next token. A deterministic schedule bounds search cost during the first experiment. Report this as **scheduled search**. Learned choice of when to search would require its own comparison.

### Shape contract

| Quantity | Initial value |
|---|---|
| Tokenizer | Existing onset-aware 8,192-ID BPE with byte fallback. Pin its digest. One tied full-width table. |
| Live sequence | `[B,T,1024]`, `T ≤ 1,024` including boundary tokens. Start with 256. |
| Transformer | Pre-RMSNorm, RoPE on local attention, QK-RMSNorm, GQA with 16 query and 4 KV heads of width 64, SwiGLU width 2,688. Bias-free projections. |
| Token path | 1 Prelude block, 5 distinct recurrent blocks, 1 Coda block. Reuse the same five at every round. |
| Rounds | Train on 2, 4 and 6. Evaluate at 4 first. Report 2 and 6 separately. Defer 8 until measured. |
| Temporary state | 16 learned initial slot vectors × 1,024 channels per request. One shared slot block, FF width 1,728. |
| Memory | Up to 4 candidate fetches per request, 32 candidates per fetch, at most 8 packed records and 256 evidence IDs total at any round. |
| Persistent state | Versioned external records, plus a scoped 64-channel event state. Reset temporary state between independent examples. |

**Why scale this way?** Keep the existing 8K token IDs and spend 8.39M entries on a single tied table and final norm. A separate full output matrix would cost another 8,388,608. Use the larger budget to carry several pieces of evidence across rounds. Preserve v6’s successful matching operation as one channel. The wider stack replaces the v6 scalar-only update and its separate reader network. The old reader’s frozen lexical reference tables are excluded because a request must be able to use a replacement book.

A four-round forward pass executes **22 token-block applications** (1 + 5×4 + 1) plus four slot updates, cross-attention and record encoding. Six rounds execute 32 token blocks. Weight sharing saves parameters. Compute and activation traffic grow with depth.

### Causal execution

Choose a boundary `b` at the last visible prompt token before the response. For plain text, sample a cut independently of future values. Inference uses the actual prompt boundary. The first search reads prompt information only from positions `≤ b`. An episode has one immutable scope and one boundary. Keep separate documents in separate sequences or strictly isolated segments.

1. Embed the visible IDs. Apply the Prelude once. Initialize slots from their learned vectors. Add the projected prior event state to the first slot only when the corresponding scope has a committed history.
2. Run the five Core blocks with causal masks. Preserve the v6-style matcher as a small residual. For each position `i` in one-based indexing, match a normalized 64-D projection against earlier shifted keys `j−1` with visible writes `2 ≤ j ≤ i`. Use the same projection for queries and keys. Aggregate a learned scalar per write, scale by `sqrt(i)` and apply tanh, then gate its elementwise modulation of the token state. Compute afresh each round. Empty matches give zero.
3. Form a search vector from the normalized sum of the boundary state and mean slots. On rounds 1 through `min(R,4)` fetch candidates using the current query. Later rounds reuse the candidate pool and can rescore it. Search once per round per request, never once per generated token.
4. Let the slots cross-attend to the visible prompt states through `b` and packed evidence. Add record relevance as an attention bias. Include a zero-valued null option. Apply the shared bidirectional slot block only to these prefix-derived slots. Mix old and proposed slot values with a sigmoid retention gate computed by `1024 → 192 → 1024` on their difference.
5. Let token positions `i ≥ b` attend back to slots via a second cross-attention layer. Gate the resulting residual. Earlier positions must see **no** boundary-derived state. Keep the causal token residual and carry revised slots to the next round. Working slots are a workspace for bindings, exceptions and intermediate results. No slot is given the correct relation.
6. After the last round apply the Coda and final norm. Mix tied vocabulary probabilities and a token-copy pointer over active evidence. Sum pointer mass for repeated token IDs. When empty, force the vocabulary route. Clarification and abstention are generated text. A low retrieval score alone cannot certify that an answer is supported.

The boundary state can predict the first response token. The suffix never affects the boundary, slots, candidates or event clock. Cache the frozen retrieval trace and per-round slot states for decoding the rest of that response. A new turn starts a new search budget. Require cached and recomputed greedy outputs to agree. Use a fresh state for every counterfactual.

### Worked two-search case

A maintenance request names press 17. Its latest inspection identifies cartridge **K**. The current manual directs K to the blue control. A retired manual says red. The live prompt contains neither K nor blue.

| Intervention | Required observation |
|---|---|
| Intact | First fetch finds the inspection. The next query uses K to find the current manual. Answer blue. |
| Replace K with L, whose rule says green | The second query and answer follow L. No update to weights. |
| Repeat the retired red rule six times and reorder the book | The scope filter excludes it. The answer stays blue. |
| Remove the only current rule | Request the missing rule or abstain. Do not recover red from the retired edition. |

In the diagnostic version partition the library so the second fact is accessible only through an observed bridge term. Score an unrestricted library separately. A run that retrieves both records on the first call does not demonstrate adaptive search.

## 3. Exact inference ledger

All counts describe a new model initialized from scratch. The v6 implementations supply ideas and tests. No v6 checkpoint, private answer table or external encoder enters the bundle. Fixed codebook values and RoPE frequencies are computed constants. Count any future persistent lookup tables shipped with the model against the cap. Report external index, journal and runtime state separately.

For width `D = 1024`, query projections and output projections are each `D²`. Each KV projection is `D²/4`. Two shared-across-head QK norm vectors cost 128. A block with FF width `F` costs `2.5D² + 3DF + 2D + 128`. Each cross-attention has one query-side pre-norm, QK norms and pre-normalized sources using parameter-free RMS scaling. Cross-attention uses no positional rotation between unrelated records.

| Component | Count rule | Entries |
|---|---|---:|
| Tied token input/output and final RMSNorm | 8,192D + D | 8,389,632 |
| Prelude and Coda | 2 blocks at 2,688 | 21,762,304 |
| Reasoning Core | 5 blocks at 2,688, counted once | 54,405,760 |
| Slot block and initial state | 1 block at 1,728 + 16D | 7,948,416 |
| Slots read sources, tokens read slots | 2 × (2.5D² + D + 128) | 5,245,184 |
| Dense search, reranking, copy pointer | 3 independent query/key pairs, 6 × D × 256 | 1,572,864 |
| Slot retention | 2 × D × 192 | 393,216 |
| BACA event cell | 2D×64 + 128 + 2×128×64 + 2×64² + 64 + 32×64 | 157,888 |
| Causal matcher | D×64 + D×1 | 66,560 |
| Scalar residual, slot feedback, copy gates | 3 × D | 3,072 |
| **Total** | **55,104 below cap** | **99,944,896** |

The Core alone accounts for 54.44%. The Core plus slots, evidence layers, event cell and controls account for 69.83%. These are architectural allocations. Learned facts can still enter any trainable weight. Test dependence on the books by changing or removing them.

Run this arithmetic check with Python 3.11+. The first implementation must also count actual tensors by identity after export and reload.

```python
d, c = 1024, 64
attn = 2*d*d + 2*d*(4*64) + 2*64
def block(ff):
    return attn + 2*d + 3*d*ff
event = 2*d*c + 2*c + 2*(2*c)*c + 2*c*c + c + 32*c
language = 8192*d + d + 2*block(2688)
core = 5*block(2688)
slots = block(1728) + 16*d + 2*(attn+d) + 2*d*192
routing = 6*d*256 + event + d*65 + 3*d
n = language + core + slots + routing
assert (language, core, slots + routing) == (30_151_936, 54_405_760, 15_387_200)
assert n == 99_944_896 and n <= 100_000_000
print(n, 100_000_000 - n)
```

## 4. External memory contract

Use the existing [library](../dev_slm/memory/library.py) scope model. Semantic references, episodic observations and procedural manuals remain separate collections. Relations are observed edges with source references. Derived closure, benchmark answers and solver-generated records are excluded.

| Stage | Concrete contract |
|---|---|
| Admission | Store immutable record ID, canonical token IDs, content digest, source, origin, collection, world, session, permissions, effective time, edition and supersession link. Validate offline before indexing. |
| Eligibility | Enforce split, grants, session, world, effective time, edition and revocation **before** scoring. Partition index statistics and caches by authorized scope. A forbidden record must have no effect on ranking or timing-dependent tie breaks. |
| Candidates | Take up to 16 scoped BM25 and 16 dense candidates using an index built from the same model’s Prelude and 256-D key projection. Query terms come only from the prompt and already read evidence. Deduplicate by active record ID. Use stable ID tie breaks. |
| Search refinement | Score visible terms using the live dense query against their projected states. Add up to four high-scoring previously observed terms to the next lexical query. Recompute the dense query each round. Retain prior packed candidates for cross-round reranking within the evidence cap. |
| Rerank | Independently encode each candidate with the tied embedding and shared Prelude. Mean pool valid tokens for record keys. Use the sum of live dense and rerank cosine scores scaled by 8 as a starting logit. Apply any grouping correction only after eligibility. |
| Pack | Admit at most eight intact passages totaling 256 IDs, by descending rank. Pre-segment long records with parent provenance. Log excluded supports, origin, rank and reason. Cache token states for the copy pointer. |
| Use | Add live scores to cross-attention logits, subtract log valid record length to avoid a token-count prior and expose the null route. Copy scores use the third query/key pair. Return record IDs from the read trace separately from any generated attribution. |
| Revision | Commit only complete authorized observations. Replace an explicit correction atomically. Mark unresolved conflicts as such. A search, a predicted answer or a reasoning pass can never write durable facts. Invalidate caches on any scope or edition change. |

**Event dynamics.** Port the [BACA cell](../dev_slm_liquid/liquid.py) into the isolated v7 implementation. The existing constructor rejects this shape. Use a detached 1,024-D mean of each completed observation, 64-D state, two 128→64 product projections, a 64→64 candidate, a 64→64 rate with bias, and 32→64 modulation. Derive the 32-D code from the first 32 detached projected features. Preserve nonnegative event intervals, bounded rates and the exact identity at zero elapsed time. Train through sequences of committed observations with the next-token objective. Keep the scoped journal authoritative. Rebuild or clear event state after supersession and when the model version changes.

**Gradient boundary.** Index selection, discrete terms and top-k membership are detached. At training time recompute live scores for admitted records so next-token loss can train both query/key pairs through attention and the pointer through its token probability. Verify gradients on real positive and negative candidates. A missed record contributes no gradient through hard selection. Begin with lexical candidates and a small exhaustive scoped development index. Compare stale and refreshed dense keys, then freeze an index refresh interval and checkpoint digest. Recomputing a checkpointed forward must reuse the same candidate IDs and cannot trigger writes or a second search.

**Storage example.** At one million passages, 256 FP16 coordinates per passage cost about 488 MiB on the host before postings, token IDs, metadata and index overhead. Keep the full catalog off the GPU. Start with a small exact CPU search for correctness. Measure recall, latency and memory before introducing any approximate index or dependency.

## 5. Deliberate limits

- A learned score over scheduled candidates is narrower than autonomous search. Test when to request another read only after the fixed schedule works.
- Working memory has no hard-coded solver. The model must acquire reversal, composition and exception handling from observations. Require held-out relational tests.
- First release uses token copying. Span selection, learned halting, online weight changes and answer verification heads each need a separate ledger and experiment.
- The [build plan](BI_LIQUID_V7_BUILD.md) separates feasibility, learning, retrieval, evidence use and transfer. No promotion follows from a count check or an assisted score.
