# Bi-Liquid BACA v6.0 — 6M (Balanced)
*An engineering field guide to the trained model* · [Bi-Liquid BACA model index](BI_LIQUID_BACA.md)

Which weights saw the question? Which state could influence the answer? What breaks when a component is removed?

This guide follows the three trained `*.6M.mixed.pt` bundles from [PR #96](https://github.com/Renso0905/dev-slm/pull/96), code revision [89e9341](https://github.com/Renso0905/dev-slm/tree/89e934178605b3f9c383890049608a86494d24f8), [issue #60](https://github.com/Renso0905/dev-slm/issues/60). The numerical walkthroughs use seed 1703. The measurements cover all three seeds unless a section says otherwise. The [original scorecard](../reports/bi_liquid_v6_balanced.json) and the new experiments in section 11 answer different questions.

> **The most important implementation detail**
> Calling `system.generate` runs a causal language model with 4,877,089 neural parameters. It never queries a liquid bank, traverses a record graph or calls the copy pointer. The 6M bundle also carries a protected reader with its own recurrent Transformer. The two paths reuse 1,339,137 frozen parameters. A caller chooses the path. There is no learned switch or automatic exchange of answers.

### Three findings to investigate first

1. **Language prediction depends heavily on the new output scores.** Disabling the extra vocabulary term on output took next-token accuracy from 45.27% to 17.74%. Omitting its input contribution alone left 45.24%.
2. **The conditional task depends on learned matching.** Uniform context weights cost just eight net story hits across 49,152 decisions. All 14 previously solved conditional groups disappeared.
3. **The output block creates a measurable tradeoff.** Bypassing it raised the reasoning total from 14 to 18 out of 36 while story accuracy fell to 37.06%. These are interventions on already trained models. [Section 11](#cuts) explains why a retrained model could behave differently.

### Reading map

| If you want to… | Go to |
|---|---|
| See what fires on each request | [1. Dispatch and lifetime](#dispatch) |
| Audit every counted entry | [2. Accounting](#counts) and [Appendix C](#inventory) |
| Reconstruct text inference, including the equations | [3. Vocabulary and blocks](#blocks), [4. Recurrent Core](#core) |
| Follow real values through one prediction | [5. Token trace](#trace) |
| Understand observation, forgetting and correction | [6. Event memory](#bank) |
| Trace the other recurrent network | [7. Reader](#reader) |
| Inspect evidence routing, traversal and copying | [8. Supplied records](#evidence) |
| Rebuild training and load a bundle | [9. Training and persistence](#training) |
| Interpret what the scores establish | [10. Evaluation](#scores), [11. Component removal](#cuts) |
| Design the next experiment or debug a failure | [12. Intervention guide](#debug) |
| Run the probes or find the implementing source | [Appendix A](#lab), [Appendix B](#source) |

**How to read the evidence.** The implementation sections describe the pinned source. The measured traces come from the local bundles. Proposed explanations and follow-up experiments remain hypotheses. A feature can be present in the checkpoint and unreachable from a particular call.

<a id="dispatch"></a>
## 1. Dispatch and lifetime

`Balanced6` inherits the `BACA6` wrapper. Its two model objects are `system.neural`, a `BalancedPath`, and `system.memory`, a `Unified` instance restored from the embedded v4.9 export. The second name can mislead. It denotes an entire predictor with its own decoder. A caller manages the user's records separately.

```mermaid
flowchart TD
    Q[Caller] -->|ordinary continuation| N[BalancedPath]
    Q -->|structured events or supplied records| R[Unified reader]
    W[Shared frozen vocabulary, Prelude, Coda and final norm] -.-> N
    W -.-> R
    N --> A[Additional tied input and causal input block]
    A --> B[Local features and learned causal matching]
    B --> C[Four shared recurrent updates]
    C --> D[Shared Coda then additional output block]
    D --> E[Sum two vocabulary logits and choose a token]
    O[Completed observations] --> S[Scoped liquid bank]
    S -->|selected matrix| R
    P[Supplied pages with origins] --> F[Working memory and evidence binding]
    F --> R
    R --> G[Four reader Transformer passes]
    G --> H[Shared Coda and final norm]
    H --> I[Original vocabulary]
    H -->|when sources and pointer features supplied| J[Generate, copy token or copy span]
```

The dashed arrows denote weight sharing. The exact operator order in the neural branch appears in section 3. The reader can use both a selected liquid state and supplied evidence in the same pass. Neither automatically supplies context to the neural branch.

| Request | Entry point | What the caller supplies | What can change the prediction |
|---|---|---|---|
| Ordinary continuation | `system.generate(ids, steps)` | Unpadded token IDs | Visible prefix, shared frozen layers, four adapted stages |
| Neural diagnostic | `system.neural.forward_hidden` then `embedder.project_logits` | IDs, explicit depth, optional `disable` | Same weights, with the selected depth or pooling control |
| Stable or revised subject | `Sessions.measure → free → greedy` | Prompt, registers and a selected 32 × 16 matrix on a reader view | Reader's local computation and liquid role bias, original vocabulary |
| Supplied evidence | `prepare → forward_hidden(..., pointer_features=True) → choose` | Prompt, registers, mask, rows, encoded records with provenance | Reader, prompt events, episodic K/V, binding, traversal, selection and copy actions |
| Library retrieval | A separate caller can use `retrieval_queries` | Authorized candidates and scope must come from outside the bundle | Dense query with optional state adjustment. The matched v6 text tests never invoke a search service |

### Four meanings of state

| State | Lifetime | What resets it |
|---|---|---|
| Neural weights and lexical tables | Saved in the bundle | Loading another bundle or explicitly modifying weights |
| Text features, scalar context, recurrent hidden vector | One forward pass | Each new forward recomputes them from the visible prefix |
| Bank slots, private matrices, pending revisions, counts | A caller-managed session and scope | New bank, eviction, reset or discarded speculative branch |
| Encoded pages, walk probabilities, reader cache | A supplied request or explicitly continued decode | New evidence pool or cache. Binding candidates pass between depths within one forward |

**Three different clocks.** A token position advances as text is decoded. A recurrent pass refines the same positions without consuming a token. A liquid clock advances on an observation with a time interval. Four Core passes do not constitute four new observations. The working-memory refiner has its own three internal rounds over retrieved tokens.

**Name collisions worth remembering.** `neural.core` is an attentive recurrent MLP. `memory.core` is a Transformer. `memory.cell` implements event dynamics and owns evidence-binding modules. `Bank` owns mutable session state outside both networks. The graph cursor, the event scan cursor and the bank's integer event counter solve separate problems.

<a id="counts"></a>
## 2. Accounting for 5,994,235 entries

### 2.1 Count objects once

Measured by parameter identity after loading. Counts below are scalar entries, including trainable biases and norms.

| Ownership | Components | Entries |
|---|---|---:|
| Shared, frozen | Base vocabulary 540,929 + Prelude 401,024 + Coda 396,928 + final RMSNorm 256 | 1,339,137 |
| Reader only, frozen | GuardedCore, event cell, pointer, working memory, retrieval and depth controls | 670,528 |
| Neural only, optimized | Rank-96 vocabulary, two added blocks and complete independent Core | 3,537,952 |
| **Unique neural parameters** | 185 parameter tensors | **5,547,617** |
| Reader tables | Story keys/vectors and predicate data | 446,618 |
| **Reported inference budget** | Unique neural parameters + table entries | **5,994,235** |

The neural path has 4,877,089 parameters. The reader has 2,009,665 neural parameters. Adding these counts directly would double-count the shared 1,339,137. The reader reaches 2,456,283 entries when the tables are included. “6M” is a rounded budget for the complete artifact. A table index, a Boolean and an FP32 number each count as one entry despite different byte costs. Session contents, rotary caches, temporary activations and optimizer state are outside this convention.

### 2.2 How the 3M starting point grew

| Component | v6.0 — 3M (Continued) | v6.0 — 5M (Core Only) | v6.0 — 6M (Balanced) | 6M increase over 3M |
|---|---:|---:|---:|---:|
| Preserved v4.9 parent including tables | 2,456,283 | 2,456,283 | 2,456,283 | 0 |
| Additional tied vocabulary | 0 | 0 | 811,008 | 26.07% |
| Additional input block | 0 | 0 | 756,352 | 24.31% |
| Independent Core | 426,784 | 2,543,072 | 1,214,240 | 25.31% |
| Additional output block | 0 | 0 | 756,352 | 24.31% |
| **Total** | **2,883,067** | **4,999,355** | **5,994,235** | **3,111,168 added** |

For the original 5M, inspecting the actual 3M/5M pairs across seeds found only three shape changes. The update's first weight grew by 1,585,152 entries, its bias by 2,752 and the last weight by 528,384. That accounts for every one of the 2,116,288 extra entries. A new hidden unit costs 576 incoming weights, a bias and 192 outgoing weights, or 769 entries. The balanced update adds 1,024 units for 787,456 entries. It is **narrower than the 5M update** even though the full bundle is larger.

This design increases vocabulary capacity and adds two layers of computation while retaining the existing 256-channel interface, 192-channel recurrent state, scalar context, 32-dimensional matching space and four passes. The memory bank, event channels and reader have exactly the earlier capacity. An even split is a design choice and its optimality remains untested.

<a id="blocks"></a>
## 3. Ordinary text, from bytes to logits

Let `B` be batch size, `T` visible tokens, `V = 8192` and `D = 256`. Equations use column vectors unless explicitly described as tensor shapes. PyTorch linear weights are stored as [output, input].

### 3.1 Tokenizer and sequence contract

`supplied.load` checks the tokenizer file's SHA-256 against the pinned identity. `DevelopmentalTokenizer` pretokenizes into pieces, uses the configured capitalization shift, byte fallback and an onset marker `▁` for word starts. The exact token sequence matters to the four-position local features, lexical tables and pointer. Replacing this tokenizer with another 8K vocabulary breaks those correspondences.

| IDs | Role |
|---|---|
| 0, 1, 2 | BOS, EOS, padding |
| 3–6 | Four register tokens, in order |
| 7, 8, 9 | Memory start, memory end, prefix end |
| 10–15 | Other reserved slots, including capitalization shift at 11 |
| 272 | Newline in this tokenizer, used as a stop in the reader probes |

`tok.encode` defaults to neither BOS nor EOS. Ordinary generation appends no registers, role headers or answer marker. The protected probes deliberately insert registers. A user-supplied padded batch in `generate` has no padding mask and the decoder takes the last column. Group prompts by visible length. The v6 text evaluator does this for variable-length diagnostics.

### 3.2 Two tied vocabulary paths

| Symbol | Shape | Role |
|---|---|---|
| E₀, P₀ | [8192,64], [256,64] | Frozen token rows and projection |
| E₁, P₁ | [8192,96], [256,96] | Trainable extra rows and projection |
| g₀ | scalar | Frozen base logit gain, about 0.2305 for seed 1703 |

```text
input(i) = RMSNorm_emb(P₀ E₀[i]) + P₁ E₁[i]
logits(h) = g₀ E₀ P₀ᵀ h + E₁ P₁ᵀ h
```

A row in either table is used to read a token and to score that token on output. The base input is normalized before addition. Only the base output receives the learned gain. The two scores add before softmax. Treating the input as one normalized rank-160 embedding would change the computation. A frequent source of confusion is to multiply the extra logits by the base gain or normalize the sum.

The extra projection starts at zero with random nonzero rows in E₁. Initially both extra terms vanish. P₁ can immediately receive gradients from both directions. Gradients reaching E₁ through those products require a nonzero projection. Weight decay can change parameters independently of the data gradient.

### 3.3 Execution order

```text
IDs [B,T]
 → base plus additional embedding [B,T,256]
 → frozen Prelude
 → trainable input_block
 → trainable Attentive(PooledCore), four shared updates
 → frozen Coda
 → trainable output_block
 → frozen final RMSNorm [B,T,256]
 → both tied projections [B,T,8192] during training
                        [B,8192] at the last position during generation
```

The frozen stages still transmit gradients into earlier trainable stages. For example, the extra embedding receives input-side gradients through the frozen Prelude. The shared Coda sits **between** the trained Core and the new output block. The latter can reshape what the Coda sends to the final norm.

### 3.4 What each Transformer block does

All four text blocks use pre-normalization, four query heads, two key/value heads and head width 64. They normalize Q and K separately, apply partial rotary position encoding to 48 of 64 head coordinates and expand each K/V head to two query heads. At each position the visible keys end at the current position. The two new blocks have neither extra convolutional branches nor learned attention head gates.

| Text block | FF width | Causal depthwise convolutions, kernel 4 | Learned head gate | Parameters |
|---|---:|---|---|---:|
| Shared Prelude | 256 | A, B, C, D | yes | 401,024 |
| Additional input | 728 | none | no | 756,352 |
| Shared Coda | 256 | A, C | yes | 396,928 |
| Additional output | 728 | none | no | 756,352 |

A and C add an independent causal convolution per channel to normalized attention and feed-forward inputs. B acts on concatenated Q/K/V projections, D on concatenated gate/up projections. A residual convolution returns `x + conv(x)`. The optional head gate multiplies each attention head by a token-dependent sigmoid before concatenation and output projection.

For each new block, an equivalent outline is

```text
u = RMSNorm(x)
Q, K = partial_RoPE(head_RMSNorm(Wq u), head_RMSNorm(Wk u))
V = Wv u
A = causal_softmax(Q Kᵀ / sqrt(64)) V       # after K/V expansion
y = x + Wo concat(A)
z = RMSNorm(y)
out = y + Wdown [SiLU(Wgate z) ⊙ Wup z]
```

Per added block, attention projections cost 196,608 weights, the three feed-forward matrices cost 559,104 and the norm scales cost 640. Projection matrices have no biases. The 256-channel residual survives each sublayer. Setting `wo` and `w_down` to zero makes the new block an identity. This is both the initial condition and the intervention used in section 11.

The configured length is 1,024 and the rotary cache can grow. The text generator recomputes its whole prefix. Cache growth does not establish long-context competence. These continuations trained on just 59 input positions per window.

<a id="core"></a>
## 4. The independent recurrent Core

The Core has two ways to see earlier tokens. The incoming states already contain the outputs of two causal Transformer blocks. Inside the Core a second mechanism retrieves one scalar per position from prior context. The four updates operate on the current position after that retrieval.

### 4.1 Every trainable piece

| Python path below `neural.core` | Operation | Entries |
|---|---|---:|
| `base.input` | LayerNorm(256), affine 256→96, LayerNorm(96) | 25,376 |
| `base.local` | Affine 384→384, split into two 192-vectors | 147,840 |
| `base.norm` | LayerNorm(192) | 384 |
| `base.write` | Bias-free 192→1 | 192 |
| `match` | Bias-free 192→32 | 6,144 |
| `base.step` | Affine 576→1,280, SiLU, affine 1,280→192 | 984,512 |
| `base.update` | LayerNorm(192) after residual addition | 384 |
| `base.output` | Affine 192→256 | 49,408 |
| **Total** | Shared across positions and passes | **1,214,240** |

LayerNorm centers each position and learns a scale and bias. The outer blocks use RMSNorm, which rescales by root mean square without subtracting the mean. Replacing either with the other changes the model.

### 4.2 Local multiplicative features

1. Project the 256-channel state to 96 channels with the two norms shown above.
2. Pad three positions on the left with zeros. Take overlapping windows of four positions.
3. PyTorch `unfold(1,4,1)` produces [B,T,96,4]. Flatten the last two dimensions **channel first, time inside each channel**. Concatenating four full token vectors in time-major order would permute the weights.
4. Apply the learned local affine map, split its output into `a` and `b`, and form `f = LayerNorm(SiLU(a) ⊙ b)` of width 192.

Multiplication lets one local signal control another. These are already contextual token representations, so a four-position window does not limit the complete model to four input tokens.

### 4.3 A learned address with a scalar payload

Using one-based positions and L2 normalization for `normalize`, the exact operations in `context_attention.summarize` are

```text
wⱼ = Wwrite fⱼ                                  one signed scalar
qᵢ = normalize(Wmatch fᵢ)                       32 coordinates
k₁ = 0,  kⱼ = qⱼ₋₁ for j > 1
pᵢⱼ = softmax over j ≤ i of 6 (qᵢ · kⱼ)
cᵢ = tanh(√i × Σⱼ≤ᵢ pᵢⱼ wⱼ)
```

The key at position j describes the state **just before** the scalar written at j. A recurring prefix can therefore retrieve the scalar associated with what followed an earlier similar prefix. The current position is legal because both its write and its shifted key come from visible inputs. Future scores are masked to negative infinity. The weighting calculation explicitly runs in FP32 outside autocast.

Three details matter when interpreting a plot of these weights.

- The first key is zero. Its score is zero and its write can contribute.
- A large weight on position j does not mean the model copied token j. Its payload is one learned scalar, and that scalar can have either sign.
- The context broadcasts across 192 channels by multiplying the feature vector. It has no vocabulary distribution and no connection to `Bank`.

If all match vectors are zero, attention is uniform. The formula reduces to `tanh(sum(w₁…wᵢ) / √i)`. The `disable=True` control computes that expression via cumulative sums. **Uniform pooling keeps the scalar writes.** Zeroing `base.write.weight` instead forces the context to zero. The difference is measurable in section 11.

### 4.4 Four passes over the same evidence

```text
h⁰ᵢ = fᵢ
for r in 1…4:
    uᵢ = concat(hʳ⁻¹ᵢ, fᵢ, fᵢ × cᵢ)             576 channels
    Δᵢ = W₂ SiLU(W₁ uᵢ + b₁) + b₂
    hʳᵢ = LayerNorm(hʳ⁻¹ᵢ + Δᵢ)                  192 channels
outᵢ = Wout h⁴ᵢ + bout                           256 channels
```

Only h changes with depth. The local features, writes, matching weights and scalar context are computed once. Every pass uses the same matrices and update norm. There is no new attention lookup between passes, no pass-specific embedding here, no automatic stopping, and no direct residual around the entire independent Core. The Coda can mix positions again after the last update.

**Architectural implication.** Extra passes buy more nonlinear refinement of a fixed summary. They cannot ask the matcher a new question based on the newly computed h. The protected reader in section 7 has a different mechanism that can alter a subsequent memory query.

### 4.5 Generation and computational cost

`BACA6.generate` requires evaluation mode, a rank-two input with positive sequence length and a positive step count. For each step it calls `forward_hidden` on all current IDs, takes the final hidden vector, projects both vocabulary terms, selects the global argmax and appends it. It returns only the new IDs. There is no built-in EOS break, sampling, beam search, memory write, retrieval, tool call or KV reuse.

The text stack has four causal Transformer attention operations and one explicit [B,T,T] scalar matching matrix. The recurrent update has linear cost in T at fixed width and pass count. The matching matrix alone has B × T² scores. At T = 1,024 and B = 1 a single FP32 matrix is 4 MiB before other tensors. Prefix recomputation repeats that work for every generated token. A streaming implementation would need Transformer caches, the previous three projected local inputs, the shifted matching history and writes, plus a test of full versus incremental logits.

<a id="trace"></a>
## 5. A measured token trace

**Seed 1703, CPU, FP32, evaluation mode.** The prompt `The little boy` encodes to [4166, 4974, 5063]. The output IDs [5057, 4112, 4175, 5142] correspond to `▁named`, `▁t`, `im`, `my`. Together the seven IDs decode to `The little boy named timmy`. Capitalization is reproduced as generated.

### 5.1 First prediction inside the Core

At the last input position, the writes for the three visible tokens were [0.54405, 0.32435, 0.02109]. The corresponding match weights were [0.00327, 0.59993, 0.39680]. Multiplying, summing, scaling by √3 and applying tanh yields **0.34046**. The largest weight is on the second write, whose key came from the first position.

| Recurrent pass | L2 change from previous state | Cosine to previous state |
|---:|---:|---:|
| 1 | 12.492 | 0.6010 |
| 2 | 6.723 | 0.8904 |
| 3 | 3.644 | 0.9680 |
| 4 | 2.450 | 0.9856 |

The manually reconstructed final Core output matched the module output with `torch.testing.assert_close`. The smaller changes on this example give no general convergence guarantee. A nearly aligned state can still change a close token decision.

| Last-position activation | RMS |
|---|---:|
| Combined embedding | 1.0068 |
| Shared Prelude | 1.6309 |
| New input block | 1.7695 |
| Independent Core output | 2.3651 |
| Shared Coda | 2.3992 |
| New output block | 3.7997 |
| Final norm | 1.0824 |

### 5.2 Where the winning scores came from

Each pair of logits is evaluated on the same final hidden vector. The base-only winner uses that vector too. It isolates readout on this particular hidden vector.

| Step | Chosen piece | Base contribution | Extra contribution | Combined softmax probability | Base-only winner |
|---:|---|---:|---:|---:|---|
| 1 | ▁named | 2.916 | 5.892 | 38.82% | newline |
| 2 | ▁t | 1.794 | 7.198 | 58.61% | newline |
| 3 | im | 4.748 | 8.228 | 96.05% | im |
| 4 | my | 3.850 | 7.917 | 88.91% | newline |

This example shows why removing the extra readout can change a prediction even when the base vocabulary remains intact. The aggregate experiment in section 11 tests the same question on held-out windows.

<a id="bank"></a>
## 6. Event memory, from a visible observation to a revised belief

The event path belongs to `system.memory`. It uses the v4.9 export's `V418` design, relational variant D, combined subject/action addressing, controlled drive, soft reads and adaptive revision. The v4.9 loader also attaches the ordered cursor and lexical tables. Those historical names identify layers of implementation within one reader.

### 6.1 What must be supplied

An `Event` identifies a visible span, an optional cue boundary, a unique event ID, a source and revision, and elapsed time. Structured observations may also have object, action, outcome type, outcome, subject/action spans, categorical choices and correction or instruction flags. The caller or experiment creates that structure. Plain text passed to `generate` does not become an event automatically.

A `Row` specifies a scope, event plan and prefix boundary. The scan path forks the bank before processing a row, retains partial observations across chunks and exposes a write only when the event closes. A completed cue may provide a preview read before the consequence arrives without advancing the event clock. Visible content IDs below 16 are excluded from event pooling. At a bidirectional prefix boundary, only completed observations are pooled. Event and routing caches preserve the information needed by subsequent reader calls.

The matched memory check uses a second entry point. `Sessions` explicitly constructs banks and calls `observe` on precomputed evidence. It does not ask the story model to infer event boundaries, subject labels or corrections.

### 6.2 From span to key, content and address

| Signal | Construction | Purpose |
|---|---|---|
| Cue key, 32 | Run the visible cue alone through the reader Prelude, average, project by P and normalize. Empty or negligible keys can be absent. | Select a context without using its later outcome |
| Content x, 256 | Score visible event features with a linear recency bias from −2 to 0 plus cosine similarity of projected features to the cue when available. Softmax-pool the original states. | Drive the liquid update |
| Address k, 16 | Average subject and action spans separately, RMS-normalize as u and v, form u + v + u ⊙ v, project by Wₖ and L2-normalize. | Locate the association within a matrix |

With only a subject span the address uses that subject mean. Without a usable span it can use the observation mean. A read query instead normalizes `query_adapter(Wₖ x)` for the current token and pass. A stored address and a read query come from different inputs even though they share Wₖ.

### 6.3 The continuous-time update

A slot's shared state M has shape [32,16]. For unit key k, the old 32-vector is `h = M k`. The cell operates in FP32. The following equations describe the configured BACA branch.

```text
u = P x
z = RMSNorm(concat(u, h))                            64 channels
raw = (A z) ⊙ (B z)
gate = 2 sigmoid(G code)                       32-channel context modulation
v = gate ⊙ raw
v = v / sqrt(1 + mean(v²))                    smooth drive bound
candidate = tanh(H v)
λ₀ = ln(2) / nominal_half_life
λ = clamp(softplus(L v + bias), λ₀/2, 2λ₀)
α = 1 − exp(−λ Δt)                            before optional attenuation
h′ = h + α ⊙ (candidate − h)
M′ = M + (h′ − h) kᵀ
```

The nominal half-lives are 1, 4, 16 and 64 event-time units, eight channels each. The rate clamp permits a factor of two either way. At zero elapsed time the matrix stays fixed, though observation bookkeeping can still advance. This is an event-driven relaxation toward a candidate. A wall-clock pause by itself executes no decay.

**Why two addresses can interfere.** For normalized k the update gives `M′k = h′`. For another query q, `M′q − Mq = (h′ − h)(k·q)`. Orthogonal directions are unaffected, aligned ones share the full change. Private subject matrices provide an additional separation mechanism. A 16-dimensional address is unrelated to the separate policy limit of 16 private subjects.

### 6.4 Slot selection and surprise

A `Bank` belongs to one scope. Eight orthogonal 32-dimensional Walsh codes are assigned in a deterministic shuffled order. Each slot can carry a shared matrix, a prototype cue, two regulation traces, a signature, counts, recent sources, private subject matrices and revision records.

| Decision | Implemented rule |
|---|---|
| Open | Allocate the first free slot in the seeded order. At capacity evict the least recently written non-active slot. The current split carry is zero. |
| Match or restore | Rank prototype cosine with a +0.10 active-slot bonus. Require raw similarity ≥0.80 and a lead ≥0.15 if there is a competitor. Ambiguous cases fall back to the active slot. |
| Learn prototype | A non-ambiguous observation initializes the prototype or normalizes 0.9 old + 0.1 new. |
| Soft read | With at least two eligible slots, an unambiguous key and no pending probe, mix slot states by softmax of the adjusted scores divided by 0.1. This read does not write. |
| Private read | For a settled bank, match the exact visible cue and exactly one whole-word subject in the question. A unique match takes precedence. Ambiguity falls back to the shared read. |
| Reject | A duplicate event UID or a different revision for an already tracked source raises an error. A correction flag and source versioning are distinct mechanisms. |

Binary history estimates the observed outcome as (1 + matching count)/(2 + total). Categorical history uses one pseudocount per category. After at least eight observations for the key, a surprise increment is log(neutral probability / predicted probability). Consecutive evidence for a key accumulates with a floor of zero. A correction resets it.

- Above log 4 the bank opens a speculative probe. Tentative writes leave the confirmed reference recoverable.
- Starting at three comparable observations, a probe score above log 16 requests a split. Below log 4 it resolves as a false alarm. At four comparable items or eight buffered events without resolution it can become uncertain.
- A split can restore an existing sufficiently sampled alternative if its positive fit is unambiguous, open a new context, or leave the pending IDs unresolved. A correction during a probe first resolves the probe as uncertain.
- The bank bounds count histories at 128 across slots and retains up to 64 recent source/revision references per slot. The event log, seen IDs and unresolved bookkeeping are separate. The eight-slot limit alone does not bound every byte in a long-lived session.

### 6.5 Regulation and private revision are different mechanisms

**Optional attenuation.** The shared liquid controller has habituation and desensitization traces. A signature change or correction resets them. Qualification requires a stable, unambiguous, non-instruction observation, sufficient history and probability ≥0.8, among other guards. Calibration uses per-channel 60th and 95th percentiles and maxima. Extreme drives can bypass attenuation. Trace retention factors are 0.90 and 0.97. The controlled design maps lost drive through absolute H contributions and reduces write fractions by at most half. **The v6 live sessions construct banks without calibration.** In this case the gain is one and the traces decay. The retention result does not validate calibrated suppression.

**Private revision.** For positive-duration structured events with cue, object and both spans, the slot can maintain up to 16 private states keyed by (cue, object). Each starts from zero. Rewriting a subject refreshes its position in the eviction order. Its `Record` retains up to four confirmed keyed writes and one pending candidate.

1. A new key can be accepted immediately. Explicit correction replaces the key and clears pending state.
2. Agreement with an existing confirmed outcome cancels a pending reversal. An isolated conflict is held for confirmation.
3. A compatible second conflict can confirm the revision. Compatibility checks the outcome kind and categories, and handles disagreement on the same key. The two confirming observations can refer to different actions for the same subject.
4. When the confirmed tuple changes, replay the retained feature/address/time writes from a **zero matrix** through the same liquid cell. The old matrix is a shape template. This avoids repeatedly adding stale contradictory updates.
5. The shared fallback still receives ordinary writes. The private path and the context-level surprise probe can therefore react differently to the same observation.

### 6.6 Measured revision, one event at a time

Seed 1703, `Sessions(..., count=1)`, first world of `two/development/27000`. Cue `Checked` encoded as [8111,4549,4129], slot 1. The initial four observations establish that red lights the indicator and blue does not, for both the lock and the hammer. The question is `Checked panel. At the hammer, to light the indicator I press`.

| Observations visible | Hammer pending? | Hammer matrix Frobenius norm | Hammer answer | Lock norm and answer |
|---|---|---:|---|---|
| Original four | no | 3.02843 | red + newline | 3.02572, red + newline |
| Hammer red now fails | yes | 3.02843 | red + newline | 3.02572, red + newline |
| Hammer blue now succeeds | no | 3.04196 | blue + newline | 3.02572, red + newline |

The bank recorded `keep` on both new observations. The answer changed through private revision inside one context. The fitted model weights stayed fixed. This trace also illustrates why a single conflicting event can look like a failed correction when the input did not explicitly mark it as one.

<a id="reader"></a>
## 7. The protected reader's recurrent Transformer

The reader is a frozen `Unified` initialized with the v4.1.8 design and restored from a v4.9 bundle. Its separate Core has **462,048** parameters. It still uses the base rank-64 embedding, shared Prelude, Coda and final norm. It never calls the extra rank-96 branch, new Transformer blocks or independent Core.

### 7.1 State-only decoding

The live-memory test asks `bank.read_prompt` for one subject matrix, installs it as `frozen_h` on a shallow view of the reader, and appends the four registers to the question. It evaluates the last unpadded position, greedily selects a word and then a second token. Both decisions use the original tied vocabulary. A correct pair requires both opposite worlds to produce their respective answers and newlines.

With no episodic pages, a liquid read changes the reader's **relational value head**. The graph walk, memory cross-attention and copy decoder are unnecessary for this path. Blank controls omit the supplied state. The same words can lead to different answers because the selected matrix changes the distribution over role symbols.

### 7.2 Inside one reader pass

| Phase | Mechanism | Signal passed onward |
|---|---|---|
| Construct input | Normalize the Prelude output. At later depths, attend over that anchor and up to four recent outputs. A learned depth query scores normalized states separately for four groups of 64 channels. Add a depth embedding. | 256-channel token state x |
| Read the slot | Normalize the adapted 16-dimensional query and multiply by the selected 32 × 16 matrix. If there is bound evidence, add its read. | 32-channel signal b |
| Bias roles | Add `O_rel(b)` to logits for the 32 role symbols. Softmax and mix the 32 learned 64-dimensional symbol values. | One relational K/V head's values |
| Steer evidence | When pages exist, add `O_mem(b)` to the live 128-channel retrieval query, then normalize. | Per-source bias, combined with binding bias |
| Local and optional memory attention | Local attention uses rotated Q/K. Memory attention uses normalized pre-rotation queries and the encoded pool. Add the outputs, apply head gates, cap each head at RMS 1 before the output projection. | Attention residual |
| Feed-forward | SwiGLU plus a dynamic interaction branch on its features. | Candidate Transformer output |
| Exit gate | Interpolate from pass input to candidate with a learned 256-vector clamped to [0,1]. | State stored for later depth mixing |

The exit gate performs **channel interpolation**. At fixed depth the reader still executes all four passes. The reader has eight rows of loop embeddings and exit gates plus seven depth queries. Their presence does not give the separate neural Core pass embeddings.

### 7.3 What the specialized branches add

- **Sensory value residual.** The Prelude returns its initial sensory values. The reader's sensory head uses α × current + (1 − α) × initial, where α = sigmoid(g_alpha). On seed 1703, α ≈ 0.5011. Its companion relational head uses the learned symbolic distribution instead. The four query heads share these two K/V streams.
- **Entry and recurrent LoRA.** Seven projections carry rank-8 low-rank factors. Entry uses the full low-rank weight delta. Subsequent local projections use context-conditioned rank coordinates through a bounded `0.25 tanh` gate. The loaded design has `split_lora=False`. The historical split-factor implementation is inactive.
- **Convolution and attention guards.** This Core uses A/C causal depthwise convolutions and learned headwise sigmoid gates. The optional channel-gate and sensory-only designs are off. Only `GuardedCore` applies this per-head RMS bound.
- **Cooperative features.** The 256 SwiGLU features form 48 pairs, 20 groups of four and 10 groups of eight. That gives 48 + 120 + 280 = 448 pairwise interactions. Each multiplies two tanh-bounded features, a learned strength and an input-conditioned sigmoid gate. Sum within each group, divide by the square root of the number of pairs, then project 78 group values through rank 16 to 256. This adds a residual alongside ordinary SwiGLU.
- **Read feedback.** When there is a memory attention output, flatten its heads and the memory query. Project the query, normalized evidence and previous feedback state separately to 32 channels with tanh. Normalize their sum, then average it with the previous state. The next memory query receives a projected direction change with its original norm restored. Without pages, this feedback branch has no memory attention result to process.

**Why a frozen path can adapt.** Slot contents, query-dependent mixtures, allowed source positions and cache history are inputs. They can change during inference with every parameter frozen. Conversely, an optimizer update to a shared layer would change both paths. The training code explicitly excludes all reader parameters and checks the reader fingerprint.

<a id="evidence"></a>
## 8. Supplied evidence, from pages to an emitted answer

This is the richest reader mode. It requires the caller to supply records. The live button test in section 6 and the story test in section 10 exercise only subsets of the system.

### 8.1 Three streams meet

```text
Prompt + registers → shared Prelude → local reader state x
                    ↘ completed prompt event → liquid state M → Mq ──┐
                                                                    + → role and retrieval biases
Pages → episode encoding → binding matrix + directional walk → read ─┘
      ↘ temporary working memory → attention K/V and live keys
      ↘ source token IDs + origins → valid copy tokens and spans
Pass-by-pass candidate paths → selection → path gate → copy probability
```

`supplied.inputs` expects exactly six complete records that fit within 96 token slots per example. It creates a temporary token-ID store and packs those visible pages. This protocol does no candidate search. It appends the four registers to the prompt and creates a fresh scoped prompt event. The prompt prefix uses a prefix-LM mask. `prepare` derives query context from the visible prefix mean. Answer labels stay in the scorer.

The reader can also form retrieval queries for an external caller. It averages the tail of the Prelude states, by default up to 16 positions, applies a 128-dimensional projection and normalizes. With a supplied state it can also return a state-adjusted query. Candidate authorization, library access, durable storage and ranking policy remain caller concerns. The presence of this API does not establish recall from an arbitrary external corpus.

### 8.2 The episode encoder and the temporary workspace

1. **Encode once.** The original embedding and Prelude contextualize each unique episode. The usual supplied-page mask permits bidirectional attention inside already visible episodes. Padding is masked. A causal-source option exists separately.
2. **Form keys.** Project mean states to 128 dimensions and normalize. Fact metadata can restrict a mean to one fact within an episode. Complete single-fact episodes reuse their original key. Add the learned memory segment vector for working-memory computation.
3. **Gather a pool.** A chunk map gathers page positions, valid flags and provenance. The generic configuration has a chunk length of 128. The supplied harness sets its own query chunk length to prompt-with-registers length plus one. The 96 source slots are a separate dimension.
4. **Refine.** Project normalized 256-vectors to width 64. Optional query context contributes a projected bias initially and one quarter of it per round. Three shared rounds use four 16-dimensional attention heads, valid-token exchange, then a 64→96→64 SiLU residual. Mask invalid positions and project the normalized result back to 256 as an additive delta. The refiner has 78,273 parameters.
5. **Project for attention.** Prepare separate entry and subsequent K/V projections. Append a learned normalized null key with a zero value. Expand K/V heads for four queries. For a 96-token pool this yields 97 attention locations.
6. **Refine live keys.** Blend normalized pooled keys and normalized projections of refined token states, then normalize again. On seed 1703 the learned token-key blend is about 0.01789. The outer bias is a cosine score multiplied by `10 sigmoid(g_tau)`, about 4.0481. Invalid positions receive negative infinity. The learned null bias is about 1.4908 before binding effects.

The source pointer keys are derived from the **original contextual episode states**. Attention K/V use refined states. Origin metadata must remain aligned across both representations. This separation makes it possible to have good attention with an incorrect copy position.

### 8.3 A second 32 × 16 matrix, built from the pages

`Binding.encode` creates a transient `BoundMemory`. Its matrix has the same shape as a liquid slot but a different construction and lifetime.

| Field | How it is formed | Why it exists |
|---|---|---|
| Valid source positions | Intersection of source and packed-token validity | Exclude padding and prohibited tokens |
| Within-record membership | Same episode and fact IDs, both positions valid | Keep local role and summary computations inside a record |
| Cross-record links | Equal token IDs in different records, row-normalized | Transfer reached identity across records |
| Token features | Concatenate 16-dimensional start/end keys, RMS-normalize | Preserve two endpoint roles |
| Forward and reverse transitions | Project left/right roles, score scaled cosine, mask equal identities and out-of-record pairs, include a null option | Permit directional movement or no movement |
| Summary and matrix | Pool each record with learned logits. Project summary to a normalized 16-key and tanh-bounded 32-payload. Sum outer products with per-record length correction and square-root scaling. | Provide a parallel record read independent of catalog order |

The transient matrix starts from the records each time. This operation does not commit records to the subject bank. The event matrix in section 6 is built sequentially and has a learned time constant. Treating them as interchangeable would hide a crucial difference in update semantics.

### 8.4 Binding at each depth

A normalized 16-dimensional token query generates five sigmoid controls for direction, carry, target strength, null support and read mixing. Initial source scores combine a query/key cosine term scaled by six, learned request-to-record relevance and two visible-history factors.

**Factor router.** For each visible query token the router computes literal token support and a learned similarity branch using a sigmoid of 12 × (cosine − 0.60). It aggregates within records and compares each record with the best support for that token. Two learned gates use the current request and the visible history to weight deficits. A word unsupported everywhere cannot discriminate between records. These factors operate before the starting distribution is normalized.

The generic path mixes direct starts with cross-record carry from the previous pointer, then mixes forward and reverse transitions. When the directed walk has a visible anchor it can replace this fallback. The resulting target p supplies a position bias proportional to `6 × strength × p`. Its concentration `sum(p²)` also influences the null bias. Low concentration can favor the zero-value option. That alone does not cause the vocabulary to say “I don't know.”

The target reads a weighted feature value, optionally adds a transformed previous state modulated by the present query and path mass, then applies tanh. The mix control interpolates between the parallel matrix read and this path value. A selected persistent liquid read can be added before `O_rel` and `O_mem`. The live binding state and path become candidates for later selection. Only the newest binding advances the next walk step.

### 8.5 Directed traversal, lexical data and the cursor

**Structural assumption.** The walk groups short records by provenance, removes shared framing at their edges and treats the first and last remaining content positions as source and endpoint. The intervening phrase represents the relation. This assumes simple record structure and token-level entity identity. A general syntactic parser or unrestricted entity linker would require additional machinery.

- A visible source anchors the walk. Learned term projections and salience score the relation. Frequency correction and the specific-term rule emphasize distinctive cues. A requested distinctive term can receive a +12 preference.
- On the first step the predicate reader examines the complete word following the first visible source. It packs up to four BPE pieces in base 8192 and requires a visible closing boundary. A literal predicate match wins the lexical comparison. Otherwise a unique similarity above 0.25 with a lead above 0.05 can earn the first-hop +12 preference.
- The story table holds 8,080 packed keys and 8,080 × 48 vectors. The predicate table holds 2,341 surface keys, 2,341 family indices, 788 × 48 centers and 8,192 continuation flags. The lexical system includes morphological rules and fitted project-corpus statistics. Its results combine model behavior and explicit structural knowledge.
- Subsequent hops transfer mass only through matching identity links and eligible outgoing cues. An endpoint with no eligible continuation keeps its mass. Without an anchor the binding fallback remains available.
- The `both` cursor looks for the first complete [3,4,5,6] boundary in a single chunk. It requires one visible source mention, one to four valid consecutive predicate words after the anchor, an eligible first record and literal support for every requested cue. It narrows later transitions by occurrence. For a single cue or repeated cues it can select the candidate at the requested depth. Distinct multi-cue requests retain the ordinary selector.
- A synonym can help the first lexical choice and still fail the cursor's literal schedule. A repeated word, incomplete suffix or missing boundary can change which policy fires. The schedule applies only at the answer boundary.

### 8.6 Selecting a pass is different from stopping the Core

The reader packs a 32-dimensional feedback state followed by candidate pairs of 32 binding features and K path masses, newest first. At four passes and K = 96 this is 32 + 4 × 128 = **544 channels**. The selector compares candidates with a learned goal driven by recent distinctive cues, uses path concentration, and corrects for repeated identical paths so a revisited endpoint does not create extra votes. The pooled story-category mechanism can favor an intermediate or terminal type when a distinctive pre-subject noun is present. It does not uniquely identify two endpoints of the same structural type.

With a visible anchor the selector combines the candidates and applies the cursor override when eligible. Without an active anchor it can use the latest path. The selected path can correspond to an earlier pass even after all four Transformer steps have run. The text path has no such selector.

### 8.7 From source positions to emission

The base pointer has three routes. It can generate from the original vocabulary, copy a single source token or copy a contiguous span of 2–12 tokens. Projected start and end keys have width 16. Valid sources require known origins, non-control IDs and no newline. Span eligibility checks every interior adjacency and version. It cannot splice disjoint pages into one span.

The selected path is multiplied by a learned sigmoid gate on the hidden state. Let e be valid gated position mass after the implementation's cap and small numerical reserve, and m its sum. The joint probabilities are

```text
generate(y) = (1 − m) × ordinary_generate_route × vocabulary_probability(y)
copy(j)     = (1 − m) × ordinary_copy_route × ordinary_position_probability(j) + eⱼ
span(j,ℓ)   = (1 − m) × ordinary_span_route × ordinary_span_probability(j,ℓ)
```

The decoder adds duplicate single-token probabilities to the same vocabulary ID and combines identical span emissions. Remaining length and stop IDs constrain spans. Correct traversal, correct pass selection, winning the decoder competition and terminating are separate milestones. Diagnose each separately before modifying the walk.

### 8.8 Measured graph trace with the same words in different orders

I ran `score_v49.fork(31000)` through the protected reader inside seed 1703. Both prompts use the same six pages.

```text
The doctor called the girl.       The girl helped the boy.
The man helped the woman.         The teacher called the man.
The teacher helped the doctor.    The woman called the teacher.
```

Both questions begin `The one the one the one the woman`. The two-row input shape was [2,15] with 11 prefix tokens plus four registers. The page matrix was [2,32,16], and entry K/V shape was [2,4,97,64]. I captured the selector's input and output at the register boundary and reversed its newest-first storage for this table.

| Predicate suffix | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Selected and emitted |
|---|---|---|---|---|---|
| called called helped | teacher | man | woman | teacher | **woman** + newline |
| called helped called | teacher | doctor | girl | boy | **girl** + newline |

Each candidate above had maximum path mass 1.0 at that boundary. Both rows passed all five checks for reach, selection, first token, newline and strict correctness. For the same records joined with newlines and followed by the question, `system.generate(..., steps=2)` returned `the car` and `the ball`. This demonstrates two interfaces. It cannot isolate the effect of a particular subsystem. The page structure, masking, registers, recurrent network and decoder all changed.

<a id="training"></a>
## 9. How this particular checkpoint was built

### 9.1 Lineage

```text
Internally trained Bi-Liquid BACA reader
  → v4.1.8 subject revision
  → lexical tables, coverage repair and ordered cursor
  → frozen v4.9 export for each seed ─────────────────────────┐
                                                             ├─ v5.9 — 3M (Balanced) · #93 parent
Pooled wheel Core → learned context matching → rehearsal    │
  → agreement rules → mixed formats → #93 balanced practice ─┘
      ├─ v6.0 — 3M (Continued)
      ├─ v6.0 — 5M (Core Only), update only widened
      └─ v6.0 — 6M (Balanced), four stages expanded
```

The last three runs are siblings. `v6_train.start` reconstructs the 3M parent using `v49.pt` and the seed's `.balanced.pt` from #93, and checks the prior scorecard. It does not start with a finished `3M.mixed.pt`. Each seed carries its own history. The 2,899,968 target positions below cover the **last continuation only**. The weights originated inside the project. The earlier training and fitted tables are prior experience.

The separate Unified 6M experiment grows the original model from random initialization and uses a different training and memory procedure. Its “6M” counts inference parameters differently from the v6 ledger. It is useful context for an engineering choice, but comparing those scores cannot isolate where extra v6 capacity should go.

### 9.2 Function-preserving expansion

- Deep-copy the small independent Core on CPU. Widen its update from 256 to 1,280. Copy old incoming rows, biases, outgoing columns and final bias. Randomize new incoming rows and zero their outgoing columns. The old checkpoint remains usable.
- Create the extra tied table and its zero projection. Create both new blocks with zero attention-output and feed-forward-output matrices. Seed-local RNG contexts avoid consuming the caller's random stream.
- Compare initial next-token logits on the first batch with absolute tolerance 2 × 10⁻⁵ and relative tolerance 10⁻⁵. Require identical first and second greedy choices. The CPU tests also compare multiple depths. These checks cover specific inputs and the identity construction.
- Let AdamW optimize the four groups returned by `adapted()`, including all original independent Core parameters. Afterward, require nonzero contributions in every inspected new output column, changed neural fingerprint, unchanged parent fingerprint and a valid reload. A nonzero column establishes activity, while usefulness requires a behavioral test.

### 9.3 Training stream

| Quantity | Value per seed |
|---|---:|
| Optimizer updates | 1,536 |
| Windows per update | 16 forward game + 16 story |
| Window width | 60 tokens |
| Model input → label | positions 0–58 → positions 1–59 |
| Windows | 49,152 |
| Targets per source | 1,449,984 |
| Total predicted positions | 2,899,968 |

The story stream comes from a hash-checked filtered project cache. The window builder takes a contiguous normalized passage from an individual document, skips insufficient or duplicate windows and uses opposite ends of the document order for training and held blocks. The v6 procedure skips the preceding training slice, rechecks the #93 digest and checks 60-token prefix uniqueness across the assembled train and test panels. This is a reproducibility guard. A hash confirms identity with the accepted input, while the correctness of the filter itself requires separate checks.

The game stream has four three-word cycles. In conditional examples a move contains a starting symbol X, two cues A/B, an observed next symbol and newline. There are 12 moves in a 60-token window. Opposite twins can have the same starts and cues while reversing the hidden direction. Training rotates among single-cue rules, agreement rules and simpler wheel rehearsal. Rehearsal has 15 four-token moves, including holds and occasional direction flips. Mixed formatting varies the order XAB, XBA, AXB or ABX and substitutes one cue vocabulary at a time. The training targets are ordinary visible continuations. No probe answer, derived entailment label or external pretrained weight is supplied.

`v6_train.mix` reshapes each stream into half-batches and concatenates them. Each seed's stream digest matches the original v6 3M and 5M mixed runs. This controls data and update count. It leaves compute, parameter count and which layers train different. The 6M bundles inspected here cover the mixed condition. There is no trained shuffled 6M control in this scorecard.

### 9.4 Optimization and the live-memory check

1. Open 24 pairs of opposite worlds. For each world, encode two subjects and precompute two withheld revision events on CPU. Publish four initial events. Measure stable and changing subjects plus blank controls.
2. Move the neural module to CUDA. It shares physical modules with the reader, so some reader layers move too. Precomputing pending evidence avoids running a partially moved reader during the fit. Use a fresh fused AdamW with peak learning rate 0.001, default AdamW moments, weight decay 0.01 and gradient norm clipping at 1.0 with nonfinite errors enabled.
3. Compute ordinary all-position next-token cross-entropy. BF16 autocast covers the forward path, with FP32 matching and loss logits. Backpropagate through the four shared updates and the outer stages. This run uses no multi-token auxiliary, JEPA head, pointer supervision, reader loss or adaptive stop loss.
4. Warm up for 24 updates, hold the peak and use a 96-update cosine cooldown toward 5% of peak. At update 768, publish the two pending observations to each existing bank. They add no optimizer targets.
5. Return the model to CPU evaluation mode. Query the **same live banks** again and verify that the frozen reader's tensors have not changed. Export and reload a standalone bundle. The scorecard records before/after outcomes. Rerunning evaluation loads these recorded memory outcomes, while the text panels are recomputed.

| Seed | First → last 64-update mean training loss | Fit seconds | Peak allocated GPU memory |
|---|---:|---:|---:|
| 1701 | 3.60860 → 1.86595 | 66.71 | 411.2 MiB |
| 1702 | 3.62578 → 1.83773 | 69.01 | 410.2 MiB |
| 1703 | 3.70757 → 1.85349 | 66.46 | 411.2 MiB |

These are mixed training losses. They cannot substitute for story-only loss. The machine used an RTX 3080 and PyTorch 2.9.1+cu130. Timing overlaps other local work. Peak allocation excludes driver overhead and other processes.

### 9.5 Persistence, validation and failure modes

`Balanced6.export` writes one exclusive-create PyTorch file with a metadata dictionary, the original reader bundle embedded as bytes and the adapted modules' state dictionary. The loader rebuilds the frozen architecture and tables, restores the independent modules strictly on CPU, and requires recomputed metadata to match. The base weights appear once. There is no separate optimizer, scheduler, tokenizer file, generated history or live bank inside this export.

| Seed | 3M source | Frozen parent | Mixed stream | Final neural fingerprint |
|---|---|---|---|---|
| 1701 | `3ee472d98d12` | `b267219cc183` | `aa210d9d445f` | `74cac8189626` |
| 1702 | `385b388dc962` | `3ce4c12bd7e1` | `1ce2a6a194df` | `b5caac4ac14f` |
| 1703 | `766ed6104652` | `f868367336be` | `5a4e26b174c5` | `f8bbd9e7fdf6` |

Shown as 12-character prefixes. Full digests and the initial expanded fingerprint are in the scorecard. The common 3M source and the functionally equivalent expanded state have different tensor fingerprints. The tokenizer identity is `e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c`.

A tensor digest does not specify software behavior. The ordered cursor, tokenization, state-update policy and decoding rules also depend on code. Preserve the code revision, tokenizer and bundle together. A model file alone cannot reproduce a previously running conversation.

<a id="scores"></a>
## 10. What the experiments measure

### 10.1 Matched v6.0 comparison

| Metric | v5.9 — 3M (Balanced) | v6.0 — 3M (Continued) | v6.0 — 5M (Core Only) | v6.0 — 6M (Balanced) |
|---|---:|---:|---:|---:|
| Fresh story loss, nats per target ↓ | 6.793 | 6.354 | 5.996 | **2.741** |
| Next token correct | 27.14% | 33.32% | 38.08% | **45.27%** |
| Both next tokens, /768 | 17 | 41 | 47 | **99** |
| Strict wheel pairs, /432 | 426 | 424 | **428** | 420 |
| New conditional groups, /36 | 18 | **21** | 20 | 14 |
| Earlier orders, /36 | 20 | 21 | **22** | 15 |
| #93 fresh orders, /36 | **21** | **21** | **21** | 15 |

Sources are the [v6 width study](../reports/bi_liquid_v6.json) and [balanced scorecard](../reports/bi_liquid_v6_balanced.json). The reported 6M outcomes were reproduced by reloading all three checkpoints. The comparisons concern these particular runs.

| Seed | Story hits /16,384 | Two-token hits /256 | Wheel pairs /144 | New groups out of 12, start → 3M → 5M → 6M |
|---|---:|---:|---:|---|
| 1701 | 7,471 | 35 | 144 | 0 → 0 → 0 → 0 |
| 1702 | 7,386 | 28 | 132 | 10 → 11 → 11 → 4 |
| 1703 | 7,396 | 36 | 144 | 8 → 10 → 9 → 10 |

Seed 1703 is the best starting point to inspect a successful conditional computation. Seed 1702 is more informative for studying interference. Seed 1701 separates good short continuations and wheel performance from completing conditional groups. No voting among seeds occurs.

### 10.2 Denominators, controls and blind spots

- **Stories.** Each panel has 256 windows with 64 next-token targets. Fresh evaluation totals 22,253/49,152 correct across three replays of the same target positions. Shifting the target stories relative to the predictions leaves 4,034 hits. The two-token check starts with 32 tokens and feeds back the first greedy prediction. It requires both tokens correct and scores 99/768. These tests do not measure full-story coherence.
- **Wheel pairs.** A pair requires both opposite hidden directions and correct newlines. A model can score 144/144 on this task and still fail all strict conditional groups.
- **Conditional groups.** Each of 12 groups contains four cue combinations in two opposite worlds. A group must be correct on all eight answers in each of four wordings. That is 32 correct first words for one point. Strict scoring additionally requires every newline. The same 12 groups recur across three seeds. The 36 observations are correlated. A one-token mistake can eliminate a whole group.
- **Memory.** Each seed scored 24/24 stable pairs and 24/24 changed pairs before and after the continuation. Blank-state controls scored 0/24. This establishes preservation of a caller-routed memory behavior under the probe's structured inputs. It does not show that a free-form message will be written, retrieved and used by `generate`.
- **Negative results.** Ordinary text decoding got 0/288 exact color-and-item phrases, 0/432 complete supported answers and 0/576 required abstentions across the supplied-record-as-text diagnostics. These tests serialize the facts as text and bypass the pointer. No external entailment benchmark result is claimed.

### 10.3 Depth sweep on the new conditional panel

| Passes or control | First words /1,152 | Opposite pairs /576 | Complete groups by wording /144 | Newlines /1,152 |
|---|---:|---:|---:|---:|
| 1 | 560 | 161 | 9 | 1,061 |
| 2 | 741 | 269 | 37 | 1,132 |
| 4 | 869 | 344 | 70 | 1,147 |
| 8 | 884 | 353 | 78 | 1,150 |
| Uniform pooling | 537 | 86 | 0 | 1,152 |
| Query suffix only | 576 | 0 | 0 | 1,152 |

Here one wording counts independently. The headline 14/36 instead intersects group identities across all four wordings. The archived vectors cannot tell us the eight-pass intersection. The gain from 70 to 78 is worth investigating. The sweep does not establish eight passes as the best default. The controls also show that reliably emitting a newline can coexist with zero solved groups.

<a id="cuts"></a>
## 11. What happens when a component is removed?

**New post-training measurements for this report.** I reloaded a clean copy of each trained model for each condition. Each run used the original fresh story windows and four new conditional wordings. I checked all intact story counts, losses, two-token hits and solved-group identities against the scorecard first. No model was retrained or saved over. The reproduction code is in Appendix A.

| Intervention | Next token /49,152 | Accuracy | Nats ↓ | Two tokens /768 | Groups by seed 1701 / 1702 / 1703 | Total /36 |
|---|---:|---:|---:|---:|---|---:|
| Intact | 22,253 | 45.274% | 2.7409 | 99 | 0 / 4 / 10 | 14 |
| Omit rank-96 input term only | 22,235 | 45.237% | 2.7454 | 102 | 0 / 5 / 9 | 14 |
| Omit rank-96 logit term only | 8,721 | 17.743% | 7.1774 | 6 | 0 / 3 / 2 | 5 |
| Omit both rank-96 terms | 8,710 | 17.721% | 7.1822 | 7 | 0 / 3 / 2 | 5 |
| Bypass additional input block | 17,703 | 36.017% | 3.4760 | 57 | 0 / 10 / 5 | 15 |
| Zero new Core output columns | 19,332 | 39.331% | 3.1115 | 81 | 0 / 5 / 7 | 12 |
| Bypass additional output block | 18,214 | 37.056% | 3.4623 | 45 | 0 / 7 / 11 | 18 |
| Force uniform context weights | 22,245 | 45.258% | 2.7429 | 97 | 0 / 0 / 0 | 0 |
| Zero scalar writes | 18,588 | 37.817% | 3.3030 | 61 | 0 / 0 / 0 | 0 |

These are **dependence tests after joint training**. A removal changes the distribution seen by downstream layers. It cannot reconstruct the model that would have emerged if the component had never been available. The drops cannot be added or interpreted as shares of intelligence.

### 11.1 What the results suggest

**The extra table earns most of its measured effect at readout.** Suppressing its contribution to logits cost 13,532 correct token decisions in aggregate. Suppressing only the input term cost 18. The same parameters are tied. This does not imply one can save 811,008 entries by removing only the input operation. It does motivate checking how much learning signal comes from the two uses.

**Where to look for the conditional skill.** Uniform matching lost all 14 groups with a net loss of only eight story hits. Zero writes also eliminated all groups and reduced story accuracy by about 7.46 percentage points. The distinction is consistent with story prediction using a pooled scalar while this conditional task depends on how the scalar is addressed. The mechanism is not sufficient by itself, as seed 1701 illustrates.

**The outer blocks have different interactions across seeds.** Input bypass moved seed 1702 from 4 to 10 groups and seed 1703 from 10 to 5. A pooled change of +1 conceals opposite effects. Output bypass improved the combined result from 14 to 18 while costing 4,039 story hits. This makes interference near the output a specific hypothesis. It does not establish that deleting the block and retraining would be beneficial.

**The extra recurrent units contribute.** Removing the 1,024 new outgoing columns costs 2,921 story hits and a net two groups. The surviving 256 units and every other adapted stage were still trained jointly. The earlier 3M system had a different training history.

### 11.2 Individual outcomes worth reproducing

Group IDs are zero-based and intersected across wordings. Use them to track which individual cases change.

| Seed and condition | Solved groups |
|---|---|
| 1702 intact | 0, 2, 5, 10 |
| 1702 input block bypassed | 0, 2, 3, 4, 5, 6, 8, 9, 10, 11 |
| 1702 output block bypassed | 0, 1, 2, 3, 5, 6, 10 |
| 1703 intact | 0, 1, 2, 3, 5, 6, 7, 9, 10, 11 |
| 1703 input block bypassed | 3, 6, 9, 10, 11 |
| 1703 output block bypassed | 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11 |

For example, isolate seed 1702 group 6. Both outer-block bypasses recover it. Inspect the 32 individual answer margins for that group before attributing the original failure to a single layer.

<a id="debug"></a>
## 12. How to pick it apart next

| Symptom | First inspection | Discriminating test |
|---|---|---|
| A remembered fact is ignored | Which method ran? Was a bank queried? | Hold question tokens fixed and swap selected matrices. Repeat with no matrix. |
| The wrong subject changes | Cue tuple, whole-word matches, slot ID, private index | Log `read_prompt` and compare private and fallback results. Test two named subjects in one question. |
| One contradiction has no effect | Pending versus confirmed writes | Present a second consistent change and an explicit correction in separate fresh banks. |
| A graph answer is one hop late | Ordered eligibility and each depth's path | Compare reached, selected, emitted and terminated. If pass three is right and pass four is wrong, inspect selection first. |
| The right source loses to a common word | Path gate, route probabilities, duplicate mass | Log the joint generate/copy/span scores before taking the argmax. |
| A conditional answer fails despite good language | Shifted keys, writes, scalar context, output margin | Compare intact, uniform and zero-write runs on the same twin prompts. |
| A token changes on batched inference | Last visible index, pad handling, rotary position | Repeat with equal-length unpadded rows and compare full logits. |
| Loaded output differs | Bundle schema, seed, tokenizer, train/eval mode and precision | Compare fingerprints and one fixed CPU trace before investigating GPU kernels. |

### Three controlled follow-ups

1. **Find the point of loss in seed 1702.** On a diagnostic split, interpolate the added input or output residual from zero to full strength, one at a time. Track story loss, correct-vs-opposite word margins, newline margins and group identity. Use untouched examples to confirm any operating point. A smooth tradeoff and a few near-tie flips imply different problems.
2. **Test the context bottleneck.** Compare the present one-scalar read with a small multi-channel read or a query recomputed from the evolving hidden state. Match budget, source, optimizer, games and token order. Use shuffled outcomes and fresh word orders. The current uniform test establishes dependence. Choosing a replacement requires a new comparison.
3. **Separate size from placement.** A Core-only increase in multiples of 769 entries can closely match the current budget. For example, 4,046 extra units add 3,111,374 entries, giving width 4,302 and a 5,994,441-entry bundle, 206 entries above the balanced model. This control has yet to be trained. Record computation and runtime as well as parameter count. Compare paired seeds with identical history before drawing a conclusion about allocation.

The immediate engineering question is whether the added input and output transformations disturb a rule already present in the common starting model. The current evidence favors measuring those transformations separately before increasing width again.

<a id="lab"></a>
## Appendix A. Reproduce the observations

Run the following Python blocks in order from the repository root with the project environment active. Use the matching local tokenizer and checkpoints. The files are intentionally excluded from Git. The first four examples run on CPU. The last uses CUDA and the verified story cache. It reads a new model for every intervention and never overwrites a checkpoint.

### A1. Load, count, generate

```python
from pathlib import Path
import torch
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v6_balanced import Balanced6

torch.set_num_threads(1)
tok_file = Path("G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json")
folder = Path("checkpoints/v6-balanced")
tok = load(tok_file)
system = Balanced6.load(folder / "1703.6M.mixed.pt")
m, r = system.neural, system.memory
text, reader = set(m.parameters()), set(r.parameters())
count = lambda params: sum(p.numel() for p in params)
assert (count(text), count(reader), count(text & reader)) == (4877089, 2009665, 1339137)
assert len(text | reader) == 185 and count(text | reader) == 5547617
assert count(p for p in text if p.requires_grad) == 3537952
ids = torch.tensor([tok.encode("The little boy")])
new = system.generate(ids, steps=4)
print(system.budget(), new.tolist(), tok.decode(torch.cat([ids, new], 1)[0].tolist()))
```

### A2. Reconstruct the recurrent computation

```python
from torch.nn import functional as F
from dev_slm_liquid.context_attention import summarize

with torch.inference_mode():
    x = m.prelude(m.embedder.embed(ids), m.rope, is_causal=True)[0]
    x = m.input_block(x, m.rope, is_causal=True)[0]
    core = m.core.base
    windows = F.pad(core.input(x), (0, 0, 3, 0)).unfold(1, 4, 1).flatten(2)
    a, b = core.local(windows).chunk(2, -1)
    f = core.norm(F.silu(a) * b)
    w = core.write(f)
    q = F.normalize(m.core.match(f), dim=-1)
    keys = F.pad(q[:, :-1], (0, 0, 1, 0))
    weights = (6 * q[0, -1] @ keys[0].T).softmax(-1)
    context = summarize(f, w, m.core.match)
    print(w.flatten().tolist(), weights.tolist(), context.flatten().tolist())
    h = f
    for depth in range(4):
        z = torch.cat([h, f, f * context], dim=-1)
        nxt = core.update(h + core.step(z))
        print(depth + 1, (nxt[0, -1] - h[0, -1]).norm().item(),
              F.cosine_similarity(h[0, -1], nxt[0, -1], dim=-1).item())
        h = nxt
    torch.testing.assert_close(core.output(h), m.core(x, 4))
    prefix = ids
    for _ in range(4):
        last = m.forward_hidden(prefix, num_loops=4)[0][0, -1]
        logits = m.embedder.project_logits(last)
        base = m.embedder.base.project_logits(last)
        i = int(logits.argmax())
        print(i, float(base[i]), float(logits[i] - base[i]), float(logits.softmax(-1)[i]))
        prefix = torch.cat([prefix, prefix.new_tensor([[i]])], dim=1)
```

### A3. Inspect a private revision

This deliberately publishes the two pending events individually in a disposable bank so the intermediate state is visible. The ordinary training check publishes them together.

```python
from dev_slm_liquid.balance_memory import Sessions
from dev_slm_liquid.buttons_v41 import question
from dev_slm_liquid.fork_a_health import greedy

with torch.inference_mode():
    session = Sessions(r, tok, count=1)
    bank, cue, key, stable, old, revised, pending = session.rows[0]
    for event in (None, *pending):
        if event is not None:
            bank.observe(r.cell, event)
        for subject in (stable, old):
            prompt = question(subject, True)
            slot, matrix = bank.read_prompt(key, cue, prompt, soft=True)
            record = bank.slots[slot].records[(cue, subject.device)]
            out = greedy(r, tok, [prompt], matrix[None])
            print(bank.cursor, subject.device, bool(record.pending),
                  round(matrix.norm().item(), 5), repr(tok.decode(out[0].tolist())))
```

### A4. Capture the actual evidence trajectory

```python
from dev_slm_liquid.score_v49 import fork
from dev_slm_liquid.score_v4110 import trace
from dev_slm_liquid.readout_trace import prepare

with torch.inference_mode():
    rows = list(fork(31000))
    _, _, _, mem = prepare(r, tok, rows)
    captures = []
    def capture(module, args, selected):
        paths = torch.cat((args[0][:, -1, :, 32:].flip(1), selected[:, -1:]), dim=1)
        captures.append(mem.sources.ids.gather(1, paths.argmax(-1)).tolist())
    with r.cell.binding.selector.register_forward_hook(capture):
        checks = trace(r, tok, rows)
    print([[tok.decode([i]) for i in row] for row in captures[0]])
    print(checks.tolist())
    for row in rows:
        prompt = "\n".join((*row.records, row.prompt))
        print(tok.decode(system.generate(torch.tensor([tok.encode(prompt)]), 2)[0].tolist()))
```

The first capture is the answer boundary. The subsequent decode can trigger another hook call. Reporting the last capture instead would describe a different decision.

### A5. Reproduce the component removals

The labels “input rank” and “output rank” below refer to only one use of the same extra vocabulary. “Both ranks” disables both uses of the **additional** rank-96 term. The base rank-64 vocabulary remains active in every condition. An all-zero match projection gives uniform weights over legal positions. This uses the original attention code to preserve the rest of the forward path.

```python
from pathlib import Path
import json
import torch
from dev_slm_liquid.balance_eval import language, reasoning
from dev_slm_liquid.balance_report import joint
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v6_balanced import Balanced6
from dev_slm_liquid.v6_probe import NEW, battery_rows
from dev_slm_liquid.v6_train import stories
from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.wheel_eval import predict

def intervene(m, case):
    v = m.embedder
    if case in ("input rank", "both ranks"):
        v.embed = v.base.embed
    if case in ("output rank", "both ranks"):
        v.project_logits = v.base.project_logits
    if case in ("input block", "output block"):
        block = getattr(m, case.replace(" ", "_"))
        block.wo.weight.zero_()
        block.w_down.weight.zero_()
    if case == "new units":
        m.core.base.step[2].weight[:, 256:].zero_()
    if case == "no writes":
        m.core.base.write.weight.zero_()
    if case == "uniform":
        m.core.match.weight.zero_()

@torch.inference_mode()
def audit(tok_file, cache, folder):
    tok = load(tok_file)
    fresh = stories(tok, cache)[1]["fresh"]
    ref = json.loads(Path("reports/bi_liquid_v6_balanced.json").read_text())
    assert digest(fresh) == ref["held"]["fresh"]
    panels = {k: (r, torch.tensor([tok.encode(x.prompt) for x in r], device="cuda"))
              for k, r in battery_rows(tok).items() if k in NEW}
    results = {}
    for case in ("intact", "input rank", "output rank", "both ranks", "input block",
                 "new units", "output block", "uniform", "no writes"):
        results[case] = []
        for seed, item in ref["seeds"].items():
            s = Balanced6.load(folder / f"{seed}.6M.mixed.pt")
            old = item["arms"]["mixed"]
            assert s.metadata()["fingerprint"] == old["fingerprint"]
            m = s.neural.cuda()
            intervene(m, case)
            story = language(m, fresh.cuda())
            _, a, b = predict(m, fresh[:, :32].cuda(), 4)
            two = int((torch.stack([a, b], 1).cpu() == fresh[:, 32:34]).all(1).sum())
            row = dict(panels=reasoning(m, tok, panels))
            groups = sorted(joint(row, NEW))
            if case == "intact":
                assert story == old["language"]["fresh"] and two == old["two_tokens"]
                assert groups == sorted(joint(old, NEW))
            results[case].append([story["correct"], two, story["nll"], groups])
        print(case, results[case], flush=True)
    return results

cache = Path("G:/dev-slm-v4111/checkpoints/v4111/filtered.npz")
results = audit(tok_file, cache, folder)
for name, values in results.items():
    print(name, sum(v[0] for v in values), sum(v[1] for v in values),
          sum(v[2] for v in values) / len(values), [len(v[3]) for v in values])
```

Exact floating-point checks above target the original runtime. If a different device or PyTorch version fails the reference equality, record the differences before interpreting the removals. Keep the fresh panel as a diagnostic and reserve an untouched split for any subsequent model selection.

<a id="source"></a>
## Appendix B. Source map

All file links below are relative to this report in `docs/`. Search the indicated symbols if line numbers change.

| System | Open first | Follow next |
|---|---|---|
| Bundle construction and generation | [v6_balanced.py](../dev_slm_liquid/v6_balanced.py), `Balanced6` | [v6.py](../dev_slm_liquid/v6.py), `widen` and `generate` |
| Token contract | [supplied.py](../dev_slm_liquid/supplied.py), `load` and `inputs` | [bpe.py](../dev_slm/tokenizer/bpe.py), `DevelopmentalTokenizer` |
| Shared and new Transformer blocks | [layers.py](../dev_slm/model/layers.py), `TransformerBlock.forward_cached` | [v6_balanced.py](../dev_slm_liquid/v6_balanced.py), `stage` |
| Neural recurrence | [wheel_pool.py](../dev_slm_liquid/wheel_pool.py), `PooledCore` | [context_attention.py](../dev_slm_liquid/context_attention.py), `Attentive` |
| Original reader and configuration | [bundle_v49.py](../dev_slm_liquid/bundle_v49.py), `load_bundle` | [model.py](../dev_slm_liquid/model.py), `Unified` and `_view` |
| Event segmentation | [scan.py](../dev_slm_liquid/scan.py), `Row` and `scan` | [contexts.py](../dev_slm_liquid/contexts.py), `Bank.observe` |
| Event dynamics | [liquid.py](../dev_slm_liquid/liquid.py), `Liquid.forward` | [relational.py](../dev_slm_liquid/relational.py), `RelationalLiquid` |
| Revision and memory evaluation | [revision.py](../dev_slm_liquid/revision.py), `Record` | [balance_memory.py](../dev_slm_liquid/balance_memory.py), [fork_a_health.py](../dev_slm_liquid/fork_a_health.py) |
| Reader backbone and working memory | [recursive.py](../dev_slm/model/recursive.py), `WorkingMemoryRefiner` | [architecture.py](../dev_slm_liquid/architecture.py), [cooperation.py](../dev_slm/model/cooperation.py) |
| Binding and graph | [binding.py](../dev_slm_liquid/binding.py), `FactorRouter` and `Binding` | [walk.py](../dev_slm_liquid/walk.py), `RelationWalk` |
| Predicate and category heuristics | [relations_v419.py](../dev_slm_liquid/relations_v419.py) | [semantics.py](../dev_slm_liquid/semantics.py), [coverage repair](BI_LIQUID_V4111.md) |
| Ordered progress and pass selection | [progress_v4110.py](../dev_slm_liquid/progress_v4110.py) | [trajectory.py](../dev_slm_liquid/trajectory.py), `PassSelector` |
| Candidate emission | [pointer.py](../dev_slm/model/pointer.py), `PointerCoda` | [evidence_output.py](../dev_slm_liquid/evidence_output.py), `evidence_mixture` |
| Supplied-page probe | [readout_trace.py](../dev_slm_liquid/readout_trace.py), `prepare` | [score_v4110.py](../dev_slm_liquid/score_v4110.py), [score_v49.py](../dev_slm_liquid/score_v49.py) |
| Input assembly | [v6_train.py](../dev_slm_liquid/v6_train.py), `stories` and `streams` | [context_play.py](../dev_slm_liquid/context_play.py), [interaction_train.py](../dev_slm_liquid/interaction_train.py), [format_train.py](../dev_slm_liquid/format_train.py) |
| Continuation | [v6_balanced_train.py](../dev_slm_liquid/v6_balanced_train.py) | [context_fit.py](../dev_slm_liquid/context_fit.py), [optim.py](../dev_slm/train/optim.py) |
| Scoring | [v6_balanced_eval.py](../dev_slm_liquid/v6_balanced_eval.py) | [v6_eval.py](../dev_slm_liquid/v6_eval.py), [balance_eval.py](../dev_slm_liquid/balance_eval.py), [v6_report.py](../dev_slm_liquid/v6_report.py) |
| Regression checks | [balanced tests](../tests/test_liquid_v6_balanced.py) | [v6 tests](../tests/test_liquid_v6.py), [reader tests](../tests/test_liquid_v49.py) |
| Earlier studies | [v4.9](BI_LIQUID_V49.md), [wheel learning](BI_LIQUID_WHEELS.md), [format transfer](BI_LIQUID_FORMATS.md) | [balanced practice](BI_LIQUID_BALANCE.md), [v6](BI_LIQUID_V6.md), [6M reproduction](BI_LIQUID_V6_BALANCED.md) |

<a id="inventory"></a>
## Appendix C. Complete parameter inventory

I enumerated both live objects in seed 1703 and deduplicated the parameters by Python object identity. All 185 tensors appear once. Shared rows use their `memory` names. For the text path the base vocabulary is `neural.embedder.base`, and the other shared modules use their ordinary child names. Shapes follow PyTorch storage order. RMS means the square root of the mean squared weight in FP32, rounded to five significant digits. Functional importance requires a separate test.

The only all-zero parameter tensors in this snapshot are `memory.cell.binding.strength` and `memory.cell.binding.factors.threshold`. Their zero values enter sigmoid expressions. Zero logits can still produce nonzero gates.

### Counted non-parameter buffers

| Under `memory.cell.binding.walk` | Storage | Entries |
|---|---|---:|
| `stories.index` | int64 [8080] | 8,080 |
| `stories.vectors` | float32 [8080,48] | 387,840 |
| `predicates.index` | int64 [2341] | 2,341 |
| `predicates.families` | int64 [2341] | 2,341 |
| `predicates.centers` | float32 [788,48] | 37,824 |
| `predicates.continuation` | bool [8192] | 8,192 |
| **Total** | | **446,618** |

Other implementation buffers such as rotary tables, the nominal rate schedule and fixed cooperative interaction indices fall outside the published budget. Ephemeral matrices and event data are not parameters.


### Shared · 35 tensors

| Parameter | Shape | Entries | Weight RMS |
|---|---|---:|---:|
| `memory.coda.canon_a.weight` | 256 × 1 × 4 | 1,024 | 0.023356 |
| `memory.coda.canon_c.weight` | 256 × 1 × 4 | 1,024 | 0.025543 |
| `memory.coda.k_norm.weight` | 64 | 64 | 1.0145 |
| `memory.coda.n1.weight` | 256 | 256 | 1.0054 |
| `memory.coda.n2.weight` | 256 | 256 | 1.0094 |
| `memory.coda.q_norm.weight` | 64 | 64 | 1.0147 |
| `memory.coda.w_attn_gate.weight` | 4 × 256 | 1,024 | 0.066095 |
| `memory.coda.w_down.weight` | 256 × 256 | 65,536 | 0.031585 |
| `memory.coda.w_gate.weight` | 256 × 256 | 65,536 | 0.062369 |
| `memory.coda.w_up.weight` | 256 × 256 | 65,536 | 0.062749 |
| `memory.coda.wk.weight` | 128 × 256 | 32,768 | 0.064954 |
| `memory.coda.wo.weight` | 256 × 256 | 65,536 | 0.031482 |
| `memory.coda.wq.weight` | 256 × 256 | 65,536 | 0.062116 |
| `memory.coda.wv.weight` | 128 × 256 | 32,768 | 0.061884 |
| `memory.embedder.emb.weight` | 8192 × 64 | 524,288 | 0.13757 |
| `memory.embedder.emb_norm.weight` | 256 | 256 | 0.99866 |
| `memory.embedder.logit_gain` | 1 | 1 | 0.2305 |
| `memory.embedder.p_in.weight` | 256 × 64 | 16,384 | 0.12994 |
| `memory.final_norm.weight` | 256 | 256 | 1.081 |
| `memory.prelude.canon_a.weight` | 256 × 1 × 4 | 1,024 | 0.02398 |
| `memory.prelude.canon_b.weight` | 512 × 1 × 4 | 2,048 | 0.022417 |
| `memory.prelude.canon_c.weight` | 256 × 1 × 4 | 1,024 | 0.020143 |
| `memory.prelude.canon_d.weight` | 512 × 1 × 4 | 2,048 | 0.020142 |
| `memory.prelude.k_norm.weight` | 64 | 64 | 1.0018 |
| `memory.prelude.n1.weight` | 256 | 256 | 1.0028 |
| `memory.prelude.n2.weight` | 256 | 256 | 1.0018 |
| `memory.prelude.q_norm.weight` | 64 | 64 | 1.0019 |
| `memory.prelude.w_attn_gate.weight` | 4 × 256 | 1,024 | 0.065605 |
| `memory.prelude.w_down.weight` | 256 × 256 | 65,536 | 0.032871 |
| `memory.prelude.w_gate.weight` | 256 × 256 | 65,536 | 0.061828 |
| `memory.prelude.w_up.weight` | 256 × 256 | 65,536 | 0.061903 |
| `memory.prelude.wk.weight` | 128 × 256 | 32,768 | 0.063436 |
| `memory.prelude.wo.weight` | 256 × 256 | 65,536 | 0.032573 |
| `memory.prelude.wq.weight` | 256 × 256 | 65,536 | 0.061983 |
| `memory.prelude.wv.weight` | 128 × 256 | 32,768 | 0.061174 |

### Text only · 44 tensors

| Parameter | Shape | Entries | Weight RMS |
|---|---|---:|---:|
| `neural.core.base.input.0.bias` | 256 | 256 | 0.079423 |
| `neural.core.base.input.0.weight` | 256 | 256 | 0.93057 |
| `neural.core.base.input.1.bias` | 96 | 96 | 0.053329 |
| `neural.core.base.input.1.weight` | 96 × 256 | 24,576 | 0.071981 |
| `neural.core.base.input.2.bias` | 96 | 96 | 0.040383 |
| `neural.core.base.input.2.weight` | 96 | 96 | 0.90408 |
| `neural.core.base.local.bias` | 384 | 384 | 0.061804 |
| `neural.core.base.local.weight` | 384 × 384 | 147,456 | 0.072637 |
| `neural.core.base.norm.bias` | 192 | 192 | 0.037905 |
| `neural.core.base.norm.weight` | 192 | 192 | 0.98802 |
| `neural.core.base.output.bias` | 256 | 256 | 0.077773 |
| `neural.core.base.output.weight` | 256 × 192 | 49,152 | 0.091139 |
| `neural.core.base.step.0.bias` | 1280 | 1,280 | 0.054582 |
| `neural.core.base.step.0.weight` | 1280 × 576 | 737,280 | 0.062153 |
| `neural.core.base.step.2.bias` | 192 | 192 | 0.057414 |
| `neural.core.base.step.2.weight` | 192 × 1280 | 245,760 | 0.047051 |
| `neural.core.base.update.bias` | 192 | 192 | 0.063306 |
| `neural.core.base.update.weight` | 192 | 192 | 1.0211 |
| `neural.core.base.write.weight` | 1 × 192 | 192 | 0.026886 |
| `neural.core.match.weight` | 32 × 192 | 6,144 | 0.078838 |
| `neural.embedder.extra.projection.weight` | 256 × 96 | 24,576 | 0.036269 |
| `neural.embedder.extra.table.weight` | 8192 × 96 | 786,432 | 0.14629 |
| `neural.input_block.k_norm.weight` | 64 | 64 | 0.8982 |
| `neural.input_block.n1.weight` | 256 | 256 | 0.88504 |
| `neural.input_block.n2.weight` | 256 | 256 | 0.80471 |
| `neural.input_block.q_norm.weight` | 64 | 64 | 0.89862 |
| `neural.input_block.w_down.weight` | 256 × 728 | 186,368 | 0.027342 |
| `neural.input_block.w_gate.weight` | 728 × 256 | 186,368 | 0.072533 |
| `neural.input_block.w_up.weight` | 728 × 256 | 186,368 | 0.068241 |
| `neural.input_block.wk.weight` | 128 × 256 | 32,768 | 0.070213 |
| `neural.input_block.wo.weight` | 256 × 256 | 65,536 | 0.02073 |
| `neural.input_block.wq.weight` | 256 × 256 | 65,536 | 0.069417 |
| `neural.input_block.wv.weight` | 128 × 256 | 32,768 | 0.061023 |
| `neural.output_block.k_norm.weight` | 64 | 64 | 0.91506 |
| `neural.output_block.n1.weight` | 256 | 256 | 0.96704 |
| `neural.output_block.n2.weight` | 256 | 256 | 0.89732 |
| `neural.output_block.q_norm.weight` | 64 | 64 | 0.91273 |
| `neural.output_block.w_down.weight` | 256 × 728 | 186,368 | 0.035952 |
| `neural.output_block.w_gate.weight` | 728 × 256 | 186,368 | 0.075278 |
| `neural.output_block.w_up.weight` | 728 × 256 | 186,368 | 0.072373 |
| `neural.output_block.wk.weight` | 128 × 256 | 32,768 | 0.07653 |
| `neural.output_block.wo.weight` | 256 × 256 | 65,536 | 0.037003 |
| `neural.output_block.wq.weight` | 256 × 256 | 65,536 | 0.07644 |
| `neural.output_block.wv.weight` | 128 × 256 | 32,768 | 0.072304 |

### Reader only · 106 tensors

| Parameter | Shape | Entries | Weight RMS |
|---|---|---:|---:|
| `memory.cell.A.weight` | 32 × 64 | 2,048 | 0.1448 |
| `memory.cell.B.weight` | 32 × 64 | 2,048 | 0.14383 |
| `memory.cell.G.weight` | 32 × 32 | 1,024 | 0.014414 |
| `memory.cell.H.weight` | 32 × 32 | 1,024 | 0.19183 |
| `memory.cell.L.bias` | 32 | 32 | 2.815 |
| `memory.cell.L.weight` | 32 × 32 | 1,024 | 0.05781 |
| `memory.cell.O_mem.weight` | 128 × 32 | 4,096 | 0.0076305 |
| `memory.cell.O_rel.weight` | 32 × 32 | 1,024 | 0.063746 |
| `memory.cell.P.weight` | 32 × 256 | 8,192 | 0.083408 |
| `memory.cell.W_k.weight` | 16 × 256 | 4,096 | 0.03857 |
| `memory.cell.binding.context.weight` | 32 × 16 | 512 | 0.18095 |
| `memory.cell.binding.controls.bias` | 5 | 5 | 0.012348 |
| `memory.cell.binding.controls.weight` | 5 × 16 | 80 | 0.13415 |
| `memory.cell.binding.factors.context.weight` | 32 × 32 | 1,024 | 0.10113 |
| `memory.cell.binding.factors.metric.weight` | 32 × 64 | 2,048 | 0.072613 |
| `memory.cell.binding.factors.stimulus.weight` | 32 × 64 | 2,048 | 0.07067 |
| `memory.cell.binding.factors.threshold` | 2 | 2 | 0 |
| `memory.cell.binding.pool.weight` | 1 × 32 | 32 | 0.10044 |
| `memory.cell.binding.record.weight` | 16 × 32 | 512 | 0.09749 |
| `memory.cell.binding.request.weight` | 16 × 32 | 512 | 0.10411 |
| `memory.cell.binding.roles.weight` | 32 × 32 | 1,024 | 0.099375 |
| `memory.cell.binding.selector.goal.weight` | 32 × 32 | 1,024 | 0.17591 |
| `memory.cell.binding.selector.state.weight` | 32 × 32 | 1,024 | 0.1059 |
| `memory.cell.binding.strength` | scalar | 1 | 0 |
| `memory.cell.binding.transform.weight` | 32 × 32 | 1,024 | 0.12292 |
| `memory.cell.binding.walk.request.weight` | 32 × 32 | 1,024 | 0.17503 |
| `memory.cell.binding.walk.salience.weight` | 1 × 64 | 64 | 0.074596 |
| `memory.cell.binding.walk.term.weight` | 32 × 64 | 2,048 | 0.07319 |
| `memory.cell.binding.write.weight` | 48 × 32 | 1,536 | 0.10098 |
| `memory.cell.norm.weight` | 64 | 64 | 1.01 |
| `memory.cell.query_adapter.weight` | 16 × 16 | 256 | 0.24433 |
| `memory.core.canon_a.weight` | 256 × 1 × 4 | 1,024 | 0.021185 |
| `memory.core.canon_c.weight` | 256 × 1 × 4 | 1,024 | 0.021661 |
| `memory.core.k_norm.weight` | 64 | 64 | 1.007 |
| `memory.core.lora_a.w_down` | 8 × 256 | 2,048 | 0.045939 |
| `memory.core.lora_a.w_gate` | 8 × 256 | 2,048 | 0.046893 |
| `memory.core.lora_a.w_up` | 8 × 256 | 2,048 | 0.045985 |
| `memory.core.lora_a.wk` | 8 × 256 | 2,048 | 0.046765 |
| `memory.core.lora_a.wo` | 8 × 256 | 2,048 | 0.059741 |
| `memory.core.lora_a.wq` | 8 × 256 | 2,048 | 0.04436 |
| `memory.core.lora_a.wv` | 8 × 256 | 2,048 | 0.042683 |
| `memory.core.lora_b.w_down` | 256 × 8 | 2,048 | 0.029395 |
| `memory.core.lora_b.w_gate` | 256 × 8 | 2,048 | 0.022289 |
| `memory.core.lora_b.w_up` | 256 × 8 | 2,048 | 0.023514 |
| `memory.core.lora_b.wk` | 128 × 8 | 1,024 | 0.026142 |
| `memory.core.lora_b.wo` | 256 × 8 | 2,048 | 0.041255 |
| `memory.core.lora_b.wq` | 256 × 8 | 2,048 | 0.02495 |
| `memory.core.lora_b.wv` | 64 × 8 | 512 | 0.016295 |
| `memory.core.n1.weight` | 256 | 256 | 1 |
| `memory.core.n2.weight` | 256 | 256 | 1.0092 |
| `memory.core.q_norm.weight` | 64 | 64 | 1.0069 |
| `memory.core.read_update.evidence.weight` | 32 × 256 | 8,192 | 0.037846 |
| `memory.core.read_update.history.weight` | 32 × 32 | 1,024 | 0.10204 |
| `memory.core.read_update.out.weight` | 256 × 32 | 8,192 | 0.016291 |
| `memory.core.read_update.query.weight` | 32 × 256 | 8,192 | 0.0378 |
| `memory.core.rel_sym_bank` | 1 × 32 × 64 | 2,048 | 0.13065 |
| `memory.core.scn.context.weight` | 16 × 256 | 4,096 | 0.044549 |
| `memory.core.scn.gate.bias` | 448 | 448 | 0.99767 |
| `memory.core.scn.gate.weight` | 448 × 16 | 7,168 | 0.14425 |
| `memory.core.scn.joint.weight` | 16 × 78 | 1,248 | 0.071694 |
| `memory.core.scn.out.weight` | 256 × 16 | 4,096 | 0.028056 |
| `memory.core.scn.strength` | 448 | 448 | 0.97098 |
| `memory.core.w_attn_gate.weight` | 4 × 256 | 1,024 | 0.06695 |
| `memory.core.w_ctx_gate.weight` | 8 × 256 | 2,048 | 0.027643 |
| `memory.core.w_down.weight` | 256 × 256 | 65,536 | 0.034241 |
| `memory.core.w_gate.weight` | 256 × 256 | 65,536 | 0.062673 |
| `memory.core.w_rel_sym.weight` | 32 × 256 | 8,192 | 0.066261 |
| `memory.core.w_up.weight` | 256 × 256 | 65,536 | 0.063012 |
| `memory.core.wk.weight` | 128 × 256 | 32,768 | 0.064619 |
| `memory.core.wo.weight` | 256 × 256 | 65,536 | 0.033528 |
| `memory.core.wq.weight` | 256 × 256 | 65,536 | 0.062809 |
| `memory.core.wv.weight` | 64 × 256 | 16,384 | 0.064103 |
| `memory.depth_norm.weight` | 256 | 256 | 1.026 |
| `memory.exit_gate` | 8 × 256 | 2,048 | 0.99547 |
| `memory.g_alpha` | 1 | 1 | 0.0044953 |
| `memory.g_tau` | scalar | 1 | 0.38546 |
| `memory.k_null` | 2 × 64 | 128 | 0.13095 |
| `memory.loop_embedding` | 8 × 256 | 2,048 | 0.01623 |
| `memory.loop_norm.weight` | 256 | 256 | 0.98668 |
| `memory.mem_seg_emb` | 256 | 256 | 0.014048 |
| `memory.null_mem_bias` | scalar | 1 | 1.4908 |
| `memory.pointer.k_end.weight` | 16 × 256 | 4,096 | 0.038195 |
| `memory.pointer.k_start.weight` | 16 × 256 | 4,096 | 0.037659 |
| `memory.pointer.path_gate.bias` | 1 | 1 | 0.044739 |
| `memory.pointer.path_gate.weight` | 1 × 256 | 256 | 0.037843 |
| `memory.pointer.q_end.weight` | 16 × 256 | 4,096 | 0.036326 |
| `memory.pointer.q_start.weight` | 16 × 256 | 4,096 | 0.037701 |
| `memory.pointer.router.bias` | 3 | 3 | 1.1689 |
| `memory.pointer.router.weight` | 3 × 256 | 768 | 0.022618 |
| `memory.w_depth_q` | 7 × 256 | 1,792 | 0.024628 |
| `memory.w_k_mem.weight` | 128 × 256 | 32,768 | 0.062371 |
| `memory.w_q_mem.weight` | 128 × 256 | 32,768 | 0.062339 |
| `memory.wm_refiner.norm_attn.weight` | 64 | 64 | 0.99988 |
| `memory.wm_refiner.norm_ff.weight` | 64 | 64 | 0.99918 |
| `memory.wm_refiner.norm_in.weight` | 256 | 256 | 0.99589 |
| `memory.wm_refiner.norm_out.weight` | 64 | 64 | 1.0139 |
| `memory.wm_refiner.tok_key_gate` | scalar | 1 | 4.0056 |
| `memory.wm_refiner.w_down.weight` | 64 × 256 | 16,384 | 0.061706 |
| `memory.wm_refiner.w_ff1.weight` | 96 × 64 | 6,144 | 0.1219 |
| `memory.wm_refiner.w_ff2.weight` | 64 × 96 | 6,144 | 0.10221 |
| `memory.wm_refiner.w_q_ctx.weight` | 64 × 256 | 16,384 | 0.062787 |
| `memory.wm_refiner.w_up.weight` | 256 × 64 | 16,384 | 0.012612 |
| `memory.wm_refiner.wk.weight` | 64 × 64 | 4,096 | 0.12398 |
| `memory.wm_refiner.wo.weight` | 64 × 64 | 4,096 | 0.12322 |
| `memory.wm_refiner.wq.weight` | 64 × 64 | 4,096 | 0.12699 |
| `memory.wm_refiner.wv.weight` | 64 × 64 | 4,096 | 0.12692 |
