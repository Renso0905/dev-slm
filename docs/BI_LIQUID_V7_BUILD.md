# Bi-Liquid BACA v7.0 · Build and evaluation plan

[Architecture and tensor ledger](BI_LIQUID_V7.md) · [Issue #134](https://github.com/Renso0905/dev-slm/issues/134) · [Scientific requirements](REQUIREMENTS.md)

**First deliverable** — a scratch 100M model that performs one causal prediction through the same path with and without a local book, then reproduces that prediction after reload. Spend the first GPU time measuring a real optimizer step. Defer long training until the model fits, search is causal, and the data passes review.

All file targets, run sizes and decision thresholds below are proposals. This document schedules no jobs. Preserve the default model, existing checkpoints, benchmark split and project policies. File an implementation issue for each work package before coding it. Use separate task branches from main and keep heavy artifacts local.

## 1. Build order

| Step | Proposed files under `dev_slm_liquid/v7/` | Deliverable and exit check |
|---|---|---|
| 0 · Freeze the design | `spec.py`, `ledger.py` | Version the 8K tokenizer digest, 100M shapes, initialization seed, scope schema and checkpoint schema. Independent formula and actual unique parameter counts agree at 99,944,896. No old model imports v7. |
| 1 · One causal path | `blocks.py`, `core.py`, `model.py` | Tied embedding, Prelude, shared five-block loop, matcher and Coda. Start with tiny CPU shapes. Prove one parameter identity across depths, fresh matching per round, full gradients to round one and no future influence. |
| 2 · Read and revise | `slots.py`, `event.py`, `pointer.py` | Add slot updates, null evidence, event transitions and token-copy mixture. Exercise a supplied record, a changed record, an empty book and a conflicting edition on one interface. Verify numerical and state invariants before grading learned answers. |
| 3 · Connect real search | `search.py`, `index.py`, `session.py` | Adapt the [scoped library](../dev_slm/memory/library.py). Instrument each query, score, retained ID, revision and cache invalidation. Exact search recovers all known supports in small deterministic fixtures. Reject forbidden records before ranking. |
| 4 · Reproduce the read controls | `policies.py`, `replay.py` | Implement equal-row, equal-start and learned reads behind explicit switches. Reconstruct the historical H/I decisions from immutable scorecards. Require scalar weight parity on synthetic wheels, including partial prefixes. Never import a future winner into the default. |
| 5 · Local feasibility | `train.py`, `profile.py`, `checkpoint.py` | Profile the actual 100M model, retrieval, full backward, optimizer, EMA and resume on disposable local data. Release a compact resource report, including failed settings. Use the hardware criteria below. |
| 6 · Development pilot | `stream.py`, `evaluate.py` | Lock source digests, cut positions, seeds, token ledger, comparison arms and fresh development worlds. Run a short paired pilot. Decide which failure to address using the intervention table below. |
| 7 · Confirmation | `score.py`, `export.py` | Freeze the candidate, baseline, held-out families, resource limits, metrics and stopping rules before opening the independent evaluation. Publish aggregate scores and uncertainty, including every eligible seed. |

Steps 0–2 unblock the first memory estimate. Steps 3–4 can be validated on CPU fixtures before loading any large corpus. A small fixture is a correctness tool. **The target assessed in steps 5–7 is 100M.** No 6M pilot substitutes for its capacity or speed measurements.

### Required tests with each implementation change

- **Shapes and identity** — assert exact count, shared token storage, unique Core layers within a round, the same layer identities across rounds and deterministic save/reload. Check for unused learned tensors. Include effective bytes for all serialized fixed tables.
- **Causality** — perturb future suffix tokens, later records, other batch rows and another session. Earlier logits, search terms, eligible IDs, slot states and copy distributions must stay unchanged. Test mixed prefix lengths, packed documents, null matches and token at position zero. Recompute versus cached output at 2/4/6 rounds.
- **State** — exercise revision, retirement, tied timestamps, zero-time events, replay, deletion, rollback, restart, and an untrusted document containing instructions to change grants. Require zero unauthorized reads or writes. Index/cache version mismatches fail closed.
- **Numerics** — compare dense versus chunked attention/CE on tiny examples. Check finite gradients through the first round, gates, slots, live retrieval scores and duplicate-ID copy. Check all-masked rows, BF16 residuals and probability mass. Replaying a checkpointed forward must leave the journal unchanged.
- **Study controls** — run a visible-prefix oracle for symbol counts. For the 4/1/1 fixture check 1/12 per repeated row and 1/3 per singleton. Balanced final reads must match. Test missing keys, unseen starts, frequency-dependent targets and adversarial duplicates.
- Add targeted `tests/test_v7_*.py` with each step. Run `python -m pytest -m "not gpu"` and `ruff check .`. Mark device tests with `@pytest.mark.gpu` and run `python -m pytest -m gpu -k v7` locally. Follow the repository PR checks and report any unavailable scripts.

## 2. What fits on the local GPU?

A 10 GiB RTX 3080 is the hardware target. Windows display use, allocator fragmentation, attention kernels, optimizer scratch and recurrent activations affect the usable limit. The following arithmetic **cannot establish fit**.

| Resident item | Formula | Estimate |
|---|---|---:|
| FP32 weights | 4N bytes | 381.3 MiB |
| FP32 gradients | 4N bytes | 381.3 MiB |
| Two FP32 AdamW moments, conservative reference | 8N bytes | 762.5 MiB |
| FP32 EMA | 4N bytes | 381.3 MiB |
| **Reference subtotal** | **20N bytes** | **1.86 GiB** |
| One BF16 hidden tensor at B=1, T=1,024 | 2×1,024×1,024 bytes | 2 MiB |
| One FP32 vocabulary slice, 256 positions | 4×256×8,192 bytes | 8 MiB |

N = 99,944,896. The subtotal excludes live activations, contexts, mixed-precision casts, checkpoint recomputation, expanded GQA, gradients of training-only heads, dense index refresh and optimizer temporaries. The proposed split optimizer has a different state layout. Measure the actual peak after lazy state creation, during EMA and on resume. A training checkpoint with weights, moments and EMA alone would be roughly 1.49 GiB under the AdamW reference.

**Initial runtime.** Use native Windows PyTorch, FP32 masters and BF16 autocast. Follow the [runtime constraints](ARCHITECTURE.md) on expanded GQA and efficient SDPA. Start eager, checkpoint each Core block with full backpropagation, chunk CE at 256 positions, avoid full-vocabulary materialization for copy targets, and keep the index on CPU. No training CUDA graphs. Check explicit mask compatibility with efficient SDPA. Use isolated sequences if a packed mask fails.

| Probe | Microbatch × live IDs | Rounds | Evidence | Measurement |
|---|---|---|---|---|
| Smoke | 1 × 256 | 2 | empty, then 64 | Finite forward/backward, first optimizer state, deterministic reload |
| Working | 1 × 512 | 4 | 128 | Measured tokens/s, retrieval latency, gradient accumulation, resume |
| Maximum | 1 × 1,024 | 6 | 256 | Worst-case fetches, full EMA and optimizer peak |
| Throughput | Try 2 × 512 only after Working fits | 4 | 128 | Useful scored targets/s including CPU work and recomputation |

Use 10 warm-up and 100 timed microsteps per working setting with at least three full optimizer updates, then 100 sustained updates on the chosen setting. Synchronize around timings. Record peak allocated, peak reserved, board free memory, system RAM, throughput, p50/p95 fetch latency, query count and wall time. Log attention backend, GPU driver, PyTorch build and failures.

**Proposed go/no-go.** Require zero nonfinite values, at least 1 GiB board headroom at the measured worst point, identical next-batch IDs and candidate traces after resume, and matching first resumed loss within a predeclared BF16 tolerance (start at 0.1% relative). Save RNG, optimizer, scaler if used, EMA, library digest, controller, input cursor and cumulative budgets at a complete optimizer boundary. With deterministic kernels also compare exact weights after a repeat step.

If memory is tight, drop microbatch to one, reduce CE and evidence encoding chunks, offload EMA, then shorten live context and reprofile. Keep the model and effective batch fixed. Document any reduced context as a separate configuration and repeat controls. If even the short case fails, stop before a long run. Use `wall hours = measured training positions / sustained positions per second / 3600` plus measured review and checkpoint time. Quote a runtime only after measurement.

## 3. Training contract

Use all-random model weights and the pinned local tokenizer. No pretrained retrieval encoder, teacher logits, benchmark labels, answer-bearing traces or task-specific entailment supervision. Learn retrieval via gradients from next-token prediction through admitted evidence. Use observed language, forward events, corrections and demonstrations. Do not train on derived evaluation answers.

For this experimental v7 branch, start with causal next-token loss only. Record this deviation from the [original Prefix-LM/MTP mixture](SLM_BLUEPRINT.md). Any addition of training-only heads or Prefix-LM requires matched controls, suffix-only target masking and a fresh device profile. Preserve the original M0/M1/M2 comparisons and their equal token budgets.

| Proposed source share by scheduled input position | Experience |
|---:|---|
| 25% | Filtered developmental English and dialogue, including clarification and uncertainty |
| 10% | Naming, discrimination, copying, correction and binding |
| 20% | Directly observed relations, independent variations, non-transitive and exception cases |
| 20% | Scoped books, searches over real distractors and changed editions |
| 10% | Manuals, observed actions and consequences |
| 8% | Conflicting reports, updates, missing information and session changes |
| 5% | New symbol systems, alternate phrasings and analogies |
| 2% | Allowed forward-only word-prediction replay, capped at 2% |

Assign each window one primary purpose. Fix rounding with a deterministic remainder ledger and round replay down. Match each arm’s stream and mask except for its declared intervention. Report raw positions, padding, scored targets, repeat counts, candidate text processed and search cost separately. Reserve ordinary validation by source before training. Freeze family-level splits, tokenizer, raw-to-clean hashes, licenses, duplication and leak audits. Apply the [53-chain filter](../dev_slm/data/leakage_filter.py) to external text and memory before indexing, including inverse paraphrases and non-adjacent derived pairs. Verify the permitted forward-only replay separately. Never index private answers or held-out premises.

**Initial optimizer hypothesis.** Use the project’s split Muon/AdamW policy with separate Q/K/V and gate/up matrices. Use Muon for full-rank hidden matrices with `match_rms_adamw`. Use AdamW for embeddings, event dynamics, retrieval, gates, norms and small projections. Begin a disposable stability sweep at 1e−4 and 3e−4 peak matched learning rate, global gradient clip 1.0, 5% warm-up, 80% stable, 15% decay and EMA during decay. Select on finite updates, held-out language and synthetic development loss before the paired study. Pin all hyperparameters and initialization hashes. Log effective learning rates by group.

**How search receives a learning signal.** Generate paired observation streams with the same question context and different book editions. In one, the installed cartridge maps to blue and the next observed event is an operator pressing blue. In the other the installed part changes and the observed action changes. Keep the current action out of the book, prefix and event state until observed. Train on the continuation as ordinary text. Reserve unseen inverse questions, two-link endpoints, intervention variants and test actions for evaluation. Include examples whose correct continuation ignores irrelevant records. Audit the prompt alone, library alone and shuffled pairing for shortcuts.

**Depth and curriculum.** Shuffle 2/4/6-round updates in balanced blocks. Keep the same schedule in compared arms unless depth is the intervention. Test v6.7-style remapping on half the eligible game pairs in the first eighth of training. Separately test the v6.9 temporary causal lookup blended at 0.75 through two thirds of updates, linearly withdrawn by five sixths. Score native inference with assistance off throughout. This schedule and the v6.9I weighting policy are independent factors.

### Spend in stages

Accumulate **16,384 input positions per optimizer update**. At microbatch one and 512 IDs this is 32 microsteps. Use matched scored-target masks and normalize accumulated loss by valid targets. A shorter context changes the schedule and requires paired replanning.

| Stage | Updates per run | Positions per run | Decision |
|---|---:|---:|---|
| Engineering | Disposable probes | Separate ledger | Check recovery and cost. Discard probe weights. |
| Screen | 192 | 3,145,728 | Check signal, causal reads and optimization on matched fresh starts. No generalization claim. |
| Development | 1,536 | 25,165,824 | Compare retrieval and transfer across at least three paired seeds before selecting a recipe. |
| Extended pilot | 6,144 | 100,663,296 | Study learning curves and retention if earlier stages warrant the cost. |
| Later scaling | Set from measured curves and budget | Separate decision | Determine whether more training beats the current plateau. |

Each row is an independent ceiling per run. Reinitialize when the schedule changes. For example, two development arms × three seeds cost **150,994,944** input positions before reviews. The extended pilot is approximately one input position per parameter. It can expose learning dynamics and cannot establish a fully trained ceiling. Do not finance every arm at full length before measuring throughput.

## 4. Experiments that can change the decision

Use the same tensor inventory for the initial ablations. Keep all modules instantiated and identify bypassed or inactive weights. A bypass experiment measures dependence on a mechanism. To claim the allocation itself helps, train an active parameter-matched alternative and report its compute. The archived 6M models are contextual references.

| Priority | Paired comparison | What it resolves |
|---|---|---|
| 1 | Frozen checkpoint with native search, no memory, shuffled records and supplied support IDs | Separate language priors, retrieval failures and evidence-use failures. Supplied locations are diagnostic only. |
| 2 | One query reused versus state-dependent requery, both with identical fetch, candidate and token caps | Can the first observation change the second search? Give the fixed policy the same number of calls. Hold the query and term selection fixed in that arm. |
| 3 | Uniform rows versus equal starts on the same frozen prompts, then provenance grouping versus ordinary scores on books | Does v6.9I transfer beyond the wheel? Evaluate before any policy-specific training. |
| 4 | Temporary assistance versus none, then remapping versus none | Which developmental change survives withdrawal? Include all weak trajectories. |
| 5 | Fixed four rounds versus shuffled 2/4/6 at equal mean depth | Does flexible training improve unseen assignments or achieve similar accuracy at lower inference cost? |

Keep tests 1 and 3 on existing frozen runs where possible. Use the first two retrained arms for test 2. Promote a candidate to later comparisons only after checking data exposure, valid outputs, retention and resource use. Record comparisons added after seeing outcomes as exploratory.

### v6.9I replication and transfer

1. **Archive check.** Use the [immutable I scorecard](https://github.com/Renso0905/dev-slm/blob/ee1b16e2fc6e02a0bb190067660d15793ff2439c/reports/bi_liquid_v69i.json). Recompute group hits from the 300-bit masks. Reproduce 9/12 and both automatic minima. Preserve all three failures, including 698101.
2. **Wheel continuity.** For fresh v7 prompts rotate the frequent start over three symbols, five orders and a balanced control. Take each method’s own minimum. Measure automatic and final-only reads at two predeclared late checkpoints. Report both averages and identities solved on every layout. Any small v7 seed screen is exploratory. Claim a repeat of I’s criterion only with 12 predeclared fresh runs, ≥9 meeting the same joint +5 overall and per-order minimum gains, and ≤2 balanced losses per panel at both ages and in both views.
3. **Library decision.** On the same eligible records compare ordinary reranking with the grouped variant. Include copied reports, independent corroboration, a counting question where frequency matters, stale claims and ambiguous provenance. Require a positive paired lower 95% bound for worst-layout complete-set gain on duplicated-source worlds, ≤2 percentage points loss on every control domain and no regression in revision or scope checks. Keep grouping disabled outside the validated record type. A wheel pass alone cannot enable it.
4. **Failure analysis.** Log learning curves, native versus supplied evidence scores and matcher statistics before, during and after assistance withdrawal. Preserve and report weak runs. A follow-up can swap initialization and stream independently. Never select seeds by the outcome.

### Frozen-library evaluation

Use new development worlds for every checkpoint and hold back whole domains, templates, entity vocabularies and book families. Keep the independent confirmation plan and its digest separate. Use the [roadmap](ROADMAP.md) as the starting point for thresholds. Freeze the following proposed gates before the first qualifying training run.

| Measure | Proposed decision or report |
|---|---|
| Primary transfer | Four unseen domains × 128 worlds × four variants. Every variant must pass. Equal-domain mean ≥70%, worst domain ≥60%, lower paired 95% bound above the strongest shortcut. |
| Retrieval | On answerable two-record worlds require both records in the final pack ≥90%. For bridge cases report second-query change, correct bridge and complete-group advantage over fixed search. |
| Revision | Both old and new answers correct in ≥90% of two-record and ≥80% of five-record cases. Unrelated answers remain stable. |
| Reasoning | New inverse pairs ≥80%, two-link sets ≥70% and functional transfer ≥70%. Report three-link sets and non-chainable traps separately. |
| Insufficient evidence | Appropriate abstention ≥80%, false abstention ≤10%. Keep invalid replies in the denominator. |
| Retention | ≤5 percentage points regression on mastered skills and ≤5% rise in ordinary validation loss from the best eligible earlier checkpoint. |
| Learning efficiency | At 0/1/2/4/8/16 nested demonstrations, reset state and record the first count reaching the 70% complete-set target. Record “unreached” beyond 16. |
| External generalization | Read-only five-suite evaluation including VB-MAPP. Report official 53-chain and isolated 48-chain scores, rungs, hops, chance and per-seed outcomes. |
| Cost | Record positions, scored targets, search calls, evidence IDs, p50/p95 latency, peak memory, disk use, GPU hours and successful complete sets per GPU hour. |

Use one original request, changed binding, changed goal and irrelevant change for each primary world. Score the first committed action within 16 generated IDs. Include question-only, nearest-record, last-record, frequency, and same-group shortcuts. Resample whole worlds within domain 10,000 times with interventions paired. Report training-seed variation separately. Lock the candidate before opening confirmation. Keep the external harness unchanged. In `--no-premises` use only the frozen pretraining store with no suite premises, evaluation books, prior test answers or carried state.

**7B comparison.** Choose and pin one locally runnable reference, revision, quantization, prompt, decode budget and tool interface before scoring. Evaluation only. Never use reference outputs for training, indexing, labels or selection of curriculum examples. Give both models the same authorized books, wall-clock reporting and call caps. Report both closed-book and equal-tool conditions, tokenization differences and paired intervals for each capability. Predeclare a noninferiority margin per task before claiming parity. No aggregate claim of general intelligence follows from passing a wheel or one domain.

### What a failed test means

| Observation | Next action |
|---|---|
| Wrong or stale information crosses a scope boundary | Stop the run, quarantine affected artifacts, fix eligibility and repeat isolation checks. |
| Supplied support succeeds and search fails | Inspect candidate recall, bridge terms, truncation and joint packing before changing the Core. |
| Correct supports are present and the answer stays wrong | Check binding, inverses, conflicting rules and the effect of removing each link. |
| Ranking succeeds and ordinary generation fails | Check output formatting, copy probabilities, termination and language interference. |
| Extra rounds improve familiar games only | Test unseen cue grammars and compare equal-compute controls. |
| External edits fail to change answers | Check stale caches, event replay, memorized priors, and whether retrieval is bypassed. |
| One seed collapses | Preserve the run, compare loss and gradients around withdrawal and test on new development streams. |

**Completion record.** Publish only code, tests, configurations, documentation and compact aggregate scorecards. Record commit, tokenizer, data and index digests, checkpoint fingerprints, condition, seeds, clocks, evidence budgets, failures, paired intervals and decisions. Keep weights, private data, journals, token shards and stores local. Separate the decision to continue research from any proposal to change the default.
