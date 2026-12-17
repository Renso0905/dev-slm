# Unified 2M developmental training system

**Implementation handoff for a new coding chat | 17 December 2026 | Phases 1-4**

## Instructions for the receiving chat

Build the four components below in the existing dev-slm repository. Implement, test, document and demonstrate them together. This document is the build specification. Read the current repository instructions and verify the baseline before editing.

1. An adaptive controller that chooses what the learner experiences next.
2. A training pipeline that combines language, generated worlds and external memory.
3. A local, read-only dashboard showing learning, evidence use, cost and failures.
4. A reproducible readiness audit and recovery rehearsal that require no training run.

**Stop after Phase 4. Do not start Phase 5.** Do not run a pilot, train or adapt any real checkpoint, take an optimizer step on project weights, generate sealed confirmation worlds, consume a confirmation plan or run the external benchmark. No automatic launch on a passing audit. Use metadata simulations, synthetic fixtures, frozen inference and, where needed, gradient checks on disposable test tensors. Existing isolated unit tests may use their own throwaway fixtures. Preserve the original checkpoint byte for byte.

Keep one architecture, one initialization and one future training trajectory. Do not create competing model variants. Do not add a learned search model, online retrieval, a teacher, external weights or reinforcement learning. No change to the scientific rules or the evaluation harness is authorized.

## 1. Locate the correct code before building

- Repository [Renso0905/dev-slm](https://github.com/Renso0905/dev-slm). Local checkout `G:\dev-slm`, native Windows, PowerShell, Python via `.venv\Scripts\python.exe`, one RTX 3080 with 10 GB.
- **Required code baseline** [aff78b4173feba1dae7b1c582c1ee460b793eb31](https://github.com/Renso0905/dev-slm/commit/aff78b4173feba1dae7b1c582c1ee460b793eb31), branch `task/40-development-systems`, [PR #41](https://github.com/Renso0905/dev-slm/pull/41). It includes the unified model from [PR #37](https://github.com/Renso0905/dev-slm/pull/37).
- **Research design** [full curriculum at 9dec06c](https://github.com/Renso0905/dev-slm/blob/9dec06c1e094493b0fc66d7ab2ec113c5f057ff1/docs/UNIFIED_2M_CURRICULUM.md), [PR #39](https://github.com/Renso0905/dev-slm/pull/39). It lives on a separate docs branch. Read it with `git show 9dec06c:docs/UNIFIED_2M_CURRICULUM.md` if available. This handoff contains the essential requirements.
- At handoff, `origin/main` was `a57c786` and lacked the implementation. Check current refs and actual files. If the PR has since been squash-merged, verify equivalent APIs even if the old SHA is outside the history.
- Follow `AGENTS.md`, read `docs/REQUIREMENTS.md` and `docs/ARCHITECTURE.md` first, then `docs/UNIFIED_2M.md` and `docs/DEVELOPMENT_SYSTEMS.md`. The older v1.2 design describes earlier tiers. Preserve its scientific protections. Use the implemented unified tier for dimensions and behavior.
- Find or create a GitHub issue for this integration work. Start the required `task/<issue>-<short-name>` branch from current main. If main still lacks #41, bring its prerequisite commits onto the task branch following project workflow and isolate the new diff. Do not merge, approve or modify prior PRs. Preserve local changes including the untracked `docs/MODEL_BLUEPRINT.md` if present.
- Keep `G:\entailment-lab` read-only. Keep data, shards, checkpoints, catalogs, logs and private traces untracked. An isolated checkout can point explicitly to the original local data roots. Never assume ignored artifacts exist in a new checkout.

### Read-only starting checks

```powershell
Set-Location G:\dev-slm
git status --short --branch
git log -3 --oneline
git branch -a --contains aff78b4
Get-FileHash checkpoints/unified_2m/initial.pt, shards/dev500m_v3_v8k/tokenizer.json
Get-ChildItem dev_slm/train, dev_slm/ui
```

### Local baseline identities

| Asset | Expected identity |
| --- | --- |
| Model | `M3-2M-UNIFIED`, random seed 1701, zero training positions, 1,968,936 inference parameters, 2,083,624 total |
| Initial checkpoint | `checkpoints/unified_2m/initial.pt` |
| Checkpoint file SHA-256 | `218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883` |
| Named tensor SHA-256 | `ee126b3fb3e63504194f5da51b38b2b08ff06ba70b23728b70e6acd28850619b` |
| Tokenizer | `shards/dev500m_v3_v8k/tokenizer.json`, 8,192 IDs, four registers 3-6, EOS 1, pad 2, newline 272 |
| Tokenizer SHA-256 | `e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c` |
| Reference catalog | `stores/reference_v8k.sqlite`, 519,540 indexed origins, 507,274 distinct ID sequences, 4,748 pinned rows excluded |

File and tensor digests measure different things. Use the existing fingerprint convention. On mismatch, block real-run readiness and explain the difference. Continue building and testing independent parts with fixtures. Do not silently regenerate or replace assets.

## 2. Research objective and existing capabilities

The hypothesis is that language and relational learning together can improve how quickly a small model acquires and applies unfamiliar information. Teach reusable operations in the weights. Keep particular facts, events and procedures available in versioned external books. Accept that some facts may be memorized. Measure reliance on evidence by changing the book with weights frozen.

Relational Frame Theory motivates three separate outcomes. **Mutual entailment** derives the corresponding inverse. **Combinatorial entailment** joins relations where the frame permits it. **Transformation of stimulus functions** changes an action toward a related stimulus without directly practicing that action on it. Vary both the cue specifying the relation and the cue specifying which function matters. These are computational behavioral probes. A single run cannot establish general intelligence or isolate a curriculum's causal effect.

| Reuse this existing code | Current boundary to address |
| --- | --- |
| `dev_slm/model/recursive.py`, `layers.py` and `pointer.py` | Shared recursive Core, working memory, pairwise cooperation, additive read steering, full Prelude convolutions and generation/token/span copying already exist. Preserve parameter counts and checkpoint compatibility. |
| `dev_slm/memory/library.py`, `catalog.py` and `batcher.py` | Scoped SQLite FTS5 retrieval, deduplication, version checks and original-token packing exist. The trainer's legacy store path uses a different interface. |
| `dev_slm/data/worlds.py` | `WorldGenerator`, `Book`, `Experience` and `training_stream` provide deterministic examples. `Experience.as_batch` currently handles one isolated prefix-LM example of at most 128 positions. The preview is round-robin. |
| `dev_slm/eval/library_reader.py`, `world_probes.py`, `generalization.py`, `transfer_metrics.py` | Frozen reader, private answer keys, matched interventions and scorecards exist. Add a compact development-only interface for controller reviews. |
| `dev_slm/train/trainer.py` and `optim.py` | Reuse existing model factory, losses, optimizer, schedule, EMA and recovery code. Current three-phase shard selection and random memory activation do not implement this curriculum. |
| `dev_slm/ui/server.py` and `index.html` | Extend the existing local workbench. Preserve generation, search and older runs. |

At handoff, a **generator audit** covered 512 development worlds and 2,048 decisions. All required records were retrievable and none of five tested shortcuts solved a complete set. That audit never scored the model. Separately, the untrained model completed zero of four primary sets during a 324-trial pipeline check. These are execution baselines only. Local examples are in `runs/development40/`.

## 3. Phase 1 — Adaptive curriculum controller

### 3.1 Choose evidence of mastery

Maintain state per skill and difficulty, with breakdowns by domain, relation frame, label length, phrasing, evidence channel, distractor count and hop depth. Record complete-set successes and denominators, uncertainty, previous scores, retention baseline, review IDs, streaks, exposure totals and promotion history. A missing result is unknown. Never count it as a failure or a pass.

| Level | Practice | Minimum probe behavior to implement or reuse |
| --- | --- | --- |
| 0 | Symbol reproduction | Exact novel names of 1-12 tokenizer IDs, delayed and confusable strings |
| 1 | Identity and discrimination | Select the right property across swaps, first with two records then five |
| 2 | Bidirectional naming | Name to object and object to name after limited exposure |
| 3 | Observable relations | Compare counts, order or positions and reverse the direction |
| 4 | Arbitrary conventions | Follow a changed local rule when surface appearance is misleading |
| 5 | Mutual entailment | Complete inverse pairs across rank, time and space |
| 6 | Composition | Two-link then three-link sets, broken bridges, forks and insufficient evidence |
| 7 | Transformation of functions | Direct action, untrained paired and reversed actions, payoff reversal and stability |
| 8 | Contextual control | Change goals independently of relations, and relations independently of goals |
| 9 | Relational networks | Competing bridges, aliases, corrections, equivalence cycles and delayed retrieval |
| 10 | Analogy | Map roles across different sets of objects and descriptions |
| 11 | Perspective and abstraction | Speaker, time and location shifts, category inheritance and knowledge access |
| 12 | Independent acquisition | New operations from 0, 1, 2, 4, 8, 16 nested demonstrations, then unseen combinations |

Use a dependency graph. For example, 0 supports 1 and 2, 1-3 support 4, 4 supports 5, 5 supports 6 and 7, 6-8 support networks, and later skills draw from several prerequisites. Keep a small amount of harder exploration. Do not lock language development behind a single failing skill.

### 3.2 Review and adapt

- Every 100 completed updates run a rotating review of selected skills. At the five phase boundaries run the broader development battery. Combine events at coincident updates and count each review once. Use the deterministic review seed and snapshot identity. Never resample to obtain a pass.
- For a promotion decision require at least 64 fresh independent world families for the skill, with at least 64 complete sets for each required name and phrasing condition. Different variants of a family can fill these two conditions but do not increase its independent count. Use new families at the next review. Flag underpowered observations as provisional.
- Promote one difficulty increment after two consecutive eligible reviews with at least 80% complete novel-name sets, at least 70% complete unseen-phrasing sets, and at most a five-percentage-point decline on previously mastered skills. Set each retention baseline at promotion using a separate retention probe and keep it versioned. Two eligible misses trigger prerequisite practice. Never erase historical mastery. Log why a transition occurred.
- When an early skill has no existing matched probe, add one in the development partition. Keep all official benchmarks and sealed tests outside the controller. Adapt from aggregated statistics only. Never expose answer text, expected actions, hidden graph edges or solver paths to training.
- Within adaptive synthetic allocations, target 40% emerging, 25% maintenance, 20% transfer to unfamiliar contexts, 10% difficult combinations and 5% stretch. Redistribute empty buckets to prerequisites and log the amount. If a quota conflicts with current mastery, simplify the worlds in that quota.
- Provide deterministic functions equivalent to `plan_update(state, budget)`, `apply_review(state, summary)` and `restore(snapshot)`. Reject duplicate, stale or out-of-order feedback. Separately seed source choice, worlds, layouts, retrieval, loop depth and evaluation. Derive seeds from stable hashes, independent of worker completion order.

**Worked decision.** With 64 families, 52/64 novel-name sets and 45/64 phrasing sets pass the two accuracy thresholds. A four-point retention loss also passes. The first such review records one pass. A second fresh qualifying review advances one level. A duplicate review changes nothing. A 20-world smoke test cannot promote the skill.

## 4. Phase 2 — Integrate the training pipeline

### 4.1 Exact pilot plan for a future authorized run

Use one-based completed-update numbers in reports. Internally translate to the trainer's zero-based step exactly once. At 32 windows of 1,024 input positions per update, 3,052 updates give **97,664 windows and 100,007,936 positions**. The small excess over 100M is intentional. These figures describe a future run. Simulate the complete schedule now using metadata only.

| Primary source or purpose | Target | Proposed exact windows |
| --- | ---: | ---: |
| Filtered natural English, stories and grammar | 25% | 24,416 |
| Dialogue, instructions and explanations | 10% | 9,767 |
| Naming, discrimination, copying and binding | 10% | 9,766 |
| Observable and arbitrary relations, inverses and networks | 15% | 14,650 |
| Finding and combining external information | 15% | 14,650 |
| Actions, goals and transformation of functions | 10% | 9,766 |
| Unfamiliar conventions and rule systems | 8% | 7,813 |
| Analogy, perspective and abstraction | 5% | 4,883 |
| Permitted forward-only word-prediction replay | 2% | 1,953 |
| **Total** | **100%** | **97,664** |

The proposed integers use largest-remainder rounding with listed order breaking ties. Track outstanding cost by source. Give each window a single primary purpose and additional tags. Allocate by cumulative deficit, respecting remaining feasible slots. Reserve ordinary validation separately before sampling. Keep the 2% replay cap across all sources, including any embedded replay. Never double-count the same material.

| Future updates | End position | Memory opportunity | Enabled windows | Review focus |
| --- | ---: | ---: | ---: | --- |
| 1-305 | 9,994,240 | 20% | 1,952 | Language, identity and copying |
| 306-763 | 25,001,984 | 35% | 5,130 | Names, swaps and direct binding |
| 764-1,526 | 50,003,968 | 50% | 12,208 | Arbitrary relations, inverses and composition |
| 1,527-2,289 | 75,005,952 | 65% | 15,870 | Networks, functions and corrections |
| 2,290-3,052 | 100,007,936 | 70% | 17,091 | New books, changed rules and independent acquisition |

Exactly **52,251 memory-enabled windows** under this rounding, about 53.5%. The 1M review at update 31 (1,015,808 positions) is an early stability check inside the first phase. It does not advance the schedule. Distinguish search allowed, search attempted, nonempty return, full support available, correct use and empty or irrelevant return.

Target 73,248 causal windows and 24,416 prefix-LM windows. Memory availability is an independent axis. It must work for both layouts. A local story can receive memory and a relational episode may use only local observations. Provide feasible local equivalents for examples that require information if memory is off. An intentionally unanswerable example must support an uncertainty response.

### 4.2 Source manifest and leakage safeguards

- Inventory the existing `shards/dev500m_v3_v8k` phases and `shards/dev100m_v3_v8k_stage2`. Their manifests describe mixed corpora. Aggregate source proportions cannot identify individual windows. Never report a mixed window as known pure English, dialogue or replay without evidence.
- Define a versioned manifest with source, purpose, dataset and file hashes, tokenizer digest, document or world family ID, split, offsets, usable positions, replay attribution and filter version. Support per-document indexes, source-specific shards or a reproducible rebuild plan where needed. Return an explicit real-data blocker if provenance is insufficient. Do not silently substitute random samples, download corpora, or overwrite existing shards.
- Split by original document, world family, generator seed group and template family before creating permutations. Audit normalized text, original token IDs, duplicated spans and near matches. Keep generated entities disjoint from held-out benchmark entities. Apply the project's 53-chain filter and spacing rules to authorized data. Never use benchmark questions, derived pairs, inverse answers, suite answer arrays or scored responses as optimization targets.
- Keep the historical catalog in its reference partition. Neither that file nor the SQLite session journal automatically becomes training data. Use scoped synthetic training books and explicitly audited training records. Never admit a development, confirmation, private session or benchmark record into a training pool. Do not read `trials.jsonl` as practice material.
- Persist only safe aggregate metrics in controller inputs. Training learns language, observed events and consequences. The world solver and correctness flags belong to the evaluator. No teacher-forced answer keys disguised as stories.

### 4.3 Close the short-example batching gap

The present `Experience.as_batch` is a useful one-row fixture. Its 128-position ceiling does not supply an efficient 1,024-position training window. Simply appending padding to a 30-token lesson makes the reported 100M budget misleading.

**Preferred design.** Generate several coherent events within one world to fill a window. Keep one active world and one prefix boundary per row. Group compatible prefix lengths when the existing model requires a scalar prefix length. Bucket by layout and ensure all prefix and padding masks are genuine. Leave room for four registers and the lookahead needed by the labels.

If multiple independent worlds share a physical row, prove isolation across self-attention, the four Prelude convolutions, Core and Coda histories, memory and pointer pools, position handling, JEPA targets, multi-token lookahead, EOS and the exact span likelihood. An attention mask alone cannot reset convolution history. Prefer separate rows if complete isolation cannot be demonstrated.

- Convert every source to a common batch contract using `CollatedBatch` and `EpisodicMemoryBatch` where possible. Preserve EOS, pad, register, prefix, next-token and three future-label masks. Loss must ignore padding and prevent targets crossing independent examples.
- Bind 128-position chunks to their own scoped sources. At a causal boundary retrieve from the visible preceding context only. No access to future tokens or the current answer. For prefix-LM the permitted visible prefix is available. Exclude identical source windows and any answer fields. Validate exclusion without using future labels to choose the winning record.
- Preserve original IDs, source identity, offsets, active versions and visibility. Test two worlds with identical local record IDs. Avoid row-ID collisions when batching independently created catalogs. Never let a span bridge two sources, revoked facts, special IDs or a hidden position.
- Respect the 96-ID evidence cap plus null. Use at most four search rounds per bounded query. Keep training retrieval CPU work separate from CUDA forward calls. Reuse read-only indexes or bounded worker-local caches with revision checks. Do not build the entire reference catalog per example.
- Keep the current lexical and linked retrieval policy for this build. Teach evidence use through observed events with competing facts, irrelevant records, empty pools, missing bridges, revisions and changed goals. Track support at the final decision separately from ever retrieved. End-to-end free generation comes before forced ranking.
- Log physical positions, valid positions, scored labels per head, unique source IDs, duplicates, padding and elapsed time. Report both input positions and scored targets per second. Proposed efficiency warning if more than 15% of a representative batch is padding. No unreported padding inflation.

### 4.4 Model and optimizer contract

| Mechanism | Future setting |
| --- | --- |
| Batch | 8 windows x 4 accumulation microbatches. Allow 4 x 8 if measured memory requires it. Keep 32 windows per update. |
| Precision | FP32 model and optimizer states, BF16 CUDA autocast, eager execution, checkpointed loops and loss slices |
| Depth | Uniform integer 2-8 per training update. Primary evaluation at 8. Development cost checks at 4 and 12. |
| Optimizer | Current NorMuon plus cautious AdamW. Peak base LR 0.001, eligible weight decay 0.1, global gradient clip 1.0 |
| WSD | First 153 updates warm up, next 2,289 stable, last 610 cosine decay toward 5% of peak. Use the existing cooldown EMA with decay 0.995. |
| Objective | Unified exact sequence likelihood over generate, token-copy and span-copy actions. MTP 0.20 total, midpoint deep supervision 0.30 for eligible depths, JEPA 0.02 and InfoNCE 0.10 only for eligible data. |
| Disabled | Self-RHO, frequency floor, fixed-point loss, fill-in-the-middle and independent sleep or copy batch overrides for this pilot. Count intentional replay and copying in the source budget. |

Use the current unified loss implementation. The three-output sequence objective is the existing model's extension of the older plan. With no eligible copy source it must agree with vocabulary next-token loss. Preserve the existing optimizer partition and training-only parameters. Do not invent a token-weighted sequence objective.

Load the exact initial state before building optimizer and EMA. Verify the step-zero null bias remains 2.0. The legacy import path clamps it to 1.5 if enabled. Preserve legacy behavior elsewhere and clamp the unified run only after a future authorized update. Ensure evaluation-time merged LoRA is undone before resuming model optimization. Avoid gradient contamination from reviews.

### 4.5 Reproducible recovery

Record one committed event per completed update. At every 25 updates emit metrics. At every 100, each phase boundary and the 1M review, save atomic recovery state. Retain step zero, phase snapshots, latest recovery state and final EMA separately. Never overwrite initial.pt.

Save model, optimizer, EMA, schedule position, all Python/NumPy/Torch/CUDA random states, next update, phase, stream cursors, deficits, mastery state, consumed review IDs, replay budget, manifests, library revision, prefetch state or deterministic replay cursor, and counters. Fence prefetched work before a review or checkpoint. Restore from the last committed boundary. A crash after scoring and before committing must not apply a review twice.

Demonstrate a dry restart at an ordinary update, near a review and across a phase boundary. Compare the next 100 planned update IDs, worlds, layouts, loops, source IDs, masks, review seeds and counters with an uninterrupted metadata replay. Use a separate temporary output tree. A deterministic sampler test does not prove numerical equivalence of trained weights. Report that separately.

## 5. Phase 3 — Developmental monitoring dashboard

Extend the local workbench with a read-only Development tab bound to localhost. Reuse its existing server and visual conventions. Monitor saved telemetry even when the training process is offline. Do not require a GPU, load a model per refresh, expose arbitrary file paths or add a start-training button.

### What the owner should be able to answer

| View | Information and decision |
| --- | --- |
| Run overview | Model and config identity, dry-run or real status, update, total budget, phase, last refresh, next review, readiness blockers and reason for the current lesson |
| Development | A 13-row skill matrix with novel names, unfamiliar wording, domain, retention, difficulty, sample counts, streak and transition reason. Expand one cell to see its trend. |
| Language | Fixed ordinary validation loss and scored-token count, plus changes from the best eligible snapshot. Keep vocabulary-only, memory-assisted and sequence objectives separate. |
| Reasoning and action | Mutual pairs by frame, two- and three-link sets, changed-binding and goal pairs, invariance, functional transfer, direct-action control, revaluation and ambiguity |
| External memory | Enabled, attempted, hit, empty and complete-support rates. Supplied versus retrieved accuracy. Correct given full support. Copy routes, revisions, stale reads and search cost. |
| Generalization | Per-domain and worst-domain complete sets, paired confidence intervals, shortcut baselines, free versus ranked gap, abstentions, and acquisition curve over six demonstration doses |
| Training health | Learning rate, depth histogram, loss components, gradient norms, branch residuals, working-memory gates, read-steering magnitude, router mass, GPU memory, throughput and time |
| Data quality and recovery | Planned versus actual shares, source provenance, duplicate and rejected rows, padding, latest checkpoint, replay verification, filter status and drift warnings |

Use compact trend charts with axes in input positions or scored targets. Show denominators, evaluation mode, evidence budget and uncertainty. Separate missing telemetry from a measured zero. Mark simulated events visibly. Never label a four-world smoke test as mastery. Keep private traces and generated answers out of the dashboard by default. Show aggregate reason codes and safe record identifiers.

### Proposed telemetry interface

Place all outputs under a configurable ignored run directory. Reuse existing summary formats when possible. Proposed additions are `run_manifest.json`, `events.jsonl`, `controller.json`, `reviews/`, `readiness.json` and `readiness.md`. Version schemas and write atomic snapshots. Ignore an incomplete last JSONL line during concurrent reads, detect malformed interior rows and display a stale-data warning if progress stops.

Example fixture only, with invented development scores and no training step.

```json
{
  "schema": "dev-slm-development-v1",
  "mode": "simulation",
  "event": "skill_review",
  "review_id": "fixture-02",
  "skill": "composition",
  "difficulty": "two_links",
  "novel_names": {"complete": 52, "families": 64},
  "novel_phrasing": {"complete": 45, "families": 64},
  "retention_drop_pp": 4.0,
  "prior_pass_streak": 1,
  "decision": "advance_one_level",
  "real_optimizer_steps": 0
}
```

Prove each chart and table against deterministic fixtures. Verify an empty run, partial write, restart, failed readiness item, insufficient sample size and successful transition. Capture a desktop and narrow-window preview. Keep refresh overhead bounded.

## 6. Phase 4 — Readiness audit

Provide a single documented command that performs all available non-training checks and writes machine-readable and human-readable results. Use pass, fail, blocked and unverified statuses with evidence for every item. A skipped prerequisite cannot be counted as a pass.

### Required checks

1. **Identity and safeguards.** Check branch and code revision, tier, exact counts, file and tensor hashes, tokenizer mapping, zero updates, initial gates, LoRA state and optimizer grouping. Confirm no default start path and no sealed-test call.
2. **Source proof.** Inspect manifests, split disjointness, near-duplicate rejection, WPC replay attribution, 53-chain filtering, spacing, source hashes and sampling eligibility. Include deliberately bad fixtures. Demonstrate rejection before sampling or model access.
3. **Full schedule simulation.** Simulate all 3,052 updates without allocating full data tensors. Verify every total, phase edge, memory count, layout, replay cap and deficit. Run deterministic high, low, alternating, missing and repeated feedback cases.
4. **Real data path without learning.** Materialize representative batches for each layout, source and memory condition. Test leakage with future token changes, swapped records, reserved IDs, zero valid memory, long names, truncated evidence and multiple sessions. Compare per-example and batched outputs for the same observations.
5. **Finite computations and memory.** On CPU verify shapes and finite losses. When CUDA is present, test the target context and worst planned depth with representative memory, measure BF16 forward and disposable backward peak, leave plausible optimizer headroom and test the fallback microbatch. Never call optimizer.step on the real model. Report any resource estimate that still needs validation under real training.
6. **Frozen development evaluation.** Re-run the generator shortcut audit and a small development-only execution check. Hash weights before and after. Ensure private scoring keys never reach retrieval, generation, logging visible to the sampler or training data. Reject invalid answers and count missing support. Keep existing forced-choice diagnostics strictly after free generation.
7. **Recovery.** Verify the replay test in section 4.5, interrupt a simulated write, reject mismatched hashes, and show that invisible prefetch cannot change the next consumed sequence.
8. **Dashboard.** Validate endpoint schemas, local-only access, file-path containment, empty and corrupt states, stale events and fixture labels. Show meaningful trends, with evidence that they match the source events.
9. **Cost forecast.** Estimate development review overhead before adopting the cadence. At 81 trials per world, running every diagnostic on every skill every 100 updates could dominate a small training run. Use rotating, targeted probe subsets and aggregate independent families before a promotion. Never reduce denominators silently or inspect sealed items to save time.

**Hard stops for future runs.** Stop before another update on leakage, split contamination, unexpected checkpoint identity, stale or superseded evidence, nonfinite loss or gradients, or unrecoverable schedule drift. Record the failing check. Ordinary low scores trigger curriculum changes or review, not automatic success or arbitrary new training budgets.

### Research measures to keep separate from software readiness

Use eight loops, up to four search rounds, 96 IDs per evidence pool and at most 16 emitted IDs for primary evaluation. For each world score the original, binding exchange, changed goal and irrelevant record reordering. All four must be correct for a complete set. Retain per-trial accuracy and the individual both-correct rates.

- Complete-set rate equals fully correct worlds divided by all attempted worlds. Report the equal-weight domain mean, worst domain and 95% intervals from 10,000 paired whole-world resamples within domain.
- Track complete support at decision and ever retrieved. Report normal accuracy given support with denominator. Retrieval gap equals supplied-support minus normal-search accuracy. Expression gap equals ranked minus free accuracy on matched trials. Report gaps in percentage points.
- Measure transformation unconditionally and conditional on a correct direct action. Count unknown or conflict responses separately from invalid text. Report false abstention, appropriate abstention, coverage and attempted accuracy.
- For 0, 1, 2, 4, 8 and 16 demonstrations, track per-domain action and complete-set accuracy. Record the first positive dose reaching 80% and sustaining it at larger tested doses, or “over 16”. Zero demonstrations provide a prior.
- Proposed later research targets are 90% complete two-record binding and 80% with five, 80% inverse pairs, 70% two-link sets, 70% functional sets, 70% primary overall and 60% per domain with paired lower bound above the strongest shortcut, at least 80% appropriate abstention and at most 10% false abstention. Require no more than five points of mastered-skill regression and no more than 5% relative deterioration in comparable ordinary-language validation loss.
- A random model should fail learning targets. Its low score does not make the software audit fail. Conversely, correct retrieval or working code does not establish reasoning. Report a separate status for software, real-data provenance, hardware and future authorization.

**Confirmation remains sealed.** The separate confirmation protocol reserves 128 families in each of four domains. Freeze the protocol and code after the build, before any future training. The current evaluation code hashes Python sources, so modifying them can invalidate a prior plan. Do not generate a new official plan or consume an existing one during this build. Historical external benchmark results are separate and never guide adaptation.

## 7. Suggested implementation and verification order

The names below are proposals for new interfaces. They do not exist at the handoff revision. Use equivalent repository-native names if appropriate and document the final commands.

| Deliverable | Suggested location | Acceptance evidence |
| --- | --- | --- |
| Typed configuration and defaults | `configs/unified_2m_pilot.json` | Parsed config, schema validation and reproducible digest |
| Controller and budget planner | `dev_slm/train/development.py` | Transition tests, 97,664 planned windows and exact replay |
| Source adapters and collation | `dev_slm/data/development_stream.py` | Isolated same-world batches, counts, masks, scoped sources |
| Trainer integration | Opt-in branch of `dev_slm/train/trainer.py` | Same future training code path exercised through loss calculation, zero real updates |
| Frozen review adapter | `dev_slm/eval/development_review.py` | Versioned, aggregate-only feedback for every skill |
| Telemetry and dashboard | `dev_slm/train/telemetry.py` plus `dev_slm/ui/` | Fixture replay, API tests and visual inspection |
| Preflight and audit | `dev_slm/train/readiness.py` | Reproducible report, explicit blockers, before-and-after hashes |
| User guide and tests | `docs/` and `tests/` | Clean checkout instructions, CPU tests and marked GPU checks |

### Existing safe verification entry points

Run from the project root with fresh output paths. These are development-only checks. Prefer small, targeted tests before a full suite.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '2'
& $py -m pytest tests/test_external_library.py tests/test_development_worlds.py tests/test_unified_2m.py -m "not gpu"
& $py -m dev_slm.eval.generalization audit --worlds 128 --out runs/build_preflight/generator.json
& $py -m dev_slm.eval.generalization development --worlds 1 --primary-only --out runs/build_preflight/frozen
& $py -m ruff check .
```

### Requested developer experience after implementation

```powershell
# Proposed commands for the new code. Each must be safe without training authorization.
& $py -m dev_slm.train.development plan --config configs/unified_2m_pilot.json --out runs/build_plan
& $py -m dev_slm.train.readiness --config configs/unified_2m_pilot.json --out runs/build_audit
& $py -m dev_slm.ui --host 127.0.0.1
```

The planner must not import or invoke an optimizer to simulate milestones. Preflight must never fall through into a live training loop. The dashboard cannot authorize training. Leave a separately documented, explicit future launch action that the owner can authorize later. Do not provide a default that launches merely because assets exist.

## 8. Final handback checklist

- Summarize what shipped, which existing files were reused, actual commands, test counts and evidence. Include paths to the controller plan, example dashboard, audit reports and source-readiness gaps.
- Record all assumptions, substitutions and unverified items. Distinguish a simulated restart, a gradient check and a real training run. Give a hardware estimate with its measurement conditions and state whether any full-batch optimizer behavior is unverified.
- Verify the initial checkpoint and original stores are unchanged, the real optimizer update count is zero, and no confirmation marker, benchmark result or live training run was created.
- Run project checks, open a draft PR referencing the issue and report CI status. Follow repository instructions on failures. At handoff, npm defines only the scaffold test. Attempt required checks and disclose missing scripts. Do not change policy files to make a check green.
- Finish with a short readiness verdict and the smallest remaining prerequisite for a later training decision. Stop there.

**Phase 5 is intentionally excluded.** The owner will decide whether to begin the single-model pilot after reviewing the evidence.
