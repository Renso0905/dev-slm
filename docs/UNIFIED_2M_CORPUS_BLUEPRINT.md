# Unified 2M corpus blueprint

The [Phase 5B decision record](PHASE5B.md) identifies the current local candidate, preserved parent,
validation evidence and independent review steps.

**Phase 5 · Source selection for [issue #46](https://github.com/Renso0905/dev-slm/issues/46) · 17 December 2026 · Proposed v1**

**Use five published datasets for 32% of the pilot, build 66% locally and reserve 2% for approved forward replay.** Keep the [nine curriculum allocations](UNIFIED_2M_CURRICULUM.md#11-the-100m-pilot-budget) intact. The 66% includes three percentage points of purpose-built dialogue alongside the six developmental categories.

The central test is whether a frozen model can read a new manual, notice a correction and change just the action that depends on it. Published text supplies varied ways to describe people, objects and events. Constructed experiences let us control exactly which fact changes, which evidence is available and which conclusion the learner must derive.

This is a selection plan. Release metadata and project interfaces were reviewed. Usable yield, source clearance, contamination and training performance remain unverified. No material has been assembled or approved by this document.

[Budget](#1-what-goes-into-the-pilot) · [Published sources](#2-where-to-get-the-published-text) · [Local experiences](#3-what-we-will-build) · [Books](#4-how-the-books-fit) · [Replay](#5-forward-replay) · [Assembly decisions](#6-how-to-assemble-without-losing-the-short-examples) · [Release checks](#7-what-must-be-true-before-training)

## 1. What goes into the pilot

Use the [pilot configuration](../configs/unified_2m_pilot.json) at `dev-slm` revision `c3ca98f`. One window occupies 1,024 input positions. The exact total is **97,664 windows × 1,024 = 100,007,936 positions** over 3,052 updates. Percentages below are rounded. The integer window counts govern.

| Primary purpose | Share | Windows | Selected material |
|---|---:|---:|---|
| English | 25% | 24,416 | SimpleStories 9,766 · TinyStories V2 4,883 · Simple English Wikipedia 9,767 |
| Dialogue | 10% | 9,767 | SODA 4,883 · Taskmaster-2 1,953 · original practical conversations 2,931 |
| Naming and binding | 10% | 9,766 | Labels, imitation, ownership, delay, swaps and corrections |
| Relations | 15% | 14,650 | Direct observations of comparisons, order, membership, containment and networks |
| Finding and combining evidence | 15% | 14,650 | Local manuals, observations, revisions, conflicting and missing records |
| Actions and consequences | 10% | 9,766 | Attempts, observed outcomes, goal changes and reversals |
| New conventions | 8% | 7,813 | Temporary rulebooks, miniature languages and games |
| Abstraction | 5% | 4,883 | Analogous events and changes of speaker, viewpoint, knowledge or time |
| Forward replay | 2% | 1,953 | Reviewed word-prediction records from the six local suites |
| **Total** | **100%** | **97,664** | **31,252 published · 64,459 built locally · 1,953 replay** |

A window receives one primary purpose. A conversation about a manual can also practice retrieval without consuming a second quota. Book reads, validation and evaluation do not add training windows. Report real text, registers, padding, masked positions, scored targets and repeats separately. A full budget does not imply 100 million unique words or learning targets.

**Why this blend.** A small vocabulary and repeated everyday structures help establish the language used by the experiments. Two story collections alone would overrepresent synthetic narratives. The encyclopedia supplies human-edited descriptions, Taskmaster adds spoken requests and the local conversations cover precisely controlled repairs. The proposed shares within English and dialogue are design choices for the first pilot. They have not been optimized experimentally.

## 2. Where to get the published text

The source names link to the publishers' documentation. Each file link points to the selected revision. Use only the listed training material. Record the checksum of each actual file at assembly. A repository revision identifies a release but does not replace file verification.

### English · 24,416 windows

| Source and location | Why it earns space | Selection and exclusions |
|---|---|---|
| **[SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories)** · 9,766 windows · [seven training Parquet files](https://huggingface.co/datasets/SimpleStories/SimpleStories/tree/e63b8adc3b1a1bdc7cac5b500d150b71346b0628/data) · MIT listed | The main narrative source. Topic, grammatical form, style and reading difficulty are available for balancing. This gives the learner more ways to describe the same event. | Use `data/train-*.parquet`, field `story`. Group siblings by `generation_id`. Sample across styles and topics, favor everyday events with understandable references. Keep metadata out of prose. Exclude test and the additional combined export. |
| **[TinyStories V2](https://huggingface.co/datasets/roneneldan/TinyStories)** · 4,883 windows · [training text](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-train.txt) · CDLA-Sharing-1.0 listed | Short stories with a restricted vocabulary supply simple syntax, repeated reference, ordinary verbs and event order. Keep them in rotation as harder material appears. | Use `TinyStoriesV2-GPT4-train.txt` only. Preserve story boundaries. Cap repetitive openings, recurring names and copied plots by sampling across clusters. The older edition overlaps V2. Exclude it, validation, evaluation prompts and generation metadata. |
| **[Simple English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)** · 9,767 windows · [20231101.simple release](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple) · card lists CC BY-SA 3.0 and GFDL with qualifications | Human-edited expository language helps the model move from stories to reference prose. Select explanations of ordinary processes, materials, places, living things and how objects work. | Use `train-00000-of-00001.parquet`, field `text`. Retain `id`, `url` and `title` for audit. Aim for 6,000 explanation windows and 3,767 descriptive windows. Prefer coherent sections. Remove citations, navigation, lists, disambiguation and table fragments. Keep whole pages and near copies together. |

### Dialogue · 9,767 windows

| Source and location | Why it earns space | Selection and exclusions |
|---|---|---|
| **[SODA](https://huggingface.co/datasets/allenai/soda)** · 4,883 windows · [train.parquet](https://huggingface.co/datasets/allenai/soda/blob/fdc848ab0183208ea7808206c91c724414d0a071/train.parquet) · CC BY 4.0 listed | Synthetic everyday conversations add turn-taking, social context, explanations and different speakers referring to the same event. | Pair `speakers` and `dialogue` by turn. Group by `original_index` and recurring event clusters. Keep ordinary requests, planning and disagreements. Drop mismatched turns and boilerplate. Never expose the seed narrative, knowledge triples, relation labels or answer columns. |
| **[Taskmaster-2](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-2-2020/README.md)** · 1,953 windows · [TM-2-2020/data](https://github.com/google-research-datasets/Taskmaster/tree/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-2-2020/data) · CC BY 4.0 listed | Human task conversations include spoken user turns, changing preferences, incomplete requests and follow-up questions. These are useful for learning when to ask for missing details. | Start with `food-ordering.json`, `restaurant-search.json`, `hotels.json`, `flights.json` and `movies.json`. Keep ordered speaker and text from `utterances`. Preserve conversation and instruction IDs for grouping. Strip annotations and API data. Reject personal details, broken transcripts and repetitive service scripts. |
| **Original practical conversations** · 2,931 windows · local design below | A controlled dialogue can vary the missing fact while all surrounding language stays constant. This covers everyday requests and justified clarification more directly than service conversations alone. | Write 977 windows each for requesting a missing object, following and revising instructions, and clarifying an ambiguous reference. Keep every turn of a conversation together. Use the fixed dialogue quota even when a scene practices a developmental skill. |

**Source policy.** SimpleStories, TinyStories and SODA contain model-generated text. The model still starts with random weights. Use the published text only, with no teacher calls, imported model weights, hidden rationales or answer keys. Keep attribution, license notices, origin URLs and transformations beside each source. Verify applicable terms and individual exceptions before admission. Keep source files local and review redistribution separately.

**Alternatives.** If Taskmaster-2 falls short after screening all seven domains, the first reserve is [Taskmaster-1](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-1-2019/README.md), restricted to `self-dialogs.json` IDs in `train-dev-test/train.csv`. Tag these as written role-play. For a story shortage, first sample more eligible clusters within that release. For a persistent shortage, publish the deficit and a revised source allocation before substitution.

Leave [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) out of the first pilot. The modest expository quota favors one article collection with stable page IDs over screening many unrelated sites. The [BabyLM mixture](https://huggingface.co/datasets/cambridge-climb/BabyLM/blob/main/README.md) is a useful developmental reference, but its components have different origins and usage conditions. Exclude general instruction-answer dumps and solved reasoning benchmarks. They would complicate the interpretation of transfer.

## 3. What we will build

Start with [WorldGenerator and its 13 levels](../dev_slm/data/worlds.py), [training observations](../dev_slm/data/development_stream.py) and the [adaptive controller](../dev_slm/train/development.py). The present generator has the right separation between visible events and private state. It also fills much of a row with repeated rounds in a few sentence forms. Expand the event sequences and language before scaling. The table describes required additions, not a claim that all of them exist.

**Build families of experiences.** Choose the entities, relations, starting state, goal and allowed actions first. Simulate the events. Render the same structure as a story, exchange, observation log or passage. For each base family create meaningful variants such as one swapped owner, one corrected fact, a changed goal and an irrelevant reorder. Keep the family in a single partition and separate siblings in the training stream. Vary names, roles, position, mention count and phrasing independently.

| Local material | Curriculum levels | What a family contains | What a fresh development probe should distinguish |
|---|---|---|---|
| Practical dialogue | Fixed dialogue source, drawing on 1, 2, 8 and 11 | Someone requests a tool. Sometimes the description uniquely identifies it, sometimes two tools match, sometimes another speaker corrects the request. Show natural clarification and follow-through. | Ask only when information is missing. Follow the latest applicable instruction. |
| Naming and binding | 0 symbols · 1 discrimination · 2 naming | Echo a new label, match a description, follow an item through a delay, then swap or correct its owner. Balance one-, two- and longer names through 12 tokenizer IDs. Vary 1, 2 and 5 competing records. | Reproduce the exact name, bind it to the right item and abandon a superseded association. |
| Relations | 3 observable · 4 arbitrary · 5 inverse · 6 composition · 9 network | Show measured amounts, order and location, then invented equivalence, opposition, categories and aliases. Present links among different records. Include forks, missing bridges, exceptions and relations that cannot be chained. | Reverse a novel comparison, compose compatible links, and withhold a conclusion when the links do not support it. |
| Finding evidence | 1, 2, 4, 7, 8, 9 and 12 | Pair a short manual with a visit log, a local observation and competing records. Change an edition, revise an observation or remove a necessary bridge. Include both useful and irrelevant material. | Locate the right evidence, use it together and react selectively to revisions. Distinguish a failed search from failed reasoning with supplied evidence. |
| Actions and consequences | 7 function · 8 context | Demonstrate equivalent and opposite signals in unrelated scenes. Log attempted actions and observed effects on one signal. Change consequences or switch goals. Include an unrelated signal as a control. | Transfer a consequence to an unpracticed related signal, reverse after a payoff change and leave the unrelated response stable. |
| New conventions | 4 arbitrary · 12 acquisition | Invent small vocabularies for movement, ordering or grouping. Rotate the dictionary and the meaning of word order. Show demonstrations in use, including failures and corrections. | Apply an unfamiliar convention and combine operations after 0, 1, 2, 4, 8 or 16 demonstrations on fresh systems. |
| Abstraction | 10 analogy · 11 perspective | Pair structurally similar events with different objects and dissimilar events with shared words. Vary who saw a move, who arrived later, the speaker, viewpoint and time. | Transfer a role across topics and distinguish what a character knows from what the narrator knows. |

### Three examples of what the learner should see

These are design illustrations. Exclude their literal text from both training and assessment.

**Clarification.** “Can you pass me the spool?” “There are two on the tray. Which one?” “The striped one.” “Here you go.” In a companion scene, only one spool is present and the recipient passes it directly. Keep the request identical so the scene controls the response.

**Composition.** A field note records that the red cart arrived before the grey cart. A later log records the grey cart arriving before the yellow cart. The training narrative can continue with the unloading. Reserve the endpoint comparison for a new probe. Also create a fork where two carts both arrived before a third. Their relative order is unresolved.

**Functional transfer.** A game establishes that two badges are paired and a third has the opposite effect on a binary control. Let the learner observe attempts and consequences for the first badge only. On separate probe families, measure what happens with the related badges before and after reversing the original consequence. Never put the solver's suggested choice or derived outcome in the training story.

### How to keep the experiences useful

- **Vary both meaning and wording.** A repeated request should sometimes need a different action. A paraphrase should sometimes need the same action. Use success and failure observations, including ordinary repairs, without a correctness flag or reward objective.
- **Make each episode coherent.** Use an introduction, a goal, events that change the state and a consequence. End naturally. Reject filler rounds, repeated boilerplate, arbitrary concatenations and rows where one diagnostic sentence carries the entire skill.
- **Respect the relation.** Use one coordinate frame for spatial chains, a declared scale for comparisons and an explicitly binary dimension for double reversal. Include non-transitive difference, conditional exceptions and inaccessible observations. Validate the simulator privately against the [frame rules](UNIFIED_2M_CURRICULUM.md#08-relational-learning-without-answer-labels).
- **Keep content adaptive.** Freeze generator revisions, splits, templates, seed streams and representative examples. Generate the requested difficulty when the controller reaches a window. A fixed export of all future lessons would assume mastery decisions that have not happened yet.

Follow the [existing schedule](ROADMAP.md). Begin with language, imitation and identity, then increase competing bindings, relational depth, consequences and novel manuals. All nine sources stay in rotation. Within the six adaptive categories, target 40% emerging skills, 25% maintenance, 20% transfer, 10% difficult combinations and 5% stretch. Keep prerequisite practice within the same source. The separate practical dialogue source stays fixed.

## 4. How the books fit

Use the [scoped library](../dev_slm/memory/library.py) to make small, replaceable books for individual training worlds. The four current training domains are **kite, lamp, drum and wagon**. Use the existing training namespace. Each fact needs a world, collection, document, key, edition, version, validity interval and source offset. Never share private journals between worlds.

| Collection | Illustrative record from one lamp scene | Why it is separate |
|---|---|---|
| Semantic | “A felt tab belongs to the warm group.” | Defines a property for this edition. Another edition can change the assignment. |
| Episodic | “At noon, the attendant fitted a felt tab to the desk lamp.” | Reports a local installation. A later correction can replace it. |
| Procedural | “To light a lamp with a warm tab, turn the upper dial. For a cool tab, turn the lower dial.” | Defines how to use a property for a goal. A new manual can change the rule independently. |

Show an attempted action and its observable effect in the local narrative. For a memory-dependent row, keep the decisive fact outside the local prefix. For a local-only row, make enough information visible to justify the continuation. For a missing fact, use a natural request for information. Do not give retrieval the correct choice, support path or future continuation.

**Fit the reader.** Design answerable core cases so a sufficient set fits together in 96 source IDs. Verify with the existing tokenizer. Allow up to four search calls and preserve record and version boundaries for copying. Include decoys that compete for space. Keep a revised record from exposing the stale version. Record whether the relevant evidence survived packing.

**Do not double-count books.** The 15% evidence quota counts the local experiences whose main job is evidence use. Search opportunities also occur across other purposes, rising from 20% to 70% through the five phases. The [existing planner](../dev_slm/train/development.py) budgets 52,251 opportunities. Report useful, irrelevant and empty reads separately.

**Preserve the old library.** Leave `stores/dev500m_v3_v8k_store/`, `stores/dev100m_v3_v8k_stage2_store/` and `stores/reference_v8k.sqlite` as reference assets. The [catalog audit](DEVELOPMENT_SYSTEMS.md) counted 507,274 distinct sequences after excluding pinned rows. That count does not certify training eligibility. Rebuild training books from the corresponding training worlds.

## 5. Forward replay

**Purpose.** Revisit a small set of foundational observations so infrequent words, letter names, symbols and direct relationships remain available throughout training. Replay is deliberate repetition and must be visible in the accounting.

**Location.** The read-only source is `G:\entailment-lab\entailment_lab\` at reviewed revision `a7dd79e`. Use the permitted `word_prediction_corpus` fields for VP-MTS, sorting, LRFFC, intraverbal, reading and entailment. [The existing loaders](../dev_slm/data/prepare_corpus.py) document the formats. Freeze a separate allowlist of approved forward observations with original suite, record ID, chain, text digest and token length. Reject ambiguity, derived pairs and inverses. Never import trials, scored choices, teacher episodes, evaluation prompts or live premises into the reader.

**Why this needs special handling.** Reconstructing the earlier local shard schedule identified 393 distinct candidate replay records, at most 206 content IDs each. These are historical groupings, not a count of newly approved records. The [current admission code](../dev_slm/data/development_sources.py) expects 1,953 distinct documents of at least 1,020 IDs each. Under that rule the historical material cannot fill the quota.

**Recommended rule for the next implementation.** Deduplicate the approved inventory once. Then schedule repeat exposures by stable record ID, balanced first by suite and then by underexposed record, with token cost accounted for. Keep same-chain records at least 1,536 positions apart and never place two links of the same protected chain in a window. Preserve the rolling 2% cap, including any replay found elsewhere. Block embedded replay in other sources. Disable retrieval from the old stores. Report exposure counts, maximum repetitions and effective scored tokens by suite.

At full occupancy, 1,953 windows have room for at most 1,992,060 content IDs before extra boundaries. The historical candidate inventory held about 32,000 distinct-record content IDs in total. That implies roughly **62 passes** if all were eligible and the windows were full. Recompute with the reviewed inventory. Inspect concentration on rare chains before locking the schedule. If isolation or a defensible repetition level fails, report the shortfall and revisit the quota explicitly. Never pad the budget with copied answers or disguised duplicates.

## 6. How to assemble without losing the short examples

**Resolve the short-record path first.** It determines the yield of the story and dialogue sources as well as replay. The [current adapter](DEVELOPMENT_INTEGRATION.md#required-source-proof) takes the last 1,020 content IDs of each distinct external document. That disproportionately selects long prose and discards the beginnings of longer conversations. The [collator](../dev_slm/data/development_stream.py) also assumes one scope per row and a 96-position prefix before four registers.

| Decision for assembly | How to verify it |
|---|---|
| Keep a complete short story or conversation as its own logical record. Use contiguous, coherent sections from long articles. Preserve preceding context if a section depends on it. | Compare text and token IDs to the source. Check first and last sentences, speaker order and pronoun references. Never combine unrelated fragments into an invented source document. |
| Prefer one coherent world per generated row. For short external records, implement independent segments inside a single-purpose physical window only after isolation tests pass. Use separate forward calls as the reference implementation. | Editing one segment must leave every other segment's logits and eligible evidence unchanged in deterministic evaluation. Check attention, causal convolution history, recurrent state, memory, copy spans, end markers, next-token targets and all auxiliary heads. An end marker alone provides no isolation guarantee. |
| Preserve the four-register layout and the 75% causal / 25% prefix allocation. Use a sufficiently long first segment for a 96-position visible prefix with a continuation. Give later segments no visibility into that prefix. | Verify both layouts on the actual tokenizer. If short replay cannot support a scheduled prefix row, explicitly review a deterministic within-update layout reassignment that preserves totals. Until verified, record the blocked rows. |
| Charge physical positions exactly once, including segment boundaries, masks and padding. Do not pay for a full window by repeating its contents. | Report utilization and scored targets by source. Investigate padding above the existing 15% warning. Compare the number of short records retained against the current long-document rule. |

These are proposed loader changes for a later implementation. Keep the [unified architecture](UNIFIED_2M.md), initialization, 8,192-entry tokenizer and optimizer design fixed. If safe packing is infeasible, report a smaller usable supply and its cost before changing the contract.

### Source order and local layout

1. **Inventory existing assets.** Preserve `shards/dev500m_v3_v8k/` and `shards/dev100m_v3_v8k_stage2/`. Treat reconstructed boundaries as candidate locations. Reuse local text only when the source release, split, document identity, permitted use and exact cleaned token sequence can be verified. Historical TinyStories cannot be called V2 without a match. Otherwise use the pinned originals.
2. **Measure supply before scaling.** For each published source, sample across topics or files, starting with 1,000 records or all if fewer. Measure median and upper-tail length, usable IDs, round-trip failures, rejected rows, duplication and surviving families. Inspect 30 retained examples per source and examples from each rejection reason. Estimate how many original records the quota requires from measured packing yield. Expand the sample when a rare category is missing.
3. **Prototype one family per skill.** Verify the state transitions and examples by hand. Exercise changed and unchanged cases, empty books, corrections and conflicts. Measure the share of each row that actually describes the intended skill. Expand language variation before increasing volume.
4. **Freeze the ingredients.** Store a separate local release under the proposed ignored root `runs/corpus_v1/`. Use `sources/` for pinned assets and notices, `index/` for reviewed external documents, `worlds/` for generator contracts and split reservations, `books/` for scoped record manifests, `replay/` for the allowlist and exposure plan, and `audit/` for counts and exclusions. These paths are planned. No folder is required until assembly.
5. **Prove the schedule.** Simulate all 3,052 updates with the reviewed sources and generator recipes. Check sampling and resume at phase boundaries, source quotas, replay spacing, layouts and exposure totals. Run the [readiness audit](DEVELOPMENT_INTEGRATION.md) separately against the reviewed release. Preserve the [existing audit](../runs/build_audit/readiness.md) as the previous baseline.

## 7. What must be true before training

| Check | Evidence required in the Phase 5 release |
|---|---|
| Identity | Original revision and file hashes, source rights review, stable document ID, original and cleaned text hashes, cleaning version, token offsets, purpose, family, split and replay status. Reuse `shards/dev500m_v3_v8k/tokenizer.json` with SHA-256 `e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c`. Keep an independently reviewed approval ledger. |
| Validation | Deduplicate first. Reserve 2% of each source by whole document or family before drawing training rows. Report any rounding by family. Keep official non-training splits out. Reserve replay groups before scheduling repeats. Keep ordinary English validation loss separate from dialogue, generated and replay diagnostics. The current index admits English validation only, so record the other reservations separately and verify their exclusion. |
| Overlap | Group by source document, near-copy cluster, template, graph family and seed lineage before variants. Check normalized text and token equality, shared 32-ID spans across splits and word-trigram Jaccard similarity ≥0.8. Review shorter records and semantic near copies separately. Compare book text and retrieved evidence too. |
| Benchmark protection | Apply the [53-chain filter](../dev_slm/data/leakage_filter.py) and source admission checks. Quarantine reverse and derived pairs, benchmark-style renderings, unattributed links and private scoring data. Track the five known cross-suite overlaps. Preserve separate 53-chain and 48-isolated-chain reporting. |
| Unseen domains | Keep lock, bell, wheel and boatman for development. Reserve loom, beacon, crane and flute for confirmation, including their templates and rule systems. Screen natural prose for equivalent tasks. Log incidental words separately from structural matches. Reserve whole graph shapes. Lock the evaluation plan and digest independently without generating confirmation worlds. |
| Learning signal | Track skill, meaning, wording, entity length, competing records, attempt outcome and support availability. Test name frequency, last mention, lexical overlap, record order and fixed-side shortcuts on development material. Revise any generator whose answers are recoverable from an unintended cue. Keep solver traces, answer lists, evaluation trials and private journals outside the training path. |
| Reproducibility | Provide representative reviewed examples, per-source and per-split counts, unique versus repeated IDs, rejection reasons, effective targets, memory use and unresolved gaps. Extend the current document schema explicitly for short segments and repeated replay references. Verify deterministic recovery with the new index. |

**Decision for the next session.** Start by testing whether complete, short records can be used safely. Then measure the five published sources and the eligible replay inventory before generating the full developmental collection. A shortfall is a finding to report. Phase 6 training remains a separate owner decision under the [roadmap](ROADMAP.md).
