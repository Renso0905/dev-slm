# External memory, developmental worlds and frozen evaluation

Implementation for #40 on the unified 2M model from #37. The [curriculum proposal](https://github.com/Renso0905/dev-slm/pull/39) describes the research questions. All examples use PowerShell from the repository root with the existing environment. They do not launch training. Use fresh output paths.

## 1. Read the external library

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m dev_slm.memory.catalog search --query "How does rain form in clouds?" --calls 2
& $py -m dev_slm.memory.catalog ask --query "How does rain form in clouds?" --calls 2
```

Search returns ranked records, original token IDs, source aliases, queries, selected keys and a stop reason. Ask also runs the frozen reader with the initial checkpoint by default. An untrained model may produce empty or meaningless answers. Pass a trusted local unified checkpoint with --checkpoint when available. The catalog can operate without a checkpoint.

The local database is stores/reference_v8k.sqlite. To build it on another machine with both V8K shard tokenizers and store files present, run the following once. Build refuses to overwrite an existing catalog.

```powershell
& $py -m dev_slm.memory.catalog build --snapshot 2026-12-17
```

The loader validates tokenizer identity, source IDs against re-encoding, the sentence leakage filter and document identity. It excludes all pinned records. This is a conservative reference import, separate from the permitted forward-only replay path. The two files remain unchanged. The catalog records source hashes, quantities, snapshot and the tokenizer hash. Access manifests through MemoryManager.manifests().

| Source | Source rows | Excluded pinned | Indexed origins |
| --- | ---: | ---: | ---: |
| dev500m_v3_v8k_store | 262,144 | 2,374 | 259,770 |
| dev100m_v3_v8k_stage2_store | 262,144 | 2,374 | 259,770 |
| Total | 524,288 | 4,748 | 519,540 |

Local snapshot on 17 December 2026. The indexed origins represent 507,274 distinct sequences. The two sources default to episodic observations. No automatic conversion promotes a sentence to a universal fact or an instruction. A new library snapshot may have different counts. Passing the import filter is insufficient to certify a training or confirmation split. Neither historical store participates in the synthetic battery.

### Publish a scoped book

Use a new world for these fictional conventions. Save the JSON as runs/panel.json. The published record text is the only content exposed to the model. Section names and IDs support navigation and auditing.

```json
[
  {"namespace":"facts","key":"class","document":"types","collection":"semantic","text":"A vesk carries a pulse."},
  {"namespace":"log","key":"tile","document":"visit","collection":"episodic","text":"The striped tile is a vesk."},
  {"namespace":"guide","key":"step","document":"panel","collection":"procedural","text":"To light the panel use a tile that carries a pulse."}
]
```

```powershell
& $py -m dev_slm.memory.catalog publish --world panel --records runs/panel.json --catalog stores/panel.sqlite
& $py -m dev_slm.memory.catalog search --world panel --catalog stores/panel.sqlite --query "Which tile lights the panel?"
```

A key is local to its namespace, world, edition and partition. The optional version defaults to 1. Publish a higher version of the same key to correct it. The validity interval starts at start and ends just before until, measured in caller-defined integer time. --time selects the current point. Expiry does not resurrect an older record. Use a new key for a competing claim so both survive. For a new edition use --edition consistently for publishing and reading. Publish an entire edition explicitly.

Use the Python Scope for private session writes and read grants. Session IDs isolate namespaces. Reads can see public records and the current session's records. The existing M7 session journal remains separate and is never automatically imported. Scope filters are application-level selection rules, not a substitute for filesystem access control.

Add parent, previous and following keys to navigate sections within one namespace. Split long manuals into bounded source spans, each with a distinct key and its original offset. Packing skips records that do not fit. The catalog rejects stale reads after writes, validates the selected snapshot before encoding and does not cache projected keys across reads.

### The search budget

SQLite FTS5 ranks lexical matches by BM25 within each allowed collection. The manager draws up to eight matches per collection, fuses by reciprocal rank, groups identical token sequences with their visible aliases, then follows words and section links from selected evidence. A read stops after at most four searches, exhaustion or 96 packed IDs. The planner carries selected records forward. The model receives one final evidence pool. This is a fixed search policy. Learned internet navigation and dense retrieval are outside this release.

## 2. Generate developmental experiences

```powershell
& $py -m dev_slm.data.worlds --seed 1701 --count 52 --out runs/world_preview.jsonl
```

The round-robin preview samples 13 developmental levels in four training domains. It contains only a level, a scoped book, a visible prefix and an observed continuation. No solved queries, graph closure or answer options are exported. The same seed, world address and generator version produce the same content. Never mix evaluation traces with training exports.

WorldGenerator(seed, "train").experience(index, level, domain) selects a single experience. Its as_batch(tokenizer) method returns a one-world prefix-LM CollatedBatch and an optional EpisodicMemoryBatch. This masks the prefix, registers and out-of-range auxiliary targets, supervises continuation and EOS, and restricts lookup to the visible prefix. It rejects duplicate source windows. The preview is for inspection and collator integration. It does not implement the proposed adaptive 100M-position training schedule.

## 3. Audit before measuring a model

```powershell
& $py -m dev_slm.eval.generalization audit --worlds 128 --out runs/world_audit.json
```

This development-only command requires the V8K tokenizer and no checkpoint. It verifies the two required answer changes, stability under reordering, record lengths, complete support and the distribution of correct sides. It scores always-first, frequency, lexical overlap, last matching position and shared-query-group shortcuts. A 20% complete-set alarm is a proposed conservative review threshold. The checks cannot rule out every shortcut.

## 4. Run the frozen evaluation

```powershell
$env:OMP_NUM_THREADS = '2'
& $py -m dev_slm.eval.generalization development --worlds 1 --out runs/world_smoke
& $py -m dev_slm.eval.generalization development --primary-only --worlds 8 --loops 4 --calls 2 --out runs/world_cost
```

World count is per domain. Use --device cuda to choose a GPU. For tiny sequential trials, CPU can be faster. Development supports 4, 8 or 12 loops and 1, 2 or 4 search rounds. Each trial starts with a new temporary catalog. The reader is frozen, uses no historical store, and receives only the visible context, question and retrieved IDs. It commits up to 16 IDs. The scorer parses the first line, rejecting empty, ambiguous and extraneous text. Only after free generation does a separate ranking diagnostic receive the choices. Ties count as ranking failures. --free-only omits this diagnostic.

**Primary measure.** Original world, exchanged bindings, changed goal and reordered records must all be correct. Report the equal-weight mean and worst domain. The 95% intervals use 10,000 paired resamples of whole world sets within domain. The strongest shortcut is selected again in each draw. Tiny smoke tests check execution only.

**Diagnostics.** The same checkpoint sees supplied evidence, no book, unrelated records, missing facts, conflicts, renamed items, alternate phrasing, misleading keywords and delayed local prose. Other probes test one, two and five competing bindings, inverse relations, two and three links, aliases, broken bridges, response transfer and revaluation, magnitude, hierarchy, containment, perspective, analogy, conditionals and intervention. Acquisition uses 0, 1, 2, 4, 8 and 16 nested examples of two invented operations and two unseen compositions. The zero-dose result is a prior. The first positive dose sustaining 80% is reported separately.

**Outputs.** scorecard.json contains the complete-set scores, conditional and unconditional accuracy, paired interventions, support coverage, retrieval and expression gaps, abstention errors, acquisition curves, resource usage and checkpoint identity. trials.jsonl contains private answers and trace information. Store it locally. Cumulative search-token counts include retained records once per search round. Index bytes sum the sizes of temporary catalogs. The wall clock also includes ranking. No step counter or checkpoint is updated.

### Confirmation is a separate operation

Plan mode with --out writes the locked protocol without creating any confirmation books. Commit its digest independently before training. Confirm mode requires --plan, a completed training checkpoint, a fresh output directory and the locked settings. It derives a seed from the canonical plan and checkpoint hashes and reserves the plan with an exclusive .used file before evaluating. The marker is a local process guard, not tamper-proof enforcement. Preserve it on a failed run for review.

The locked design uses 128 worlds per reserved domain, 512 sets and 2,048 primary decisions plus diagnostics. Keep the domain and template reservations out of later curriculum changes. Additional training-corpus provenance and near-duplicate checks are needed before claiming these domains were unseen in natural prose. The separate read-only entailment benchmark is never called here.

## Verification

```powershell
& $py -m pytest tests/test_external_library.py tests/test_development_worlds.py -m "not gpu"
```

Tests exercise scope isolation, source hashes, stale reads, duplicate origins, exact interventions, masks, frozen-model scoring, shortcut checks, complete-set denominators and confirmation safeguards without opening a sealed world.
