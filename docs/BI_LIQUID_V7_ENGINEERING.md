# Bi-Liquid BACA v7.0 · 100M engineering build

[Issue #136](https://github.com/Renso0905/dev-slm/issues/136) · [Design](https://github.com/Renso0905/dev-slm/blob/b0a0d693d0c6686b74771f8a7151006c17463221/docs/BI_LIQUID_V7.md) · [Build plan](https://github.com/Renso0905/dev-slm/blob/b0a0d693d0c6686b74771f8a7151006c17463221/docs/BI_LIQUID_V7_BUILD.md) · [Local scorecard](../reports/bi_liquid_v7_engineering.json)

**The implementation reached the assessment point before development training.** The standalone model contains 99,944,896 unique parameters. Its step-zero export reproduced the full next-token probabilities exactly with and without one observation. The book changed the distribution. During the local revision demo, all four reads switched to the new edition and the two greedy tokens stayed the same. These are checks of wiring and reproducibility. The random model has no demonstrated language or reasoning proficiency.

The existing default remains unchanged. The only optimizer updates used disposable random IDs. No corpus run, sealed evaluation, external weights, persistent library migration or 7B comparison was performed.

## Use the model

From a checkout with the project dependencies installed, set `$tok` to the pinned 8K tokenizer. The original tokenizer file and local checkpoints stay outside version control. The export refuses an existing destination. To reuse an export run only the session command.

```powershell
$tok = 'G:\dev-slm\shards\dev100m_v3_v8k_stage2\tokenizer.json'
python -B -m dev_slm_liquid.v7.export $tok checkpoints/v7/initial.pt
python -B -m dev_slm_liquid.v7.session $tok --initial checkpoints/v7/initial.pt --device cuda
```

The [session API](../dev_slm_liquid/v7/session.py) takes a trusted scope, reads the active versions through `MemoryManager` and freezes the book during generation. `commit` appends complete records or explicit newer versions. Supply a separate SQLite path for persistence. The caller controls authorization, grants and trusted metadata. Text can never grant itself access. Data owners must still validate source provenance. `Book` is a lower-level container for already authorized material and test fixtures.

```python
from pathlib import Path
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.export import restore
from dev_slm_liquid.v7.session import commit, generate

model = restore(Path("checkpoints/v7/initial.pt"))
tokenizer = load(Path("shards/dev100m_v3_v8k_stage2/tokenizer.json"))
scope = Scope("press", session="local-demo", time=10)
with MemoryManager(tokenizer) as library:
    commit(library, scope, [
        Record("journal", "installed", "episodic", "Press 17 has cartridge K.", "inspection", start=2),
        Record("manual", "k", "procedural", "Cartridge K uses the blue control.", "manual"),
    ])
    answer = generate(model, library, scope, "Press 17 uses", steps=4)
    print(answer.ids, [row["retained"] for row in answer.trace])
```

### Model boundaries

- [Spec](../dev_slm_liquid/v7/spec.py) pins the shape, ledger and seed 7101. One full-width token table supplies input and output. [Blocks](../dev_slm_liquid/v7/blocks.py) implement grouped attention, explicit KV expansion, RoPE, RMS normalization, SwiGLU and checkpointing.
- [V7](../dev_slm_liquid/v7/model.py) accepts one unpadded 1-D sequence and a zero-based final prompt index. Each round runs the same five distinct blocks, refreshes the causal matcher, updates 16 slots and feeds them back only from that boundary forward. Every response reuses its search and slot trace. Token states are recomputed. A changed prompt, model, scope, edition or book revision invalidates the cache.
- [Search](../dev_slm_liquid/v7/search.py) computes scoped BM25 over token IDs and exact CPU cosine scores. It rebuilds detached keys in chunks per request and recomputes live candidate states for gradient flow. Each of up to four scheduled fetches takes up to 16 lexical and 16 dense hits. Prior packed hits can also compete. Rerank up to eight intact records totaling at most 256 IDs. Later rounds can rescore the last pool. The separate [event cell](../dev_slm_liquid/v7/event.py) replays visible episodic records in effective-time order. Use procedural or semantic records for controls that should have no event channel.
- [Read controls](../dev_slm_liquid/v7/policies.py) offer `Options(policy="rows")`, `Options(policy="starts")`, an optional blend and single-prompt final-only intervention. Learned reads are the default. `fixed_query=True` freezes candidate queries and term expansion. `group=True` separately corrects scores for exact repeated assertions sharing an origin. Neither experimental option is enabled by default.
- [Trainer](../dev_slm_liquid/v7/train.py) supports full-gradient accumulation over isolated episodes. Pass `(ids, shifted_targets, boundary, book)` tuples to `microbatch`, then call `update` once. Use −100 for masked targets. Save only at a complete update, with the caller’s stream cursor and library version. The engineering optimizer uses split Muon and AdamW, a fixed learning rate and EMA. A production schedule and audited population of development streams remain separate work.

## RTX 3080 measurements

Windows, driver 610.88, PyTorch 2.9.1+cu130. BF16 autocast and FP32 parameters. Four tiny synthetic passages for book-enabled measurements. Throughput includes repeated forward and backward work, retrieval and optimizer updates. It excludes export, reload and corpus preparation.

| Live IDs / rounds / evidence IDs | Positions per update | Timed updates | Positions/s | Peak allocated MiB | Peak reserved MiB |
|---|---:|---:|---:|---:|---:|
| 256 / 2 / 0 | 256 | 1 | smoke | 1,522 | 1,812 |
| 256 / 2 / 64 | 256 | 1 | smoke | 1,530 | 1,784 |
| 512 / 4 / 128 | 16,384 | 3 | 1,421 | 1,888 | 2,100 |
| 1,024 / 6 / 256 | 16,384 | 6 | 1,864 | 2,050 | 2,210 |
| 512 / 4 / 128 stress | 512 | 100 | 1,099 | 1,626 | 1,894 |

The three longer probes used 10 warm-up and 100 timed microsteps each. The accumulated settings included four extra microsteps in their timing windows. The maximum case completed its next full update before saving. During that check the restored batch, terms, retained IDs, loss and final probabilities matched exactly. Peak allocated memory including the second model for recovery reached 2,877 MiB. The smallest board-free sample during timing was 6,821 MiB. Sampling cannot rule out transient pressure.

Two earlier checks caught problems. Saving at a partial accumulation boundary correctly failed, so recovery now finishes the update. CUDA accumulation into duplicate copy IDs produced a probability difference of 1.16e−10. The implementation now sums repeated IDs before scattering. The exact comparison remains in place.

### Reproduce

```powershell
python -m pytest tests/test_v7_model.py tests/test_v7_memory.py -m "not gpu"
python -m pytest tests/test_v7_model.py -m gpu
python -m dev_slm_liquid.v7.profile runs/v7/matrix.json
python -m dev_slm_liquid.v7.profile runs/v7/stress.json --probe stress
python -m dev_slm_liquid.v7.replay G:\dev-slm-v69i\reports
```

Use fresh output filenames. The [archive replay](../dev_slm_liquid/v7/replay.py) expects both original H and I JSON files from [the pinned revision](https://github.com/Renso0905/dev-slm/tree/ee1b16e2fc6e02a0bb190067660d15793ff2439c/reports). It reproduced 9/12 joint passes in each from group masks. This verifies the historical decisions independently of v7 performance.

**Limits for the next assessment.** The single-sequence implementation processes multiple episodes serially. The stress probe used 512 positions per update. The longer `--probe sustain` option with 100 accumulated updates of 16,384 positions has not run. Rebuilding dense keys and replaying events per turn will become expensive with large books. Before a development run, measure that cost on a representative scoped library, check throughput with larger batches, freeze the data and measurement plan, and compare learned retrieval against supplied supports on fresh worlds.
