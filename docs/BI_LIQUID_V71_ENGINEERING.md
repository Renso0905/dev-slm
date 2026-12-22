# Bi-Liquid BACA v7.1 · 100M pre-training assessment

[Issue #138](https://github.com/Renso0905/dev-slm/issues/138) · [Frozen v7.0 revision](https://github.com/Renso0905/dev-slm/tree/40e48d61b541f45deb5c248572c14b2af1d15232) · [Step-zero scorecard](../reports/bi_liquid_v71_engineering.json) · [Tests](../tests/test_v71.py)

**v7.1 is ready for architecture review.** The new checkpoint starts from seed 7101, with exactly 100,000,000 unique parameters. The shared 8K input and output table counts once. Both files stayed byte-identical throughout the comparison. No optimizer step, development run, sealed evaluation or external pretrained weights entered this build.

## What changed

The [parameter ledger](../dev_slm_liquid/v71/spec.py) removes one of v7.0's five shared blocks, freeing 10,881,152 parameters. Four blocks now repeat at each reasoning round. The new components use 10,936,256 parameters. The net increase is 55,104. Same seed and size class do not imply identical starting weights or compute.

| New component | Parameters | Role |
|---|---:|---|
| Input and output refiners | 6,758,656 | Two independent causal attention blocks at width 512 with local depthwise convolutions and token-dependent residual gates |
| Compact recurrence | 2,228,864 | Four-token multiplicative features and a 256-channel residual state updated using a refreshed causal match each round |
| Directed binding | 1,312,768 | Project visible source, predicate and destination roles. Score direction and use a selected endpoint in the next query |
| Subject memory | 98,368 | A 32 × 16 matrix per active subject plus the existing 64-channel event dynamics |
| Controller | 12,288 | Pass quality, search, trust, state injection and four decision scores |
| Span decoder | 525,312 | End positions and a third route alongside vocabulary and single-token copying |

These are adaptations of earlier mechanisms. The full-width tied vocabulary remains in place of Balanced's additive low-rank expansion. The reader shares the prompt path. No legacy trained reader, lookup table, old task-specific solver or optimizer state is bundled. The architecture can still learn facts in weights. The goal of keeping factual information replaceable requires behavioral evidence after training.

## What the checks establish

| Same synthetic observation pair on both full checkpoints | v7.0 | v7.1 |
|---|---:|---:|
| Unique parameters | 99,944,896 | 100,000,000 |
| Changing only the second observation at time zero changes neural event state | No | Yes |
| Largest absolute probability change when a one-token budget admits neither record, versus an empty library | 0.0000039605 | 0 |

The [reader](../dev_slm_liquid/v71/model.py) now scores candidates before constructing any private state. Only admitted, active observations enter the event cell. Each observation has a write, and only elapsed time decays the previous state. Equal times use stable record IDs. Reconstructing a pack starts from empty state each round. The working slots can retain contributions from earlier admitted packs. Search terms and ranking can depend on the authorized candidate pool. Inspect the entire trace when attributing an answer.

On an RTX 3080 with BF16 autocast, one synthetic 1,024-position forward and backward pass with six rounds and 256 packed tokens produced finite gradients in all 172 parameter tensors. Peak allocated tensor memory was 942.8 MiB. This excludes optimizer state and sustained training. The CPU comparison reproduced step-zero probabilities exactly against fresh construction, both with and without a book. The bridge test restricts access to the second record until its endpoint is supplied. That checks the search mechanism. Autonomous discovery in a large unrestricted book remains unmeasured.

## Memory and decisions

- Use the original trusted [commit function](../dev_slm_liquid/v7/session.py) and scoped library. Only active versions enter a snapshot. A newer explicit version replaces the previous one. No prediction commits data.
- [Structured reading](../dev_slm_liquid/v71/memory.py) accepts visible `subject|relation|object` or `context|subject|relation|object` with unpadded fields and exact endpoint token matches. The pinned tokenizer encodes the separator as ID 365. Ordinary prose still uses retrieval, attention, copying and episodic writes. Free-text events use a first-token fallback address, so collisions are possible.
- Within the current pack a conflicting structured episodic observation stays pending until a second distinct record agrees. Two different cues changing together can switch to another branch. A unique visible context cue recalls its branch. This is a bounded heuristic. It depends on which records fit together and does not establish the independence of two sources. Use versioned corrections for authoritative changes.
- Each round can traverse one unused directed edge. A soft weighted read reaches the model and a discrete endpoint expands search. The trace reports fetched, packed, retained, pending and linked records. Keep it local.
- Default evaluation uses four rounds and soft pass selection. The learned read, row-weighted and per-start controls from v6.9I remain selectable. `adaptive=True` allows the controller to skip subsequent fetches and decide after at least two rounds. It can answer, clarify, abstain or continue. Exhausted continuation abstains. Clarification and abstention return an action to the caller. Scores are uncalibrated. The language loss alone does not establish the intended meaning of those actions.
- [Decoding](../dev_slm_liquid/v71/decoder.py) can emit a contiguous two- to four-token span inside one record version. Duplicate actions pool their probability. The loss sums compatible segmentations, excluding spans across ignored targets. `probabilities` returns the next-token marginal. Greedy generation selects a complete action within the remaining budget.
- [Curriculum controls](../dev_slm_liquid/v71/curriculum.py) expose balanced 2/4/6 depths, optional protected continuation, optional doubled matcher learning rate, early paired remapping, temporary row assistance and readiness window markers. At 2,304 steps the window covers 1,344–1,440 every four steps. Assistance fades from 0.75 after step 1,536 and reaches zero at 1,920. The schedule is inactive until explicitly used. It needs aligned training pairs and a separate experiment plan.

## Inspect or reproduce

Use the existing step-zero files where available. Both export and verification require fresh output paths. The v7.0 loader and trainer have a different schema.

```powershell
$tok = 'G:\dev-slm\shards\dev100m_v3_v8k_stage2\tokenizer.json'
$baseline = 'G:\dev-slm-v7\checkpoints\v7\initial.pt'
python -B -m dev_slm_liquid.v71.export $tok checkpoints/v71/new-initial.pt
python -B -m dev_slm_liquid.v71.verify $baseline checkpoints/v71/new-initial.pt runs/comparison.json
python -B -m pytest tests/test_v71.py -m "not gpu"
python -B -m pytest tests/test_v71.py -m gpu
```

```python
from pathlib import Path
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v71.export import restore
from dev_slm_liquid.v71.session import generate
from dev_slm_liquid.v71.spec import Options

model = restore(Path("checkpoints/v71/initial.pt"))
tok = load(Path("G:/dev-slm/shards/dev100m_v3_v8k_stage2/tokenizer.json"))
scope = Scope("demo", session="local", time=1)
with MemoryManager(tok) as db:
    commit(db, scope, [
        Record("log", "a", "episodic", "button|color|blue", "inspection"),
        Record("log", "b", "procedural", "blue|means|open", "manual"),
    ])
    reply = generate(model, db, scope, "button", options=Options(direction="forward"))
    print(reply.action, [r.get("edge") for r in reply.trace])
```

For the next assessment hold the book, prompt, target mask and depth fixed. Toggle `local`, `refine`, `working`, `episodic`, `evidence`, `search` and `spans` separately. Use `direction="off"`, `fixed_query=True` and `select_pass="last"` to isolate binding, query refresh and intermediate selection. Compare intact, replaced, reordered, withheld and distracting records. Report equal-token and equal-compute results separately. Any claim about learned reasoning, 7B parity or reliable clarification remains open.
