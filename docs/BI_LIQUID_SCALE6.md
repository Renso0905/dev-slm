# Unified BACA at 2M and 6M

This [issue #60](https://github.com/Renso0905/dev-slm/issues/60) experiment scales the [original Unified BACA](UNIFIED_LIQUID.md) with its default version 2 event cell. Both models start with random weights. The 6M tier is opt-in. The default, v4.9 exports, v6.0 bundles and historical checkpoints remain unchanged.

## Results

The 6M model predicted held-out story tokens more accurately in all three pairs. Neither size solved a full conditional group. The simpler wheel task also remained near zero. These runs support a gain in short continuations and give no evidence of better independent reasoning.

| Measure across three seeds | Original 2M | Balanced 6M |
| --- | ---: | ---: |
| Fresh story loss, nats per token | 2.633 | 2.399 |
| Next token, out of 49,152 | 23,295 (47.39%) | 24,686 (50.22%) |
| Both next tokens, out of 768 | 115 (14.97%) | 145 (18.88%) |
| Memory loss with matching pages | 3.019 | 2.777 |
| Memory loss with swapped pages | 3.237 | 3.006 |
| Strict wheel pairs, out of 432 | 7 | 4 |
| Conditional groups, out of 36 | 0 | 0 |
| Median training time | 223.6 s | 216.6 s |
| Peak allocated GPU memory | 480.3 MiB | 719.5 MiB |

Both sizes made better use of matching history than swapped history in every seed. The drop in loss was similar at both sizes. The reasoning probes used the neural model alone, without the episodic reader or copy pointer. The 12 conditional groups repeat across three seeds. Even accepting only the answer tokens and ignoring newlines gave zero complete groups.

The [scorecard](../reports/bi_liquid_scale6.json) records fingerprints for the six final checkpoints and training streams and per-seed results. All six evaluations reproduced exactly after reloading the weights. Timings come from one RTX 3080 with PyTorch 2.9.1+cu130 and include some overlap with other work. They do not establish a speed advantage.

## Capacity

The budget counts every inference parameter once, including tied embeddings. The Core receives 27.3% of the increase. The remaining 72.7% goes to shared vocabulary, input and output processing, memory and control. The three Transformer stages each grow by roughly a million weights.

| Component | Original 2M | Balanced 6M |
| --- | ---: | ---: |
| Tied embedding and projection | 540,929 | 1,114,625 |
| Input block (Prelude) | 401,024 | 1,392,768 |
| Shared recursive Core | 462,048 | 1,554,688 |
| Output block (Coda) | 396,928 | 1,385,600 |
| Copy and span pointer | 17,155 | 34,307 |
| Episodic projections and controls | 65,922 | 197,378 |
| Working memory | 78,273 | 212,769 |
| Liquid event cell | 23,648 | 92,352 |
| Loop controls and remaining norms | 6,657 | 13,314 |
| **Inference parameters** | **1,992,584** | **5,997,801** |
| Including optional training heads | 2,107,272 | 6,456,553 |

The model width doubles from 256 to 512, the embedding rank from 64 to 128, and query and key/value heads from 4/2 to 8/4. The attention head dimension stays at 64. Relational heads increase from one to two, each with 64 symbols instead of 32. The feed-forward width grows from 256 to 384 in all three blocks. In the Core, 64 pairs, 32 groups of four and 16 groups of eight cover the 384 channels. Entry adaptation rank rises from 8 to 12.

The memory key grows from 128 to 192. Working memory grows from 64 to 96 channels with six heads and a 144-wide feed-forward layer. Event state grows from 32 to 64 channels and retains the four time scales. The 32-dimensional context codes and the eight-slot bank policy remain fixed. The gate maps each code into the wider state. External episodes and transient states are separate from the parameter budget.

## What the comparison measures

The [protocol](BACA_6M_PROTOCOL.md) uses seeds 1701–1703. Each fit sees the same 1,536 updates as its paired model, with 16 filtered story and 16 forward game windows per batch. All 49,152 windows are 60 tokens wide. There are 1,440 ordinary updates with 59 targets per window and 96 memory updates with 35 targets per window. Both sizes get 2,826,240 next-token targets per seed. The 8,192-token vocabulary and four passes are fixed. This matches data and updates. It allows compute to vary with width.

The memory updates supply two earlier ten-token pages from the same window and score a continuation after a five-token prefix. A second event becomes visible after ten more tokens. The pointer scores vocabulary, single-token copy and span actions. All inference parameters are in the optimizer. The optional multi-token and JEPA heads are outside the optimizer and objective. No external weights, derived-answer labels or task-specific entailment supervision are used. The external benchmark stays sealed.

The fresh story panel contains 256 held-out windows with 64 targets each. The same examples recur across seeds. Two-token continuation feeds the first greedy prediction back after a 32-token prefix. The memory control swaps earlier pages between stories and holds the query, events and targets fixed. It checks use of supplied history. It cannot establish persistent recall or revision. The wheel test requires both opposite answers and their newlines. Each conditional group requires eight correct answers across four wordings, 32 predictions in total.

These runs train a full original BACA from scratch. The [v6.0 width study](BI_LIQUID_V6.md) continued a previously trained independent Core with frozen outer layers and a separate protected reader. Its prior experience, trainable parameters and training objective differ. Comparing these results cannot isolate the effect of balanced scaling versus widening only the Core.

## Reproduction

Use the project Python environment and the tokenizer and filtered cache from [v6.0](BI_LIQUID_V6.md). Use a fresh output directory. The tokenizer and filtered story cache are hash-checked. The evaluator checks the training stream, seed, full model fingerprint and parameter count. The scorecard contains all three pairs. Datasets and checkpoints stay local.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/scale6-repeat'
$inputs = @($tok, $cache, $out)
python -m dev_slm_liquid.scale6 @inputs
python -m dev_slm_liquid.scale6_eval @inputs
python -m dev_slm_liquid.scale6_eval @inputs --dest "$out/report.json"
```

For a fresh initialization without training, use `python -m dev_slm_liquid.runtime $tok "$out/initial.pt" --size 6M --gain 0.125`. The training script saves final weights with the matching configuration. For example, to load a trained model on CPU and inspect its next-token predictions, use the following.

```python
from pathlib import Path
import torch
from dev_slm_liquid.scale6 import restore
from dev_slm_liquid.supplied import load

tok = load(Path("shards/dev500m_v3_v8k/tokenizer.json"))
model = restore(Path("checkpoints/scale6/1701.6M.pt"))
ids = torch.tensor([tok.encode("The little boy")])
with torch.inference_mode():
    logits, _, _ = model.forward_logits(ids, num_loops=4)
print([tok.decode([i]) for i in logits[0, -1].topk(5).indices.tolist()])
```
