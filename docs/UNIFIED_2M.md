# Unified 2M model

Issue #36 combines the 8K recursive model, working memory, pairwise features, additive read steering, the three-output Coda and Prelude upgrades in one checkpoint. It starts from random weights. No curriculum, training run, store, optimizer state or benchmark result is part of initialization.

## Create or load the initial state

From the repository root in PowerShell, run this once to create a new checkpoint. The command refuses to overwrite a file.

```powershell
.venv\Scripts\python.exe -m dev_slm.model.initialize --seed 1701 --tokenizer shards/dev500m_v3_v8k/tokenizer.json
```

The default output is `checkpoints/unified_2m/initial.pt`. The summary records the seed, zero steps, zero tokens, parameter counts and SHA-256 of the named tensors. Supplying the tokenizer checks its reserved IDs and records its digest. The tokenizer remains separate. No shard or earlier checkpoint is read.

```python
from dev_slm.architecture import build_reader
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.tokenizer import DevelopmentalTokenizer

model, checkpoint = load_checkpoint_model("checkpoints/unified_2m/initial.pt")
tokenizer = DevelopmentalTokenizer.load("shards/dev500m_v3_v8k/tokenizer.json")
reader = build_reader(model, tokenizer, eval_loops=8)
```

For subsequent training, the architecture is `m3` and the tier is `M3-2M-UNIFIED`. The file contains the initial `model_state_dict`. The trainer's standard checkpoint import clamps the null bias by default. Load the state directly for the exact step-zero bias of 2.0. A fresh model can also be constructed with `build_model_from_tier("m3", "M3-2M-UNIFIED")`.

## Architecture and budget

The old 320-wide feedforward layers would put the combined model over two million inference parameters. The three SwiGLUs use 256 channels each. The residual stream stays 256 wide, embeddings stay 64 wide and the tied vocabulary has 8,192 entries. Local attention has four query heads, two KV heads and 48 rotary channels per 64-channel head.

| Component | Parameters |
| --- | ---: |
| Prelude, shared Core, Coda and final norm including Canon-A/C and G1 | 1,184,896 |
| Tied factorized embedding, projection, norm and gain | 540,929 |
| Rank-8 entry and context-gated LoRA | 28,160 |
| Sensory value residual and base depth attention | 513 |
| Episodic projections, null key, segment and bias parameters | 65,922 |
| Three rounds of shared working memory | 78,273 |
| Dynamic pairwise branch covering all 256 Core features | 17,504 |
| Rank-32 additive read steering | 25,600 |
| Prelude Canon-B on Q/K/V and Canon-D on gate/up | 4,096 |
| Loop input norm, additional depth queries, embeddings and exit gates | 5,888 |
| Rank-16 start/end pointers and three-way router | 17,155 |
| **Inference** | **1,968,936** |
| Three training-only MTP heads | 49,152 |
| Training-only register JEPA predictor | 65,536 |
| **Total** | **2,083,624** |

The Prelude keeps four causal convolution histories. Only the loop path normalizes its output. The raw output remains available for retrieval and auxiliary targets. Each of four depth-attention heads mixes the Prelude with up to four recent loop states. The eight loop embeddings start at zero and the per-channel exit gates at one. Loops 9–12 reuse loop 8's parameters. Pass an empty list as `depth_trace` to `forward_hidden` to record mean cosine change and relative update size after the Prelude and each loop.

The Core keeps one sensory and one 32-symbol relational value head. Its dynamic pairwise groups contain 48 pairs, 20 groups of four and 10 groups of eight. Additive query steering persists across loops within each call. Fact keys are pooled before the working-memory blend. The M4–M7 reader policy supports associative retrieval, grouped evidence, recursive reads and explicit journal sessions. A session opens only with a session path.

## Output and evidence

Use the reader's `generate` and `score_continuations` for the full distribution. The low-level `forward_logits` exposes only the tied vocabulary head. The eager reader merges identical emissions and updates every cache for each emitted ID. `reader.copy_trace` records generated actions and route probabilities in generate, token, span order.

- The router starts with biases (2, 0, 0). Without eligible sources generation gets all the mass. With isolated tokens only, span copying is disabled.
- The reader can copy one token or a contiguous 2–12 token span. Grouping records never joins their copy ranges. Hidden positions, control IDs including the caps marker, newline, padding and the null slot cannot be copied. The generator can emit control IDs.
- Pass an episodic store explicitly to `build_reader` for retrieval. For a local passage use `with reader.visible_passage(original_ids, visibility_mask):` around a read. This supplies a separate bounded pool for that read. Mark only visible passage tokens true. Exclude instructions, demonstrations, labels and answer choices. Journal corrections rebuild the history and retire old sources.
- The model uses exact sequence likelihood over all legal segmentations, including duplicate sources. Ignored labels and end markers break spans. Each action uses the source pool at its start. The trainer defaults to 128-token chunks for this tier. Token-level Self-RHO and frequency weighting are incompatible with this sequence sum. The auxiliary heads, deep supervision and retrieval loss remain available.
- The combined model uses eager execution. CUDA graph buckets for earlier tiers do not capture variable span commits or all four Prelude states. Existing checkpoints keep their previous paths.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest tests/test_unified_2m.py -m "not gpu"
.venv\Scripts\python.exe -m pytest tests/test_unified_2m.py -m gpu
```

These checks cover initialization, exact counts, optimizer partition, checkpoint round trip, source permissions, journal corrections, cached span replay, route normalization, brute-force path probabilities and derivatives, and synthetic backward passes. They measure implementation behavior only. Language quality and retrieval accuracy require training and separate evaluation.
