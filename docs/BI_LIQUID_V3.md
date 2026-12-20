# Bi-Liquid BACA v3 · Relational memory

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Cell and design](../dev_slm_liquid/relational.py) · [Mechanical tests](../tests/test_liquid_relational.py)

V3 is opt-in. The existing `scratch()` and initializer defaults still select v2. The combined design is **D**, with Fork B enabled by default in sessions as of [the supplied-evidence pilot](SUPPLIED_EVIDENCE.md). Use `fork_b=False` for isolated Fork A controls. A, B and C remain standalone. The four variants let a later experiment separate storage from routing. No trained accuracy or retention result is implied.

| Variant | State per slot | Core output | External query router | Inference weights |
| --- | --- | --- | --- | ---: |
| v2 | 32 | Entry residual | — | 1,992,584 |
| A | 32 | Relational symbols | — | 1,985,416 |
| B | 32 × 16 | Entry residual from addressed read | — | 1,996,936 |
| C | 32 × 16 | Relational symbols | — | 1,989,768 |
| D | 32 × 16 | Relational symbols | 32 → 128 | 1,993,864 |

These counts use the default controls. Optional learned address pooling adds 256 weights to B, C or D. The eight FP32 matrices together occupy 16 KiB. Traces, prototypes, outcome counts, journals, cached states and training activations cost additional memory. Each bank belongs to one scope. No transient matrix enters the model checkpoint.

## Write and read

At observation closure the visible device span supplies the address features. The span is measured in filtered token positions, so a register insertion does not move the subject. Unstructured observations use a mean. With `learned_pool=True`, a learned scoring vector pools the full observation for the address. The existing payload pool and isolated context cue remain separate.

For a normalized address k, read h = S k, then run the existing 32-channel BACA dynamics to obtain h′. Write S′ = S + (h′ − h) kᵀ. Reading k immediately gives h′. An orthogonal address is unchanged. Interference at another unit address q scales with kᵀq. A degenerate all-zero projection produces a zero key and no matrix update. Neither orthogonal learned keys nor bounded norms for arbitrary reads are guaranteed. `address_penalty()` exposes a squared cosine diagnostic for distinct addresses. It is not automatically added to training loss.

The speculative and confirmed paths both use the delta write. A slot retains a 32-channel habituation trace. Context selection, split confirmation, restoration and revocation still operate on the whole slot. Cached chunks wait for complete observations. The matrix does not advance during Core loops, decoding or option scoring.

Each Core pass in C and D projects its current token input through the shared key map and an identity-initialized query adapter. The normalized query reads a 32-vector. A zero-initialized 32 → 32 projection shifts the local relational symbol logits before softmax. The entry sensory values and key projections are unchanged by this direct operation. Later passes can still propagate its effects through the network.

## Optional external evidence

A D session with `fork_b=True` can also use the zero-initialized memory projection. It steers the dense query before normalization and the per-token live memory score when an encoded evidence pool is present. During selection the catalog first produces authorized BM25 and link candidates. Each candidate receives its reciprocal rank plus the change in dense cosine similarity between steered and unsteered queries. This happens before the 96-token budget is charged. At zero steering, selection preserves the existing order. The adjustment cannot introduce a record absent from the candidate list. Catalog search remains discrete. The memory router can receive gradients from neural memory scoring on explicitly supplied evidence batches.

## Build and load at step zero

From the experiment checkout, choose a fresh output path. The initializer uses exclusive creation.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
& $py -m dev_slm_liquid.runtime $tok checkpoints/example-v3/D.pt --arm BACA --v3 D --gain 0.125
& $py -m pytest -o addopts="" -q tests/test_liquid_relational.py
```

```python
from pathlib import Path
from dev_slm_liquid.runtime import load_initial

model = load_initial(Path("checkpoints/example-v3/D.pt"), "BACA", gain=0.125)
```

For an in-memory model, use `scratch("BACA", gain=0.125, design=V3(variant="D"))`. Use `runtime.Joint` for versioned joint snapshots. The original v2-only scorecard scripts assume a vector and the old residual projection. Their measurements are not v3 diagnostics. The Phase 1 batch loss accepts a v3 model explicitly.

MESU leaves address projection, query adapter, optional address pool and external router frozen. It owns the bilinear dynamics and the local output, totaling 16,480 weights in A, C and D, or 23,648 in B. The spectral audit still describes a single local cell update. It does not attribute the effects of changing addresses or future retrieval.
