# Bi-Liquid BACA v4 at 2M

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [v3 D](BI_LIQUID_V3.md) · [Evidence reader](../dev_slm_liquid/binding.py) · [Comparison](../dev_slm_liquid/compare_v4.py) · [Tests](../tests/test_liquid_v4.py)

The development question is whether a model can follow a person → item → color path in one request, including when the item names change. A correct answer should follow a change of ownership and survive an unrelated edit. The model receives only the prompt and the authorized records. There is no parser, gold intermediate, relation label or list of alternatives in the reader.

## Parameter budget

| Arm | Inference weights | Total registered parameters |
| --- | ---: | ---: |
| Unified (U) | 1,968,936 | 2,083,624 |
| BACA v3 D (D) | 1,993,864 | 2,108,552 |
| BACA v4 (V4) | 1,998,077 | 1,998,077 |

The three arms start from identical shared inference tensors. V4 adds 4,213 weights to D. The role projection uses 1,024, pooling uses 32, address and payload projection use 1,536, the state transform uses 1,024, the context gate uses 512 and five scalar controls use 85. This leaves 1,923 parameters under two million. The count excludes transient states and optimizer buffers.

V4 drops the unused MTP and JEPA heads after initializing the original backbone. All three comparison arms train with the same next-token likelihood. V4 rejects requests for those auxiliary objectives. The full auxiliary-loss developmental training recipe therefore cannot be used unchanged. Existing v2 and v3 defaults and checkpoint schemas are preserved.

## Reading evidence

1. **Separate memory lifetimes.** Fork A retains v3's observation clock, scoped bank and prompt state. Fork B builds a temporary 32 × 16 matrix for each encoded batch row and chunk. It operates only on visible pointer sources. Replacing or revoking a pool requires fresh encoding. A read never publishes retrieved evidence to a session bank. With no eligible pointer sources the reader falls back to the original path.
2. **Record pooling.** Concatenate the existing two 16-dimensional contextual pointer keys. Learn a scalar pooling weight per token inside its episode and fact boundary. Each record contributes a normalized 16-dimensional address and a bounded 32-dimensional payload. Combine their outer products in parallel from zero, scaled by the inverse square root of the number of records. Each record has one vote regardless of its length.
3. **Directional roles.** Project the token features to left and right roles. Within a record, score distinct IDs using their scaled cosine similarity. Forward and reverse reads normalize the affinity matrix and its transpose separately, with a null action in each row. A query gate mixes them. This supports soft reverse lookup without asserting a mathematical inverse or universal transitivity.
4. **Identity between passes.** Each input position carries a distribution over evidence positions. At the next pass its mass transfers to occurrences of the same token ID in other records of that pool. A gate blends this with a fresh query. The identity join survives consistent token renaming. The learned roles still depend on contextual features. Shared punctuation and subwords can create distracting joins, and multi-token names have no guaranteed resolution.
5. **Context and support.** A 32-channel state carries selected features between passes. A learned transform and a multiplicative query gate modify those features. The result mixes with a matrix read and enters D's symbol and memory routers. The target distribution also biases memory attention. Low or diffuse support can increase the null score. The model must learn how to express uncertainty. This feature channel has no predefined semantics such as danger or permission.

The new state is local to each query position across depth. The checkpointed loop passes it alongside the original 32-channel reader state. No answer token enters a prompt write. The matrix and graph are temporary encoded evidence, with quadratic storage in pool width for the pairwise maps. The default comparison uses 96 memory positions and four passes. MESU keeps the new binding weights frozen.

## Running the comparison

Use a fresh output location for each invocation. The initializer and comparison refuse to replace existing artifacts.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
& $py -m dev_slm_liquid.runtime $tok checkpoints/v4-repeat/initial.pt --v4 --gain 0.125
$folder = 'checkpoints/v4-repeat/screen'
& $py -m dev_slm_liquid.compare_v4 $tok $folder --seed 1701 --steps 200 --size 8 --worlds 120 --device cuda
& $py -m dev_slm_liquid.probe_v4 $tok $folder --worlds 120 --device cuda
```

The standalone initializer is optional. The comparison builds all arms from scratch and checks the shared inference tensors. It saves evaluation snapshots U.pt, D.pt and V4.pt. These omit optimizer state. Use `dev_slm_liquid.compare_v4.restore(folder, "V4", device)` with a pathlib Path for a trained snapshot. Use `runtime.load_initial(path, "BACA", gain=0.125)` for a pristine checkpoint.

During training, alternate owner and item continuations. The text through the predicted word must appear verbatim in a supplied record. The loss scores that word and a newline. Training excludes derived answers, inverse examples, missing-link targets and edits. This exercises visible copying and asks for zero-shot transfer to the composed question. The earlier [Phase 1](SUPPLIED_EVIDENCE.md) included composition and missing-link examples during training, so its scores cannot serve as matched controls for this run.

The comparison checks stream digest, input positions, evidence tokens, targets, steps, batch size, seed, tokenizer and Core depth. It runs the same free-response development evaluator on all snapshots and writes comparison.json. The guided diagnostic supplies two prompt templates and uses the model's own first answer. It doubles the calls. The no_liquid condition suppresses the Fork A prompt event while the supplied evidence reader remains active. No external benchmark, sealed evaluation, pretrained weights or existing training run is used.

The separate probe writes binding_probe.json. It measures numerical matrix rank and counts ownership edits with a Frobenius norm change greater than 1e-5. It then disables the cross-record bridge, reverse read or support adjustment one at a time at fixed weights. These are inference interventions. They do not measure how those mechanisms affected learning. An answer change can be wrong, so check both-correct counts alongside the state measurements.
