# Bi-Liquid BACA v6.0 — 6M (Balanced)

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md)

This [issue #60](https://github.com/Renso0905/dev-slm/issues/60) variant expands the shared v5.9 — 3M (Balanced) parent from the [v6.0 width study](BI_LIQUID_V6.md). It keeps the two explicit paths for neural prediction and protected memory. The original v6 bundles and training defaults remain available.

## What changed in the results

The balanced model improved short story continuations in all three seeds. It lost seven conditional groups relative to the continued 3M baseline. All seven losses in the aggregate came from seed 1702. The [scorecard](../reports/bi_liquid_v6_balanced.json) records each run and its controls.

| Measure across three seeds | v6.0 — 3M (Continued) | v6.0 — 5M (Core Only) | v6.0 — 6M (Balanced) |
| --- | ---: | ---: | ---: |
| Fresh story loss, nats per token | 6.354 | 5.996 | 2.741 |
| Next token, out of 49,152 | 16,376 (33.32%) | 18,717 (38.08%) | 22,253 (45.27%) |
| Both next tokens, out of 768 | 41 (5.34%) | 47 (6.12%) | 99 (12.89%) |
| Strict wheel pairs, out of 432 | 424 | 428 | 420 |
| New conditional groups, out of 36 | 21 | 20 | 14 |
| New groups per seed, 1701 / 1702 / 1703 | 0 / 11 / 10 | 0 / 11 / 9 | 0 / 4 / 10 |

Each 6M run retained 24/24 stable and 24/24 revised memory pairs, with zero successes on blank controls. On the neural path, replacing learned matching with uniform pooling yielded zero complete groups, and prompts reduced to the question solved zero opposite pairs. No run passed the exact phrase, supported answer or abstention probes. The result gives no evidence of broad reasoning improvement.

The original 3M and 5M columns come from the [v6 scorecard](../reports/bi_liquid_v6.json). The comparison changes size and the scope of training together. Isolating allocation would require a Core-only 6M control. The separate Unified scaling study trained the original architecture from scratch with a different objective and token count.

## Where capacity goes

In the earlier 5M treatment, only three tensors changed shape. The recurrent input weight added 1,585,152 entries, its bias added 2,752 and the output weight added 528,384. Together they explain the entire 2,116,288 increase. The update widened from 256 to 3,008 hidden units.

Here the design target is roughly a quarter of the increase for each of the four stages that process ordinary text. This is a starting allocation. We have no estimate of an optimal split.

| Stage | Added entries | Change on the neural path |
| --- | ---: | --- |
| Tied vocabulary | 811,008 | Add a rank-96 table and projection to the existing rank-64 path. Reuse both for logits. |
| Input processing | 756,352 | Add one causal Transformer block after the frozen Prelude. |
| Recurrent Core | 787,456 | Widen the shared update from 256 to 1,280 with the 192-channel state and four passes unchanged. |
| Output processing | 756,352 | Add one causal Transformer block after the frozen Coda, before final normalization. |
| **Total increase** | **3,111,168** | **2,883,067 → 5,994,235** |

Each new block uses the existing 256-channel interface, four query heads, two key/value heads, rotary positions and a 728-wide SwiGLU. The vocabulary projection, new Core output columns and both residual outputs in each new block start at zero. This preserves the initial prediction and makes it possible to continue the internally trained 3M weights. The training script checks initial logits within tolerance and exact greedy tokens on the first batch. After training it checks every added output column for activity.

The original reader and shared layers stay frozen. Counted once, they contain 2,009,665 neural parameters and 446,618 lexical table entries. All 3,537,952 remaining parameters train, including the original 426,784 Core weights. The full bundle contains 5,547,617 neural parameters. External episodes are separate. Only the protected reader can access them.

## Evaluation protocol

Each seed uses the same pre-continuation checkpoint as the original 3M and 5M runs. Starting from a finished 3M run would give this model an extra round of practice. The scripts check the model, tokenizer, filtered story cache, stream and held-out split fingerprints. Each fit sees 1,536 updates of 16 story and 16 forward game windows, totaling 2,899,968 next-token targets. AdamW, the learning-rate schedule, gradient clipping and the four passes match v6. Training compute varies.

The scorecard covers the mixed training condition. The optional shuffled condition uses the original v6 shuffled streams. No external weights, task-specific entailment labels or external benchmark results enter training. The reader revises one subject in each live bank halfway through training. Neural evaluations use free decoding without a bank, pointer or reader. One conditional group requires 32 correct answers across four wordings. The same 12 groups recur for each seed.

## Reproduction

Use the tokenizer, v4.9 reader directory, balanced #93 checkpoints and verified story cache from the [v6 study](BI_LIQUID_V6.md). Choose unused output paths. The evaluation command reloads the standalone bundles and recomputes the scorecard.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/v6-balanced-repeat'
$inputs = @($tok, $root, $balanced, $cache, $out)
python -m dev_slm_liquid.v6_balanced_train @inputs --arms mixed --seeds 1702 1701 1703
python -m dev_slm_liquid.v6_balanced_eval @inputs --arms mixed --dest "$out/report.json"
```

For CPU inference, supply the matching tokenizer and a local bundle.

```python
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v6_balanced import Balanced6

tok = load(Path("shards/dev500m_v3_v8k/tokenizer.json"))
system = Balanced6.load(Path("checkpoints/v6-balanced/1703.6M.mixed.pt"))
ids = torch.tensor([tok.encode("The little boy")])
print(tok.decode(system.generate(ids, steps=4)[0].tolist()))
```
