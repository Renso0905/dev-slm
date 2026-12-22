# Bi-Liquid BACA v6.0 · Comparing 3M (Continued) and 5M (Core Only)

[Bi-Liquid BACA model index](BI_LIQUID_BACA.md)

**The larger Core improved story prediction in all three seeds. We saw no consistent advantage on independent reasoning.** On the primary test, 5M solved 20 of 36 groups and the continued 3M baseline solved 21. The model sizes shared 19 successes. Each matched or beat the common starting score of 18. The identity of the starting checkpoint mattered more than the width increase. Keep 3M as a reasoning reference and 5M as a language candidate. This experiment provides little reason to scale the same update to 10M for reasoning.

## Matched results

| Condition | New groups /36 | Earlier orders /36 | #93 fresh orders /36 | Earlier wheel pairs /432 | Fresh story loss | Next token | Next two /768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v5.9 — 3M (Balanced) · #93 | 18 | 20 | 21 | 426 | 6.793 | 27.14% | 17 |
| v6.0 — 3M (Continued) | 21 | 21 | 21 | 424 | 6.354 | 33.32% | 41 |
| v6.0 — 5M (Core Only) | 20 | 22 | 21 | 428 | 5.996 | 38.08% | 47 |
| 3M shuffled | 0 | 0 | 0 | 425 | 6.347 | 33.49% | 40 |
| 5M shuffled | 0 | 0 | 0 | 418 | 5.988 | 38.13% | 46 |

| Seed | Start → 3M → 5M on new groups /12 | Gains / losses at 5M vs 3M | Fresh story loss at 3M → 5M |
| --- | ---: | ---: | ---: |
| 1701 | 0 → 0 → 0 | 0 / 0 | 6.282 → 5.925 |
| 1702 | 10 → 11 → 11 | 1 / 1 | 6.284 → 5.918 |
| 1703 | 8 → 10 → 9 | 0 / 1 | 6.496 → 6.145 |

On the new problems, requiring both the answer and a newline left the 3M and 5M totals unchanged. The frozen reader received every record and scored zero correct first words across all three seeds. Query-only decoding solved zero opposite pairs. Uniform pooling solved zero complete groups. The successful Core runs used evidence in this task family. The two unpracticed word orders and entirely new cue words still gave zero complete groups at both widths.

| Passes | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| 3M complete groups, summed over wordings /144 | 12 | 52 | 90 | 88 |
| 5M complete groups, summed over wordings /144 | 11 | 36 | 88 | 84 |

Additional computation helped up to four passes on this probe. Eight passes reduced the total at both widths. This sweep uses fixed depths. The model did not choose how long to reason.

On fresh stories the larger Core predicted 18,717 of 49,152 next tokens correctly, up from 16,376. Rotating targets across stories reduced those counts to 3,873 and 3,902. The other two panels also favored 5M on loss, from 6.533 to 6.163 on confirmation and 6.650 to 6.295 on audit. The two-token result is a short continuation test. Neither model produced a correct color and object phrase in 288 trials. Neither gave the expected abstention on any of 576 unsupported cases or a complete correct answer on any of 432 supported cases. The plain-text format itself remains a possible obstacle.

As a post-hoc check, we zeroed the output connections of all 2,752 new units in a disposable copy of each trained 5M model. Story accuracy fell from 38.08% to 28.14%, while the reasoning total moved from 20 to 19. The new units contribute to prediction. Removing them after training also disrupts adaptation elsewhere, so this check cannot replace the paired baseline.

All 12 fits scored 24/24 on stable and revised memory pairs before and after training, with 0/24 in each blank control. We published the revisions halfway through each fit. The three frozen parents reached the maximum on all 15 standard memory checks, including 256/256 at capacity. Median training time on the RTX 3080 was 37.6 seconds at 3M and 36.6 seconds at 5M in the coherent arms. Peak allocations were 282 and 392 MiB respectively. The small timing difference does not establish a speed advantage.

## Design

This [issue #60](https://github.com/Renso0905/dev-slm/issues/60) pilot follows the [balanced study](BI_LIQUID_BALANCE.md) and the [v6.0 protocol](BACA_V6_PROTOCOL.md). Both sizes continue the same three internally trained checkpoints. At each seed, the 3M and 5M arms share their initial function. The script checks logits within tolerance and exact greedy tokens on a batch. We kept the same 192-dimensional state, local features, learned context matching, four recurrent passes and shared frozen language layers. The only architectural change is the width of the shared recurrent feed-forward update. Added units get random input weights and zero outgoing weights. Every new outgoing column became active during training.

| Budget | Preserved parent | Trainable Core | Total entries | Update width |
| --- | ---: | ---: | ---: | ---: |
| 3M | 2,456,283 | 426,784 | 2,883,067 | 256 |
| 5M | 2,456,283 | 2,543,072 | 4,999,355 | 3,008 |

The parent includes 2,009,665 neural parameters and 446,618 lexical table entries, counted once. External episodes remain separate. A caller explicitly chooses the protected memory path or the independent Core. The neural tests use plain causal text without a reader call, pointer, answer options, rule labels or gold prefixes. Automatic routing and adaptive stopping remain open.

Each of 12 fits used 1,536 updates with 16 story and 16 game windows per update. Each window contributes 59 next-token targets. The total is 2,899,968 targets per fit, split evenly. Both widths share each exact stream, verified by its digest. The shuffled control swaps outcomes between opposite games, preserving their joint observations, earlier single-cue practice and stories. This breaks consistency within a game. The Core learns only from next-token prediction on forward observations and verified filtered text. We used no external weights or task-specific entailment supervision. The external benchmark stayed sealed.

We used fresh fused AdamW, learning rate 0.001, weight decay 0.01, gradient clipping at 1, 24 warmup and 96 decay steps with BF16 autocast. The token and update budgets match. The wider model does more arithmetic. Some evaluation and tests ran concurrently, so timing is descriptive. Peak allocations are PyTorch training allocations, excluding other processes and CUDA runtime overhead.

### Reading the scores

Each group tests four questions about a rule in two opposite worlds. The evidence is a set of moves on one three-word cycle. The question asks for a move on a different cycle. The correct answer never appears in the prompt. Opposite worlds have the same question and token counts but require different answers. To earn one point, the model must get all eight answers right in each of four vocabulary renderings, 32 answers in all. Strict scoring also requires a newline after each answer. The new test permutes existing confirmation cases. It measures sensitivity to presentation within a known task family. The same 12 groups recur across seeds, so the 36 scores are correlated.

We replayed the 19 earlier panels and added four new ones. The reader control received both the prompt and all six pages. The question-only control saw only the last three tokens. The uniform control replaces learned context matching with cumulative pooling. For each panel the [scorecard](../reports/bi_liquid_v6.json) lists correct first tokens out of 96, opposite pairs out of 48, complete groups out of 12, strict groups out of 12 and newline count out of 96. The depth sweep sums each rendering separately. The primary result intersects solved group IDs across wordings.

Each story panel has 256 windows and 16,384 next-token targets, evaluated by all three seeds. The fresh panel follows the original held-out, confirmation and audit blocks. We skipped the full earlier training pool and verified that none of the 54,272 training or held-out windows share a 60-token prefix. Two-token continuation uses a 32-token prefix, then feeds the model's first prediction back in. The evidence and phrase diagnostics serialize six records and a question as plain text. Exact answers require a newline. This changes the interface from the older reader-based tests.

## Reproduction

Use the project Python environment and the verified tokenizer, v4.9 parent export, #93 balanced Core directory and filtered document cache from the [previous study](BI_LIQUID_BALANCE.md). Use a new output directory. Checkpoints, data and episodic memory stay local. Hardware and training nondeterminism can change the results.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/v6-repeat'
$inputs = @($tok, $root, $balanced, $cache, $out)
python -m dev_slm_liquid.v6_train @inputs
python -m dev_slm_liquid.v6_probe @inputs
python -m dev_slm_liquid.v6_eval @inputs --prior
python -m dev_slm_liquid.v6_eval @inputs
python -m dev_slm_liquid.v6_report @inputs --dest "$out/report.json"
```

Each bundle embeds the parent and learned Core. It reloads on CPU with the parent frozen. Use the matching tokenizer separately. For example, this loads one seed for inspection.

```python
from pathlib import Path
import torch
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v6 import BACA6

tok = load(Path("shards/dev500m_v3_v8k/tokenizer.json"))
system = BACA6.load(Path("checkpoints/v6/1702.5M.mixed.pt"))
ids = torch.tensor([tok.encode("The little boy")])
print(tok.decode(system.generate(ids, steps=4)[0].tolist()))
```
