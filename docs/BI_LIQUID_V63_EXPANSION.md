# Bi-Liquid BACA v6.3 — 6M (Variable Depth)

[Model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [3M parents](BI_LIQUID_V63_RESCUE.md) · [v6.2 training recipe](BI_LIQUID_V62.md) · [Inference reference](BI_LIQUID_V63_PREFLIGHT.md)

## Question

How much of each 3M control's conditional reasoning survives expansion to 6M? The six controls passed the matching-attention criterion after formats and again after balanced practice. They solved 63/72 primary groups and 506/576 reordered groups. All six control endpoints enter this study.

## Results across six training seeds

**The two-pass reference cleared all five development thresholds.** Four passes at the same gain recovered six more primary groups and 52 more reorders, with identical wheel totals. The [scorecard](../reports/bi_liquid_v63_expansion.json) includes all six runs and the four evaluation settings.

| Model | Passes | Input gain | Story accuracy | Loss | Primary /72 | Reordered /576 | Wheels /864 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3M control parent | 4 | — | 26.75% | 6.827 | 63 | 506 | 834 |
| 6M Variable Depth, primary | 2 | 0.625 | 44.65% | 2.785 | 52 | 414 | 847 |
| 6M Variable Depth | 4 | 0.625 | 44.81% | 2.777 | 58 | 466 | 847 |
| 6M Variable Depth | 2 | 1 | 44.98% | 2.762 | 40 | 332 | 828 |
| 6M Variable Depth | 4 | 1 | 45.08% | 2.756 | 48 | 386 | 837 |

At two passes the models kept 46 of their parents' 63 primary groups, lost 17 and added six. They kept 361 of 506 reorders, lost 145 and added 53. The seventh story block yielded 41.04% accuracy and 2.989 nats. The preflight's eight further orders yielded 413/576. Every reader passed 24/24 stable and 24/24 changed memory pairs before and after revision, with zero blank hits.

### Where reasoning changed

The three numbers in each reasoning column are the 3M parent, the 6M model at two passes and the same model at four passes. Both 6M settings use 0.625 input gain. Attention is the percentage on matching outcomes at two passes.

| Seed | Reader | Attention | Primary /12 | Reordered /96 | 6M wheels /144 at both depths |
|---|---|---:|---:|---:|---:|
| 6301 | 1701 | 72.0% | 9 → 11 → 11 | 72 → 87 → 88 | 135 |
| 6302 | 1701 | 52.7% | 10 → 9 → 10 | 88 → 72 → 81 | 144 |
| 6303 | 1702 | 49.4% | 12 → 10 → 10 | 96 → 78 → 78 | 144 |
| 6304 | 1702 | 51.7% | 12 → 9 → 9 | 94 → 72 → 70 | 136 |
| 6305 | 1703 | 50.4% | 11 → 8 → 11 | 85 → 62 → 88 | 144 |
| 6306 | 1703 | 55.5% | 9 → 5 → 7 | 71 → 43 → 61 | 144 |

All six models kept more than 40% matching attention. Seed 6306 still fell from nine primary groups to five at two passes. The two 1703 descendants account for 44 of the 52 extra reorders at four passes. Median single-prompt throughput on the RTX 3080 was 111.6 predictions/s at two passes and 103.8 at four. Two passes gave about 7.5% more predictions per second in this measurement.

### Two or four passes on new examples?

After inspecting the first comparison, we fixed input gain at 0.625 and checked both depths on an eighth disjoint story block and eight new permutations (634100–634107). The [follow-up scores](../reports/bi_liquid_v63_expansion_check.json) favor four passes again. They yielded **465/576** reorders versus **416/576** at two passes, with 41.42% versus 41.32% story accuracy and 2.962 versus 2.970 nats. These are new examples of the same rule families from the same six checkpoints. Four passes are the stronger accuracy setting here. The advantage depends on the lineage, with 40 of 49 net extra groups coming from reader 1703.

### Exploratory transfer

After observing successes on seed 6301, we checked eight further demonstration permutations (633100–633107) using the same four splits. Each group here requires eight correct answers in a single wording. The primary reasoning panel requires all four wordings. BXA and BAX put the second cue first. Neither arrangement appears in the mixed game training stream.

| Surface | 3M /72 | 6M two passes /72 | 3M further orders /576 | 6M further orders /576 |
|---|---:|---:|---:|---:|
| Familiar | 69 | 60 | 554 | 479 |
| Held-out game cues | 0 | 1 | 6 | 4 |
| BXA | 4 | 6 | 21 | 38 |
| BAX | 0 | 1 | 4 | 6 |

Both 1701 descendants accounted for every 6M BXA and BAX success. Seed 6301 alone contributed 33 of 38 additional-panel BXA successes. The 3M parents also solved some unfamiliar orders. Evidence for transfer across lineages remains weak.

## Training and evaluation plan

- Pair training seeds 6301/6302 with reader 1701, 6303/6304 with 1702 and 6305/6306 with 1703. The pairs share frozen readers, wheel ancestors and the initialization of the newly added weights. We have three lineages and six continuations.
- Load the final 3M control Core for each seed. Check its fingerprint, the protected reader and the filtered story pool. Verify logits within the v6 tolerance and both greedy tokens exactly on the first batch at four passes. Freeze all six starts, streams and schedules before fitting.
- Reuse the v6.2 Variable Depth width of 1,278. Each bundle has 5,992,697 entries, including 3,536,414 trainable parameters. Each seed supplies its own games and a shuffled schedule with 512 updates each at two, four and six passes. Each of the 1,536 updates includes 16 game and 16 story windows with 59 targets each. This adds 2,899,968 targets per model, or 17,399,808 across the six runs.
- Use the existing BF16 continuation with fused AdamW, peak rate 0.001, weight decay 0.01, 24 warmup steps, 96 cooldown steps and gradient clipping at 1.0. Check protected memory before and after the midpoint revision, active expansion weights and the exported bundle on reload.
- Score the final checkpoint at **two passes and 0.625 input gain** for every seed. Report four passes at that gain and two and four passes at full gain as diagnostics. Keep the same inference setting across seeds. Compare solved group identities to each actual 3M parent at four passes.
- Apply the [historical development thresholds](BI_LIQUID_V63_PREFLIGHT.md) at twice the sample count. Require at least 43,746/98,304 fresh story hits, mean loss at most 2.80 nats, 42/72 primary groups, 324/576 reorders and 840/864 strict wheel pairs. Separately report how many seeds retain more than 40% matching attention on the original monitor, the per-seed reasoning scores and protected memory results.
- Check the selected setting on the seventh story block and eight further demonstration orders from the preflight, plus held-out cues and word orders. These are previously used development panels. Time the same 63-token prompt at two and four passes with batch size one, synchronized greedy prediction and no KV cache.

This experiment measures the combined effect of expansion and continued training. Isolating the depth schedule would require paired fixed-depth training on these parents. The default remains [Bi-Liquid BACA v6.0 — 6M (Balanced)](BI_LIQUID_V6_BALANCED.md).

## Reproduction

Use the same tokenizer, filtered cache, v4.9 reader directory and completed matcher study directory as in the [3M protocol](BI_LIQUID_V63_RESCUE.md). The latter contains `summary.json` and all six `<seed>.control` directories. Choose an unused output directory and scorecard filename.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/expansion-repeat'
python -u -m dev_slm_liquid.v63_expand $tokenizer $cache $v49 $rescue $out --preflight
python -u -m dev_slm_liquid.v63_expand $tokenizer $cache $v49 $rescue $out
python -u -m dev_slm_liquid.v63_expand_eval $tokenizer $cache $v49 $rescue $out "$out/scores.json"
python -u -m dev_slm_liquid.v63_expand_check $tokenizer $cache $out "$out/scores.json" "$out/check.json"
```

The [trainer](../dev_slm_liquid/v63_expand.py) writes a plan and one bundle with a JSON log per seed. The filename and log field `training_seed` identify the continuation. The v6.2 bundle schema retains the reader's original `seed`. The [evaluator](../dev_slm_liquid/v63_expand_eval.py) checks both identities and replays the 3M scores before comparing weights.

For example, load training seed 6301 at the primary inference setting with the existing v6.2 reader and the fixed-gain helper. Its gain argument counts eighths. The ordinary bundle generation path still defaults to four passes at full gain.

```python
from pathlib import Path
import torch
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_gain import path

bundle = Context6.load(Path("checkpoints/expansion/6301.v63.depth.pt"))
model = path(bundle, 5)

@torch.inference_mode()
def predict_next(prompt_ids):
    """Accept a batch of tokenized CPU prompts and return one greedy ID per row."""
    hidden = model.forward_hidden(prompt_ids, num_loops=2)[0]
    return model.embedder.project_logits(hidden[:, -1]).argmax(-1)
```
