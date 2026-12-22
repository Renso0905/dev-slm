# Bi-Liquid BACA v4 · Why ownership swaps rarely reached the answer

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Original v4](BI_LIQUID_V4.md) · [Trace](../reports/v4_readout_trace.json) · [Comparison](../reports/v4_readout_compare.json) · [Wording check](../reports/v4_readout_stress.json) · [Fresh examples](../reports/v4_readout_confirm.json)

The 200-update v4 screen trained on supplied, visible one-record completions. It never received a derived answer or a missing-link target. Every measurement below uses the same frozen seed-1701 checkpoint, four Core passes, and 1,998,077 parameters. All examples are synthetic development worlds. The external benchmark was untouched.

## Locating the failure

In the original 120 worlds, swapping ownership changed all 120 temporary evidence matrices. The mean Frobenius change relative to the original matrix norm was 3.01%. A change of any size can count, including a change unrelated to the part of the state used to answer the question.

At the last register, the fourth pass assigned just 1.38% of the routing mass to occurrences of the correct intermediate item. Tokens with links to at least two other positions received 24.15%. The final single-token pointer computes fresh scores from the decoder state and contextual source keys. It receives no explicit distribution over the entity path taken in the Core. Its route carried 99.9976% of first-action probability on average. The gap between the two most probable single tokens averaged 0.532.

Counterfactual replays keep the prompt and model weights fixed. The final column averages the largest absolute change in any single-token emission probability in each world. It includes vocabulary and copy mass, with duplicates combined. The intervention counts refer to the first greedy action. The evaluations below also require the model to emit the newline.

| Intervention | Changed actions / 120 | Mean maximum probability shift |
| --- | ---: | ---: |
| Swap all evidence | 2 | 0.01980 |
| Swap only the 32 × 16 evidence matrix | 1 | 0.00057 |
| Zero that matrix | 1 | 0.00060 |
| Remove only the cross-record identity links | 0 | 0.00060 |
| Replace only the final pointer sources with the swapped sources | 2 | 0.01982 |

The trace implicates both weak routing to the intermediate item and low sensitivity at the copy decision. It cannot establish why the optimizer learned this behavior or whether more training would resolve it.

## Optional change

[CopyPath](../dev_slm_liquid/copy_path.py) binds a fixed prior to an already authorized pool. It uses the visible prompt, token identities, record boundaries and v4's existing exact identity links. It sees no answers, candidate lists or relation labels. It neither trains weights nor writes session memory.

1. Weight prompt matches inversely by their cross-record occurrence count and normalize the strongest match to one. Each record receives its strongest match.
2. Propagate once across v4's normalized identity links, taking the strongest path into each record. Apply eight times the greater of direct and propagated support to the single-token copy logits.
3. Add four for a visible token immediately following a match of the final prompt token, respecting record boundaries. With `endpoint=True`, use this cue only if the last token is shared between records. Otherwise add eight times path support to tokens absent from the prompt with no cross-record matches.
4. Normalize only over valid copy positions. Generation, span scores, the route mixture, and the learned Core remain unchanged. Free decoding and candidate scoring use the same frozen prompt prior.

The strengths are engineering choices explored on development examples. The default model keeps its historical behavior. Activate the readout for a supplied batch or in a development session with the existing tokenizer, examples and scope.

```python
from pathlib import Path
from dev_slm_liquid.compare_v4 import restore
from dev_slm_liquid.copy_path import CopyPath
from dev_slm_liquid.session import Session
from dev_slm_liquid.supplied import load
from dev_slm_liquid.supplied_eval import cases, generate

folder = Path("G:/dev-slm-v4/checkpoints/baca_v4/screen_cuda")
tok = load(Path("G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json"))
model, stats = restore(folder, "V4", "cpu")
policy = CopyPath(endpoint=True)
answers = generate(model, tok, cases("base", 24), copy_path=policy)
# For an existing authorized development scope with a session ID
# session = Session(model, tok, scope, copy_path=policy)
```

## What changed

The original prompt ends in a shared token, so both policies use the same scoring rule on it. The first 120 worlds were used during design. Worlds 120–239 tested the first version and exposed its sensitivity to wording. The endpoint option was then tested on worlds 240–359. These are new indices from the same generator and vocabulary, with one checkpoint throughout.

| Result out of 120 | Original v4 | With copy path |
| --- | ---: | ---: |
| Correct on original prompt, worlds 0–119 | 32 | 113 |
| Changed answer after ownership swap | 2 | 113 |
| Correct on both ownership assignments | 0 | 108 |
| Changed answer after unrelated color swap, lower is better | 72 | 9 |
| Correct on both ownership assignments, worlds 120–239 | 0 | 107 |

On worlds 120–239, removing the cross-record join dropped paired correctness to zero. Keeping the join and removing the final-token cue gave 55/120. Using only the cue gave zero. Both baseline and first intervention had zero correct abstentions when either link was missing. With unfamiliar nouns, direct person-to-item answers remained weak at 17/120 in the original worlds.

| Both ownership assignments correct on worlds 240–359 | Frozen v4 | Copy path | With endpoint fallback |
| --- | ---: | ---: | ---: |
| The color for the doctor is | 0 | 103 | 103 |
| Which color belongs to the doctor | 0 | 0 | 103 |
| Which color belongs to the doctor? | 0 | 0 | 98 |

**Important limitation.** On worlds 240–359, the unique maximum of the endpoint prior alone identified the right position for both assignments in all three wordings, 120/120 each. That diagnostic ignores generation and newline validity. The evidence topology itself reveals the answer. The intervention demonstrates a structural shortcut that works on these templates. It provides no evidence of a newly learned relational operation.

The [competing relations control](../reports/v4_readout_competition.json) uses indices 360–479. Two people each appear with both items. Swapping “has” and “saw” changes the correct color while preserving the question, every person–item co-occurrence, record order and word counts. Baseline v4 got 29/120 original answers and the intervention got 60/120. Both got **0/120 pairs** right. The intervention changed no answers. With multiple matches, the maximum over a record can discard which relation connects its entities. Keep this readout opt-in. It cannot reliably resolve competing predicates, and multi-token names and missing evidence remain risks.

## Reproduction

Run in the readout worktree. Use fresh output paths. The comparison and stress commands create their reports exclusively.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$folder = 'G:/dev-slm-v4/checkpoints/baca_v4/screen_cuda'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
New-Item -ItemType Directory -Force -Path checkpoints | Out-Null
& $py -m dev_slm_liquid.readout_trace $tok $folder
& $py -m dev_slm_liquid.readout_compare $tok $folder checkpoints/compare.json
& $py -m dev_slm_liquid.readout_compare $tok $folder checkpoints/stress.json --stress
& $py -m dev_slm_liquid.readout_compare $tok $folder checkpoints/confirm.json --confirm
& $py -m dev_slm_liquid.readout_compare $tok $folder checkpoints/competition.json --competition
```

Each command also accepts `--device cpu`. The reports here use CUDA with bf16 autocast for generation. Small changes in precision can change close decisions.
