# Phase 1 · Reading supplied evidence at 2M

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Training](../dev_slm_liquid/supplied.py) · [Frozen evaluation](../dev_slm_liquid/supplied_eval.py) · [Tests](../tests/test_supplied_evidence.py)

Can a frozen reader follow a person → item → color relationship when all six records are available? Each example contains three people, three items and three colors, randomly assigned and shuffled. A new example starts with empty state. Here is one development world.

| Record | Text |
| --- | --- |
| 1 | The map is blue. |
| 2 | The doctor has the book. |
| 3 | The book is gold. |
| 4 | The boy has the map. |
| 5 | The man has the car. |
| 6 | The car is black. |

For the continuation “The color for the doctor is” the expected next word is “gold”. Swapping the doctor's and boy's items should change it to “blue”. Swapping the other two items' colors should leave it at “gold”. Neither swap changes the word counts.

## Results on 120 held-out worlds

[Run scorecard](../reports/supplied_phase1.json) · Each arm saw 28,800 examples, 283,200 input positions, 950,400 evidence tokens and 57,600 next-token targets. Both step-zero models had zero valid answers in the two lookup tasks and the combined task. All 112 shared tensors matched at initialization.

| Free response check | Unified | v3 D |
| --- | ---: | ---: |
| Person → item | 120 | 120 |
| Item → color | 120 | 120 |
| Person → color in one request | 120 | 48 |
| Person → color in two guided calls | 120 | 120 |
| Both original and ownership swap correct | 120 | 0 |
| Both original and color swap correct | 120 | 24 |
| All six supported variants correct | 120 | 0 |
| Abstain when ownership is missing | 120 | 0 |
| Abstain when color is missing | 0 | 0 |
| All ten core variants correct | 0 | 0 |
| Rephrased request | 102 | 47 |
| Unfamiliar intermediate nouns | 0 | 41 |
| Abstain when the whole pool is disabled | 120 | 120 |

D's single-request predictions never changed under the ownership swap. Changing the requested person changed one answer. Swapping two unrelated colors changed 57. Removing the liquid prompt state changed zero base predictions. The results are compatible with picking a plausible color from the pool while ignoring the ownership link. Disabling the liquid state after training cannot tell us whether the branch influenced optimization.

In the follow-up diagnostic, software asks for the item first, then inserts the model's generated token into “The [item] is”. Both models got 120/120 on the original records and 120/120 each after the ownership and color swaps. The two calls use the same supplied evidence and twice the forward passes. This confirms the two lookups work in sequence when software supplies the plan. It does not demonstrate autonomous planning.

Unified learned this composition within the familiar vocabulary. It abstained on all 120 unfamiliar-item cases, failing even the individual lookups on those records. D's 41/120 with unfamiliar items is close to the 40/120 expected from randomly picking one of three colors. Neither model mastered missing evidence. Training included 980 missing ownership examples and 940 missing color examples.

## Experimental design

* Unified U has 1,968,936 inference weights. BACA v3 D has 1,993,864. Both use the same original architecture settings for their shared layers, seed 1701, unrotated output, gain 0.125 and four Core passes. Architecture is fixed. Training updates the weights jointly. Evaluation checks weight fingerprints before and after scoring. MESU is off.
* Fork B is enabled by default in D sessions. Pass `fork_b=False` to isolate Fork A. The pilot directly packs the six public synthetic records into a separate 96-token pool per example, without a search or relevance labels. Token-level evidence scoring, working memory and pointer output are active. Catalog ranking is outside this experiment.
* In D, the visible prompt closes a single Fork A event at the prefix boundary. This gives the liquid state access to the question only. No previous world, gold continuation or page metadata enters the cell. The single event exercises the two neural routers. It does not exercise long-term state retention or context switching.
* Each arm uses 1,200 optimizer updates of 24 examples, a fresh hybrid Muon/AdamW optimizer at 0.001, 60 warmup and 240 decay steps. First 240 updates alternate the two single-record completions. The rest mix them with four two-record batches per six updates. Each two-record batch includes three missing links and three matched edits to unrelated links. An unrelated record replaces each missing record so pool length is constant. A question mark denotes insufficient evidence.
* Prefix-LM predicts the next token and newline after the four registers using the original sequence likelihood. Only these two IDs are scored. The generated continuations teach this particular task. There is no auxiliary relevance, reasoning-trace or entailment loss. No external data, production pilot, external benchmark or pretrained weights are involved. Evaluation rejects different stream digests or unequal token budgets.
* Training and development use disjoint color triples from the same six colors. Development uses the two triples with all even or all odd color indices. Each individual color, person and item occurs during training. Repeated templates and individual facts are possible. This is a controlled development experiment with one seed.

## Reading the scorecard

Every row counts free greedy answers. The decoder can emit vocabulary tokens or copy tokens and spans. A correct response requires the target ID immediately followed by newline. A longer span fails. No option list is supplied. `valid` includes a well-formed question mark. `no_evidence.correct` measures accidental agreement with the hidden answer when the entire pool is disabled. `no_liquid` suppresses D's prompt state at evaluation while retaining the trained weights and evidence.

* `all_supported` requires all six of base, ownership swap, color swap, unrelated color swap, question change and order reversal in the same world.
* `complete` additionally requires abstention for both missing links and correct answers under both unrelated replacements.
* `paired` compares each edit with the original answer. Both-correct counts require the expected answers on both versions. A changed answer alone can be wrong.
* `paraphrase` changes the prompt to “For the doctor, the color is”. `new_items` replaces the intermediate nouns consistently with six nouns absent from this training stream. The additional diagnostics `new_owner_lookup` and `new_color_lookup` test each individual link on those same renamed records. These transfer checks are separate from the ten core conditions.

## Run locally

Use the pinned V8K tokenizer and a fresh directory. The two weight snapshots are for evaluation only. Optimizer state is omitted.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
& $py -m dev_slm_liquid.supplied $tok checkpoints/supplied/repeat
& $py -m dev_slm_liquid.supplied_eval $tok checkpoints/supplied/repeat reports/supplied_repeat.json
```

Use `restore(Path("checkpoints/supplied/repeat"), "D", "cuda")` from `dev_slm_liquid.supplied_eval` to load a weight snapshot and its run statistics. Use `"U"` for the comparison.
