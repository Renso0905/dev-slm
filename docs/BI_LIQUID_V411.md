# Bi-Liquid BACA v4.1.1 verification

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Source checkpoints and budgets](BI_LIQUID_V41.md) · [Per-seed scorecard](../reports/bi_liquid_v411.json)

**Decision.** Keep v4.1 frozen as a reference. The path helps with familiar one-step lookup. A constant strength of 1.0 matched learned accuracy. The model failed to use the requested verb consistently, even when asked for the item directly. On buttons, keys for the same action on different devices nearly coincided. The two failures warrant separate tests before attributing them to a common cause.

## Scope and safeguards

These are development diagnostics on 20 existing snapshots. No training, optimizer step, new model component, external data or sealed benchmark access occurred. The runner verifies each checkpoint against the v4.1 scorecard, including its fingerprint, tokenizer, seed, four passes and training stream and token counts. It checks optimizer group coverage, registered and inference counts below 2M, evaluation mode and unchanged fingerprints. The v4.1 default remains at 1,998,334 parameters. Only inference controls change.

The main screens use initialization seeds 1701, 1702 and 1703 on the same cases. Totals count repeated evaluations across seeds, not independent samples of that size. The joint pilot uses only seed 1701 and is separate. The original v4 and v4.1 paired results for owner, color, composition, unrelated edits and competing records reproduced exactly. Results apply to these weights and curricula. No architectural upper bound follows.

## Does the copy gate need to vary by question?

Each entry requires both responses before and after the relevant edit to be correct, including newline. Each column has 120 pairs per seed. The gated variants in the middle use **identical v4.1 weights**. Bypass removes the path contribution only at the pointer. Shuffling permutes final path mass only among valid positions of the same record, independently by row. It preserves the record totals. The fixed endpoint prior is a diagnostic on v4 only.

| Frozen comparison | Owner → item /360 | Item → color /360 | Owner → color /360 | Competing verbs /360 |
| --- | ---: | ---: | ---: | ---: |
| v4 | 57 | 316 | 0 | 0 |
| v4.1 bypass | 100 | 243 | 0 | 0 |
| v4.1 fixed 0.5 | 219 | 312 | 0 | 0 |
| v4.1 learned | 236 | 316 | 1 | 0 |
| v4.1 shuffled path | 137 | 230 | 1 | 0 |
| v4.1 fixed 1.0, exploratory | 236 | 316 | 1 | 0 |
| v4 plus fixed CopyPath, diagnostic | 360 | 356 | 223 | 0 |

The fixed 1.0 replay was added after observing high gate values. On direct ownership the median learned gates were 0.985, 0.981 and 0.995. Both learned and full-strength runs scored 120, 19 and 97 by seed. They differed on one original owner response out of 360. The fixed 0.5 counts were 119, 14 and 86. This isolates the influence of the path at inference. It does not establish whether learning the gate helped optimization or whether a model trained with fixed strength would perform equally well.

Using device, action or combined addressing with the same v4.1 weights yielded identical four-pass paths and first-token distributions in CPU FP32 on 72 unstructured prompts per checkpoint, including the joint model. Those prompts contain no structured action spans. This isolates the comparison from the button address change.

## Does the requested verb control the response?

The original 120 worlds at indices 360–479 contain the same two people, two items, colors and co-occurrences on both sides. Swapping the verb assignments changes which item each person has. A separate question-only edit changes “has” to “saw” on unchanged records. For confirmation, indices 2000–2119 use the previously untested wording “What color is the item the doctor has?” with the appropriate person. This remains the same synthetic vocabulary and generator.

| Test | v4 | v4.1 learned |
| --- | ---: | ---: |
| Item directly, both verb queries on original records | 22/360 | 36/360 |
| Item directly, both verb queries on swapped records | 15/360 | 25/360 |
| Item directly, both record assignments for “has” | 13/360 | 102/360 |
| Item directly, both record assignments for “saw” | 0/360 | 5/360 |
| Item directly, both verbs × both assignments | 0/360 | 0/360 |
| Color, both record assignments | 0/360 | 0/360 |
| Color, both verb queries | 0/360 | 0/360 |
| Fresh wording, both record assignments | 0/360 | 0/360 |
| Fresh wording, both verb queries | 0/360 | 2/360 |

The direct item test was added to separate predicate selection from the second lookup. For “has” all 360 original v4.1 responses were well-formed item answers. For “saw” 342 were. Yet none of the 360 cases survived the four-way test. The training stream never taught the competing verb “saw” or the combined questions. This limits causal interpretation.

For the original competing color question, only 41/360 original learned responses were valid colors followed by newline. No valid pair changed color after a verb assignment swap. A change in raw response can include an invalid answer. The same issue appears on ordinary composition, where 135 responses changed but only three changes were between two valid colors and only one pair was correct.

### Routing evidence

The following means pool equal numbers of cases per seed at the final register. Item mass counts all visible occurrences of the needed intermediate token. Endpoint and rival are final-pass probability mass assigned to the requested and competing answer, respectively. Entropy in nats uses the path conditional on non-null mass. The final margin is the emitted probability of the requested single token minus its rival after combining duplicate occurrences and vocabulary mass. The scorecard includes gate quantiles, margins by control and per-seed detail.

| v4.1 prompt | Pass 1 item | Pass 4 item | Endpoint | Rival | Entropy | Final margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct owner lookup | 38.67% | 24.98% | 24.98% | 7.50% | 2.440 | +0.4965 |
| Ordinary composition | 21.50% | 15.75% | 6.01% | 5.41% | 2.347 | +0.0035 |
| Competing “has” | 23.62% | 16.53% | 6.01% | 6.02% | 2.554 | +0.0086 |
| Competing “saw” | 14.44% | 13.61% | 6.93% | 6.67% | 2.573 | +0.0027 |

The competing “has” path favored the requested endpoint in 52.8% of cases. The final copy gate averaged 0.990. A strong gate cannot reliably pick the right answer when the supplied path gives both endpoints similar support.

On ordinary composition, unrelated color edits changed 139/360 learned answers versus 99/360 for v4. Reversing record order changed zero in either arm. Paraphrases changed 8/360 learned answers, but only 70/360 paraphrased answers were correct. Direct unfamiliar noun lookup fell from 41/360 to 29/360. Neither model abstained correctly on any of 720 missing-link trials. Shuffled-path reorder results include a changed alignment of the random permutation and should not be interpreted as ordinary order sensitivity.

## Can the model remember two conflicting devices?

Within each panel the runner crosses 12 ordered device pairs, four panels, two press orders and four independent winner assignments. Each seed has 192 matching and 192 conflicting histories. A history passes only if the model answers both device questions correctly using the same bank with the demonstrations hidden. All models stayed within one slot. The isolated button training used only one target device per history.

| Address | Matching rules /576 | Conflicting rules /576 | Same answer on conflicts /576 | Same button across devices, mean absolute cosine | Different buttons on one device, mean absolute cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4 device | 345 | 7 | 566 | 0.728 | 1.000 |
| v4.1 combined | 576 | 7 | 565 | 0.939 | 0.488 |
| Action only | 576 | 1 | 575 | 1.000 | 0.381 |
| Combined plus penalty | 576 | 0 | 576 | 0.913 | 0.334 |

The combined arm answered the first device correctly in 89/576 conflicting histories and the second in 490/576. It often followed the most recent device. The action-only key overlap was 0.9998 before rounding. The existing penalty concerns different buttons on the same device. It does little to separate the same button across devices. These measurements are compatible with interference and recency, but they cannot separate write loss from a query that ignores device identity.

### Saturation and goal cue

Each checkpoint supplied all 64 action spans across four panels, four devices, two buttons and two outcomes. Reversing only the outcome left every corresponding write key unchanged. The test suite also checks that unfinished observations cannot publish action or correction metadata.

| Mean over button seeds | First candidate saturated | First rate clamped | Fourth candidate saturated | Fourth rate clamped |
| --- | ---: | ---: | ---: | ---: |
| v4 device | 70.6% | 82.4% | 70.8% | 83.3% |
| v4.1 combined | 73.2% | 89.5% | 70.2% | 82.7% |
| Action only | 68.5% | 92.0% | 62.8% | 85.2% |
| Combined plus penalty | 86.1% | 90.5% | 79.7% | 82.0% |

A saturated candidate has absolute tanh above 0.99. Rate clamping counts coordinates at either rate bound. Each write position uses 384 observations per checkpoint. These are button-trained models, so comparisons to earlier untrained-on-buttons fact snapshots are confounded by training.

At the shared comma, replacing absent state with a single training-domain mean changed the mean probability of “to” by less than 0.0002 percentage points in every isolated button run. The v4.1 real state gave 358/360 correct pairs with either plain or goal wording. Constant and absent states gave zero. Exchanging the twin states gave zero correct pairs against the original goals. The earlier binary goal cue did not reproduce on this probe. The two-token objective did not directly score “to”, so its small absolute probability is not evidence of calibrated natural-language prediction. Saturation remains high and its causal importance remains open.

## Joint pilot and limits

With both mechanisms trained together, v4.1 got 120/120 direct owner pairs with its learned gate, 120 with fixed 0.5, 120 with fixed 1.0, 110 with bypass and 115 after shuffling. It got zero paired single-request compositions, zero four-way direct predicate tests and zero of 192 conflicting two-device histories. This single seed is a separate diagnostic.

## Reproduce

Use the existing v4.1 checkpoint root containing `v41/facts`, `v41/joint` and `v41gpu/buttons`. Each screen creates a new directory. Individual JSON files retain full precision and the source fingerprint. The archived scorecard combines these results and uses the v4.1 scorecard as its checkpoint manifest.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$root = 'G:/dev-slm-v41/checkpoints'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
foreach ($screen in 'buttons','facts','direct','full') {
    & $py -m dev_slm_liquid.verify_v411 $tok $root checkpoints/replay $screen
}
& $py -m pytest -o addopts="" -q tests/test_verify_v411.py tests/test_liquid_v41.py
```

Fact decoding uses CUDA bfloat16 autocast and batches of 24. The control changes only the final path bias, including on each branch's own second emission. The batched decoder aggregates repeated tokens and competing two-token spans, and checks sampled batches against the existing generator. Permutations use a fixed seed per row and preserve padding, episode, record and pool boundaries. A single shuffle is a sensitivity check. Gate interventions leave the trained features in place. No model was retrained with a fixed gate. The action screen uses CPU FP32 for event updates and CUDA FP32 for free decoding. The unstructured addressing equality check runs on CPU to avoid rounding differences from concurrent additions to the same CUDA index.
