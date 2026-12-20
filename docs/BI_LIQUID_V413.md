# Bi-Liquid BACA v4.1.3 results

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Previous study](BI_LIQUID_PROBE_V412.md) · [Per-seed scorecard](../reports/bi_liquid_v413.json)

**Keep v4.1.3 experimental.** All six new checkpoints correctly distinguished competing facts even with unseen names. None solved standard two-hop composition. Action selection and retention regressed under both curricula. Keep v4.1.2 and Mixed16 as the references.

## Direct retrieval and transfer

Each cell counts successful worlds out of 360. A strict success requires four correct answers, varying both the query verb and the assignment of verbs to records. The first two columns use the older paired lookup tasks. The other columns use fresh worlds.

| Model and curriculum | Owner | Item color | Strict | New person nouns | Proper names | Reworded | Synonyms | New nouns + synonyms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.2 | 28 | 272 | 0 | 0 | 0 | 0 | 0 | 0 |
| v4.1.3 | 360 | 360 | 360 | 360 | 360 | 32 | 23 | 19 |
| v4.1.2 Mixed16 | 15 | 269 | 0 | 0 | 0 | 0 | 0 | 0 |
| v4.1.3 Mixed16 | 360 | 360 | 360 | 360 | 360 | 2 | 28 | 3 |

The earlier strict predicate battery also went from 0 to 360 with each curriculum. Fresh synonym scores per seed were 23, 0, 0 for v4.1.3 and 28, 0, 0 for v4.1.3 Mixed16. Single answers were correct 859 and 893 times out of 1,440, up from 720 and 722. With the separate CPU replay, synonyms scored 23 and 29 strict worlds while unrelated substitutions scored 3 and 0. Rewording successes all came from seed 1703. The results support consistent direct retrieval with matching words. Evidence of semantic generalization is weak.

### What the routing controls establish

On both curricula the intact v4.1.3 model scored 360/360 on fresh direct worlds in CPU FP32. Removing the new router dropped each to 0/360. Fixing both gates at 0.5, retaining only the identity branch or retaining only the learned metric each preserved 360/360. The learned projection can itself match identical tokens. These frozen interventions do not establish a benefit from learning the gates or needing both branches during training. A follow-up should train a fixed identity-only control from the same initial weights and measure the action cost.

### Two-hop composition

Every arm scored 0/360 on ordinary composition, competing record swaps, the additional question wording and the fresh original, proper-name and combined renaming-plus-synonym composition probes. With synonyms alone, v4.1.3 scored 1/360 and v4.1.3 Mixed16 scored 2/360. This leaves the transition from the selected item to its color unresolved.

## Actions and retention

Device columns require two correct answers out of each of 576 conflicting histories. The memory columns count successful pairs out of 360.

| Model and curriculum | Familiar devices | Unseen A | Unseen B | Immediate | After 16 writes | Return to A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.2 | 490 | 18 | 40 | 349 | 150 | 13 |
| v4.1.3 | 233 | 9 | 6 | 360 | 10 | 0 |
| v4.1.2 Mixed16 | 138 | 67 | 11 | 360 | 309 | 135 |
| v4.1.3 Mixed16 | 6 | 10 | 7 | 360 | 120 | 50 |

The three v4.1.3 runs retained 0, 10 and 0 pairs. The Mixed16 runs retained 0, 0 and 120. All 50 successful returns in the latter condition came from the last seed. No model earned a general promotion on this evidence.

## Model and experiment

The opt-in v4.1.3 model has 2,004,481 registered and inference parameters. It adds 5,122 to v4.1.2. Earlier variants retain their 2M check and the new variant has a strict 2.5M limit. Both curricula use the same v4.1.3 architecture.

The [factor router](../dev_slm_liquid/binding.py) adjusts the probability of starting a read at each supplied record. For each visible query token it computes two kinds of evidence within the record.

- The identity branch tests whether that token ID occurs at least once.
- The association branch projects the two sides through a shared 64 → 32 map, computes cosine similarity and sums sigmoid responses within the record, capped at one. A similarity of 0.60 gives a half response and the slope multiplier is 12.

For each branch, a 16-dimensional projection of the question token interacts with a 16-dimensional projection of the current Core request. A sigmoid gate modulates the penalty for a record falling short of the best support for that token. The router adds the two gated log penalties with scale 8 to the original start logits. This multiplies local evidence gains before normalization. Each pass can weigh evidence differently. The factors operate on individual tokens, with no supplied grammatical tags, hand-coded verb dictionary, record labels or answer choices. Neither branch is guaranteed to specialize in a particular grammatical role.

The visible history follows the prefix or causal mask. Cached decoding carries the previous input IDs. The evidence mask separates records and chunks. This implementation introduces dense history comparisons and additional work per pass. The experiment measures parameter and data budgets, with no claim of matched runtime. The action-only path has no supplied records and bypasses the new router. Joint training still changes the shared weights.

### Matched comparison

The [training script](../dev_slm_liquid/study_v412.py) uses the [earlier study](BI_LIQUID_PROBE_V412.md) streams. The ordinary comparison uses four training device names and competing facts. Mixed16 uses 16 device names and gradually increases the proportion of competing facts. Within each curriculum, the input stream digest, optimizer schedule, initialization of shared weights, batch size and four Core passes match. Every run gets 400 updates of eight examples, 46,572 prompt positions, 189,488 evidence tokens before encoding reuse and 6,400 scored targets. Only directly observed continuations and newlines are trained. No pretrained weights, composed answers, external benchmark questions or sealed evaluations enter training.

The six new checkpoints started from scratch on an RTX 3080. The six reference checkpoints were reloaded from the two earlier studies. [Scoring](../dev_slm_liquid/score_v413.py) checks their archived fingerprints, original fact and device results, and the model fingerprints after inference. Seeds 1701–1703 share their generated data and development worlds. A pooled count of 360 represents 120 worlds repeated for three initializations. Treat differences as descriptive.

### Reading the tests

- Free generation requires the correct answer word and a newline. Strict direct lookup requires all four answers across **has** and **saw** and both assignments of verbs to records. Composition requires two correct color answers when the relevant assignments are swapped.
- The original development battery is unchanged. Fresh tests use indices 9200–9319. A consistent renaming replaces the six training person nouns with father, mother, king, child, friend and student. A separate check replaces whole noun phrases with Tom, Alice, John, Mary, Peter and Sam. The report builder regenerates both curricula and checks that the 15 token IDs for these substitutions and the two query synonyms never occur in training. They exist in the tokenizer vocabulary.
- Rewording changes “The doctor has the” to “The item the doctor has is”. The synonym test replaces only the verbs in the question with “owns” and “noticed”. A secondary control uses “walks” and “ran” with the same token lengths and measures agreement with the original targets. Those substitutions are intentionally unrelated and do not define correct answers. These two verb pairs cannot establish general semantic transfer.
- Device conflicts require both decisions in a shared history. The two unseen device sets use lock, bell, wheel, boatman and chair, rope, tray, trumpet respectively. Retention follows 16 repeats of one unrelated observation. Return uses the native selector after moving to an inverted panel. The reference memory numbers come from the archived study for the same checkpoints.
- Main fact tests use CUDA bfloat16 autocast. Device observations use CPU FP32 and decisions use CUDA FP32. Proper names, the additional verb comparison, context memory and frozen branch controls use CPU FP32. Minor differences across precisions can occur.

## Reproduction

Use a fresh output directory. The two reference roots contain the original verified snapshots in seed subdirectories. The comparison intentionally requires the archived baseline fingerprints. Retraining those arms on a GPU can yield different fingerprints.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$out = 'checkpoints/v413-repeat'
$base = 'G:/dev-slm-v412/checkpoints/v412'
$mixed = 'G:/dev-slm-probe412/checkpoints/probe'
& $py -m dev_slm_liquid.runtime $tok "$out/initial.pt" --v413 --gain 0.125
& $py -m dev_slm_liquid.study_v412 $tok $out --arms v413 mixed413
& $py -m dev_slm_liquid.score_v413 $tok $out $base $mixed
$env:OMP_NUM_THREADS = '1'
& $py -m dev_slm_liquid.score_v413 $tok $out $base $mixed --transfer
& $py -m dev_slm_liquid.score_v413 $tok $out $base $mixed --controls
& $py -m dev_slm_liquid.score_v413 $tok $out $base $mixed --context
& $py -m dev_slm_liquid.score_v413 $tok $out $base $mixed --combine "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v413.py
```
