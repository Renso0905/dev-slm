# Bi-Liquid BACA v4.1.4

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Per-seed results](../reports/bi_liquid_v414.json) · [Previous study](BI_LIQUID_V413.md)

**Use the ordinary v4.1.4 run as the next research reference for structured events.** It protected previous associations, accepted new ones and kept v4.1.3's direct relational lookup scores across three seeds. All six freshly trained models have 2,004,481 parameters. The gains depend on explicit identity matching and additional working memory. Semantic transfer and two-hop composition remain unresolved.

## Memory and adaptation

Counts are successful pairs out of 360 per row. “Both devices” requires the original and newest associations to be correct after 16 varied writes. “Both panels” requires the conflicting rules on both A and B. All rows started at 360/360 immediate accuracy.

| Model | After 16 repeated writes | Both devices | Both panels | Revised rule | Shared-only retention |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.2 Mixed16 | 309 | 0 | 135 | 360 | 309 |
| v4.1.3 | 10 | 0 | 0 | 360 | 10 |
| v4.1.3 Mixed16 | 120 | 0 | 50 | 360 | 120 |
| Frozen v4.1.3 with protection | 360 | 360 | 360 | 37 | 10 |
| Frozen v4.1.3 Mixed16 with protection | 360 | 360 | 360 | 56 | 120 |
| v4.1.4 | 360 | 360 | 360 | 360 | 120 |
| v4.1.4 Mixed16 | 360 | 360 | 360 | 331 | 0 |

The protected state survived the repeated writes bit for bit in all 720 individual histories per protected arm. All protected arms also selected the original slot on return in 720/720 histories. The shared-only controls show that the extra state and selection policy account for much of the behavioral gain. With protection alone, both frozen models often clung to an obsolete rule. The freshly trained ordinary runs revised 120, 120 and 120 pairs. The Mixed16 runs revised 120, 91 and 120.

### Device identity and capacity

| Model | Familiar /576 | Unseen A /576 | Unseen B /576 | 16 subjects /768 | All 16 correct /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.2 Mixed16 | 138 | 67 | 11 | 308 | 0 |
| v4.1.3 | 233 | 9 | 6 | 318 | 0 |
| v4.1.3 Mixed16 | 6 | 10 | 7 | 256 | 0 |
| v4.1.4 | 576 | 576 | 576 | 768 | 48 |
| v4.1.4 Mixed16 | 576 | 576 | 576 | 768 | 48 |

The frozen protected arms also reached the maximum in all five columns. After inserting subject 17, each protected arm retained the second-oldest subject and answered the new subject correctly in 48/48 pairs each. The evicted subject fell to 0/48. The shared fallback is unreliable at the boundary. This is bounded storage with explicit keys. These tests do not show unlimited retention or recognition across aliases.

## Relational lookup

Each entry counts successful worlds out of 360. Strict lookup requires correct answers under both verbs and both assignments. The new models retained 360/360 paired ownership and item-color retrieval as well.

| Model | Strict | New nouns | Proper names | Reworded | Synonyms | Ordinary composition |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.2 Mixed16 | 0 | 0 | 0 | 0 | 0 | 0 |
| v4.1.3 | 360 | 360 | 360 | 32 | 23 | 0 |
| v4.1.3 Mixed16 | 360 | 360 | 360 | 2 | 28 | 0 |
| v4.1.4 | 360 | 360 | 360 | 240 | 10 | 0 |
| v4.1.4 Mixed16 | 360 | 360 | 360 | 1 | 0 | 0 |

Reworded questions varied sharply by seed. The ordinary v4.1.4 runs scored 0, 120 and 120. All ten strict synonym successes came from seed 1701. Ordinary paired composition remained at zero, and only v4.1.4 Mixed16 scored any successes on the original competing composition test (3/360). Do not infer general language understanding from the direct lookup result.

## Mechanism and scope

The [v4.1.4 bank](../dev_slm_liquid/contexts.py) still makes the shared v4.1.3 update. Each settled observation with a visible cue, structured object and action spans, and positive elapsed time also updates an independent 32 × 16 FP32 liquid matrix keyed by the cue and object inside the slot. Each subject starts at zero. A write uses the existing cell, address, slot code and elapsed time. Subject matrices do not inherit the shared habituation trace or other subjects' values. An update replaces the map so forks keep their old matrices. Unconfirmed changes stay on the tentative path until resolved. Revisions and revocation rebuild the session bank from the authorized journal.

The [session reader](../dev_slm_liquid/session.py) uses the visible leading cue and looks for a unique whole-word match to a stored object. The same explicit read is used in the action probes. If the cue, subject or slot is ambiguous, missing or pending confirmation, the reader falls back to v4.1.3's shared path. This rule uses no answer choices, outcome labels or trainable device table. Choosing a subject by literal identity is an explicit architectural aid. It depends on stable names and the existing structured event parser. Free-form records without recognized spans continue to use the shared matrix. The low-level token scan maintains the protected state but returns shared state for positions without an explicit prompt read.

At most 16 subjects per slot across eight slots add up to 256 KiB of FP32 matrix storage per full bank, excluding dictionary keys, metadata, temporary computation, history and copies. The seventeenth distinct write evicts the least recently written subject in its slot. A read does not refresh recency. The additional writes cost compute. No trainable weights are added to v4.1.3.

## Comparison protocol

- The ordinary and Mixed16 v4.1.4 runs start from scratch with seeds 1701, 1702 and 1703 and shared initial weights checked. They use the same [streams and optimization schedule](BI_LIQUID_V413.md) as the corresponding v4.1.3 models. Each run has four Core passes, 400 updates of eight examples, 46,572 prompt positions, 189,488 evidence tokens before encoding reuse and 6,400 scored targets. Stream digests include the ordering and identities of all observations.
- All four training observations are encoded. On this single-panel, two-device stream, only the two observations addressed by the visible query can contribute to its private matrix. The training batch directly computes those two recurrent updates. A test compares this shortcut to scanning all four observations in the bank. Training tokens match. The amount of computation differs. No composed targets, external pretrained weights, external benchmark access or sealed evaluations were used.
- The [evaluator](../dev_slm_liquid/score_v414.py) replays memory and capacity on nine archived and six new checkpoints. Six additional frozen interventions reuse the same v4.1.3 weights in a v4.1.4 bank. The controls share training runs with their parents. The [report builder](../dev_slm_liquid/report_v414.py) checks archived fingerprints, token budgets, original memory scores and the frozen shared-path controls. Baseline device and fact numbers come from the verified [v4.1.3 scorecard](../reports/bi_liquid_v413.json). The new models were rescored on both. The frozen interventions were also tested on device conflicts.
- A successful action pair requires both free responses to be correct words followed by newlines. The repeated condition inserts 16 green-valve observations. The varied condition inserts two observations apiece for eight other subjects, all with the opposite mapping. The joint test requires correct retrieval of both original and newest subjects. The revision test then demonstrates the opposite mapping on the original subject too. At that point both subjects agree, so the revision score alone cannot establish separate retrieval. The panel test requires correct retrieval on A and on B after a switch to inverted rules.
- Capacity tests use 16 balanced, shuffled assignments and their inverses per seed. Each subject has a red and a blue demonstration. After testing all 16 subjects, a seventeenth subject receives the opposite mapping to the oldest. The probe then queries the oldest, second-oldest and new subjects. These are synthetic development cases repeated across initializations. Pooled rates describe this battery and do not estimate performance on an independent benchmark.
- Memory, capacity and proper names use CPU FP32. Two-device histories use CPU FP32 writes and CUDA FP32 generation. Other supplied facts use CUDA bfloat16 autocast. The original and fresh fact probes use the same strict scoring rules and held-out names as v4.1.3.

## Reproduction

Use a fresh directory and the verified reference checkpoints. The training script refuses to overwrite weights. Scoring skips completed files. GPU runs can vary.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$out = 'checkpoints/v414-repeat'
$ref = 'G:/dev-slm-v413/checkpoints/v413'
$mix = 'G:/dev-slm-probe412/checkpoints/probe'
& $py -m dev_slm_liquid.runtime $tok "$out/initial.pt" --v414 --gain 0.125
& $py -m dev_slm_liquid.study_v412 $tok $out --arms v414 mixed414
$env:OMP_NUM_THREADS = '1'
& $py -m dev_slm_liquid.score_v414 $tok $out $ref $mix --screen memory
& $py -m dev_slm_liquid.score_v414 $tok $out $ref $mix --screen capacity
& $py -m dev_slm_liquid.score_v414 $tok $out $ref $mix --screen devices --arms v414 mixed414 protected413 protected_mixed413
& $py -m dev_slm_liquid.score_v414 $tok $out $ref $mix --screen facts --arms v414 mixed414
& $py -m dev_slm_liquid.report_v414 $tok $out "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v414.py
```

Load a trained model with `dev_slm_liquid.study_v412.restore(Path("checkpoints/v414-repeat/1701/v414.pt"))`. Use `mixed414.pt` for the Mixed16 curriculum.
