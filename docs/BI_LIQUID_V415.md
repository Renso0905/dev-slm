# Bi-Liquid BACA v4.1.5

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [v4.1.4 memory study](BI_LIQUID_V414.md) · [Per-seed scorecard](../reports/bi_liquid_v415.json)

**Use the aligned model for further structured composition experiments.** With direct fact training only, the new reader followed two and three linked records across all three seeds. It retained protected memory. Its strongest gains rely on explicit record structure and matching token identities. Synonyms and a reworded direct question remain failures. Keep v4.1.4 available for comparison.

## Results

The strict two-hop test requires four correct color answers per world. We change the query verb, the record assignment, or both. The three-hop test requires all eight record assignments to produce the correct answer. All answers are generated freely and must end with a newline. The denominators pool three training seeds on identical synthetic development worlds. They are descriptive counts, with 120 distinct two-hop worlds and 40 distinct three-hop worlds.

| Reader | Direct /360 | Proper names /360 | Ordinary two hops /360 | Strict two hops /360 | New verbs, strict two hops /360 | Three hops /120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.4 | 360 | 360 | 0 | 0 | 0 | 0 |
| v4.1.5 aligned | 360 | 360 | 360 | 360 | 346 | 120 |
| v4.1.5 unaligned | 360 | 360 | 360 | 360 | 0 | 120 |

The new-verb test replaces “has” and “saw” with “found” and “took” in both supplied records and questions. Aligned successes were 120, 106 and 120. Neither replacement occurred in training. This measures consistent label substitution. Replacing only the query verbs with “owns” and “noticed” scored 0/360 on strict two-hop retrieval for every arm. A one-verb pair can look successful when the model always picks the same relation. The four-answer test exposes that shortcut.

The standard v4.1.4 direct rewording score of 240/360 fell to 0/360 for both new arms. Direct synonym scores fell from 10/360 to zero. The phrasing “The item the doctor has is” includes the cue for a further property edge even though the requested answer is the item. In contrast, all three models retained 360/360 strict direct lookups with renamed person nouns.

## What did the model learn?

The [reader](../dev_slm_liquid/walk.py) adds 3,136 weights for a total of **2,007,617**. A learned projection maps 64-channel token embeddings to 32-channel relation terms. Learned salience weights pool the interior words of a record. A separate 32 × 32 projection maps terms shared with the visible question to a request vector. The aligned arm initializes this map to the identity. The unaligned arm uses the ordinary random linear initialization. Both learn from next-token loss.

The algorithm supplies a strong structural prior. Within each authorized evidence chunk it groups tokens by episode and fact, removes common initial and final framing tokens, then treats the first and last remaining tokens as directed endpoints. It pools only the intervening phrase. This assumes short records with single-token endpoints. The model has no built-in verb IDs, synonym dictionary, gold path or answer options.

On the first pass an exact visible subject match anchors the relation scores. A softmax over compatible records sends mass to their destinations. Later passes move that mass only along cross-record identity links to a source whose relation has a visible cue. Unmatched destinations keep their mass. The old v4.1.4 reader remains the fallback when no initial source is present. The final pointer still competes with the normal generation and span-copy paths. This adds dense comparisons per pass, with no claim of equal runtime.

### Frozen controls

- In the aligned arm all 360 competing record-swap pairs preferred the correct item at pass one and the correct color by pass two. Cutting identity links reduced correct pairs to 0/360. Stopping after the first relation preserved all 360 direct worlds and eliminated paired composition.
- Setting relation scores equal reduced strict direct retrieval to 0/360 and paired composition to 1/360. Bypassing the new path entirely left 332/360 direct worlds and 0/360 paired compositions.
- Restoring only the aligned relation module's initial weights retained 360/360 on both tests. Token embeddings and the rest of the model were still trained. This weakens any claim that training the new projections was necessary. Restoring the unaligned module yielded 219/360 direct and 214/360 paired worlds. The results support a useful structural bias and shared geometry. General semantic abstraction is unproven.

### How far should a walk go?

The original gate continued past the first endpoint in three-link worlds because “the” occurred in two consecutive relation phrases. Asked for endpoint one, the aligned model scored 0/120. It scored 120/120 for each of endpoints two and three.

A **post-hoc, opt-in** frozen control requires a match on at least one of the least frequent terms of the outgoing phrase, counted across the current chunk's relation tokens. Both new arms then scored 120/120 at each depth. On a separate block of 40 new development worlds per seed (indices 15500–15539), each arm went from 0/120 to 120/120 under a joint criterion requiring all 24 answers per world, covering three depths and eight assignments. These worlds share the generator and syntax. The control does not resolve the reworded direct question with an explicit “is” cue.

## Protected liquid memory

The v4.1.4 subject matrices, context handling and 16-subject capacity remain unchanged. The reader affects the supplied-record path, and joint training can still change the shared backbone.

| Model | Retention /360 | Old and new /360 | Both panels /360 | Revised /360 | Device sets A and B /576 each | 16 subjects /768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.4 | 360 | 360 | 360 | 360 | 576, 576 | 768 |
| v4.1.5 aligned | 360 | 360 | 360 | 355 | 576, 564 | 762 |
| v4.1.5 unaligned | 360 | 360 | 360 | 337 | 576, 576 | 768 |

The aligned misses on revision, the second device set and capacity all came from seed 1702. The protected memory still uses explicit visible keys and bounded storage. All counts are synthetic development results.

## Protocol and reproduction

Six models trained from scratch on the RTX 3080, using v4.1.4's ordinary curriculum, 400 updates of eight examples and four Core passes. Each seed saw 46,572 prompt positions, 189,488 evidence tokens and 6,400 scored targets, including newlines. The study checks matching stream digests and fingerprints. Training included only demonstrated continuations. No composed target, intermediate step, external weight or sealed benchmark was used. The [report builder](../dev_slm_liquid/report_v415.py) checks 17 held-out token IDs against the regenerated training streams.

The [evaluation](../dev_slm_liquid/score_v415.py) uses the archived v4.1.4 fact, memory, capacity and device scores after verifying the reference checkpoints. All new traces, verb substitutions and chain tests also ran on the three reference checkpoints. Memory, capacity, proper-name lookup, four-answer composition and depth-selection checks use CPU FP32. The other supplied-record tests use CUDA bfloat16 autocast, and the device tests use CPU writes and CUDA FP32 decisions. The three-hop records use the same six-record budget and two candidate sources at each stage. The first block uses indices 12300–12339.

Use a fresh output directory and the three verified v4.1.4 snapshots. Training refuses to overwrite checkpoints. Scoring skips existing files.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$out = 'checkpoints/v415-repeat'
$ref = 'G:/dev-slm-v414/checkpoints/v414'
& $py -m dev_slm_liquid.runtime $tok "$out/initial.pt" --v415 --gain 0.125
& $py -m dev_slm_liquid.study_v412 $tok $out --arms v415 unaligned415
$env:OMP_NUM_THREADS = '1'
& $py -m dev_slm_liquid.score_v415 $tok $out $ref
& $py -m dev_slm_liquid.report_v415 $tok $out "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v415.py
```

For the stricter inference experiment, load a dedicated frozen model instance. The default control is `None`.

```python
from pathlib import Path
from dev_slm_liquid.study_v412 import restore

model, stats = restore(Path("checkpoints/v415-repeat/1701/v415.pt"))
model.cell.binding.walk.control = "specific"
```
