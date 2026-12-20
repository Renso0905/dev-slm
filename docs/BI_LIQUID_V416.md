# Bi-Liquid BACA v4.1.6

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [v4.1.5 study](BI_LIQUID_V415.md) · [Per-seed scorecard](../reports/bi_liquid_v416.json)

**Keep v4.1.5 with the specific gate as the reference for structured queries.** It was the only reader to answer every requested depth in every world. A was the strongest new reader on the joint depth test. B showed limited synonym transfer in one seed. C's additional objective did not improve the comparison. None solved the reworded questions.

## Results

| Reader | Parameters | Direct /360 | Names /360 | Reworded /360 | Synonyms /360 | Two hops /360 | Renamed two hops /360 | Synonyms two hops /360 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 | 2,007,617 | 360 | 360 | 0 | 0 | 360 | 346 | 0 |
| v4.1.5 specific | 2,007,617 | 360 | 360 | 0 | 0 | 360 | 346 | 0 |
| v4.1.6 A | 2,009,665 | 360 | 360 | 0 | 0 | 360 | 203 | 0 |
| v4.1.6 B | 2,012,225 | 360 | 360 | 0 | 22 | 360 | 229 | 6 |
| v4.1.6 C | 2,012,225 | 360 | 360 | 0 | 0 | 351 | 172 | 0 |

| Reader | Person /120 | Item /120 | Color /120 | All depths /120 | All depths by seed /40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 | 0 | 120 | 120 | 0 | 0, 0, 0 |
| v4.1.5 specific | 120 | 120 | 120 | 120 | 40, 40, 40 |
| v4.1.6 A | 33 | 120 | 120 | 33 | 13, 4, 16 |
| v4.1.6 B | 23 | 120 | 118 | 21 | 12, 3, 6 |
| v4.1.6 C | 3 | 120 | 115 | 3 | 0, 2, 1 |

A strict direct or two-hop success requires all four combinations of the two verbs and both assignments of the supplied records. Proper names replace the complete subject phrase. Synonyms replace only the query verbs with “owns” and “noticed”. Renaming replaces the verbs on both sides with “found” and “took”. The direct rewording asks for the item using a form such as “The item the doctor has is”.

The depth study asks for a person, an item and a color in the **same** three-link world. Each depth requires all eight assignments. Joint success requires all 24 answers. The 120 and 360 denominators pool the same 40 and 120 synthetic development worlds across three training seeds. These are descriptive counts. The worlds and templates have been used in earlier diagnostic work. They do not establish performance on a sealed benchmark.

### What failed

Each cell below gives four strict counts in order. The first counts worlds where some pass pointed to the correct token for each query. The second checks the highest-weight source in the selected mixture. The third scores the actual generated answer. The fourth is a post-hoc replay that sends the highest-scoring single pass through the same decoder. The first two are diagnostics, never used to choose an answer at inference.

| Reader | Person | Item | Color | Reworded | Renamed two hops |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.6 A | 120 / 120 / 33 / 33 | 120 / 120 / 120 / 120 | 120 / 120 / 120 / 120 | 360 / 0 / 0 / 0 | 240 / 240 / 203 / 213 |
| v4.1.6 B | 120 / 120 / 23 / 25 | 120 / 120 / 120 / 120 | 120 / 120 / 118 / 120 | 360 / 0 / 0 / 0 | 240 / 240 / 229 / 230 |
| v4.1.6 C | 120 / 120 / 3 / 3 | 120 / 120 / 120 / 120 | 120 / 120 / 115 / 120 | 360 / 0 / 0 / 0 | 240 / 240 / 172 / 217 |

- **Person questions** isolate a problem downstream of selection. Every new reader ranked the correct source first in all 120 worlds. The decoder could still favor competing tokens or produce an invalid continuation. Hard selection recovered just two additional worlds for B. It did help C on familiar two-hop composition, from 351 to 360.
- **Rewording** exposes a selection problem. The right source was present in every world but the selector missed it every time. The final “is” is a strong cue for the color relation in both direct and composed forms. Recency alone cannot tell which noun the question asks for.
- **Consistent renaming** failed for every new reader on seed 1702 before selection. For each of the other seeds, the selected source was correct in all 120 worlds. The v4.1.5 reference generated 120, 106 and 120 correct worlds respectively.

### Synonym controls

Entries give scores for seeds 1701, 1702 and 1703 in order. The reversed columns are a post-hoc check using the same outputs scored with the two query verbs' meanings exchanged. The last column is the separate test where query and records change together.

| Reader | Direct /120 | Reversed /120 | Two hops /120 | Reversed two hops /120 | Consistent renaming /120 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.6 A | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 100, 0, 103 |
| v4.1.6 B | 22, 0, 0 | 0, 0, 0 | 6, 0, 0 | 0, 0, 0 | 120, 0, 109 |
| v4.1.6 C | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 78, 0, 94 |

B's limited success did not repeat on the other seeds. Both v4.1.5 controls scored zero under either synonym assignment. The holdout audit found no occurrences of the 17 reserved token IDs in the training stream. The experiment provides no reliable evidence that B learned the meanings of the unseen words. Future work should give the model independent, non-entailment language evidence for relation meanings while reserving new phrasings for evaluation.

### Protected memory

| Reader | Retention /360 | Old and new /360 | Both panels /360 | Revision and neighbor /360 | 16 subjects /768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 | 360 | 360 | 360 | 355 | 762 |
| v4.1.5 specific | 360 | 360 | 360 | 355 | 762 |
| v4.1.6 A | 360 | 360 | 360 | 335 | 766 |
| v4.1.6 B | 354 | 354 | 348 | 343 | 760 |
| v4.1.6 C | 360 | 360 | 360 | 335 | 754 |

The subject storage mechanism is unchanged. The shared weights are trained jointly, so behavior can change. A preserved retention and improved the 16-subject count by four, but lost 20 revision-and-neighbor pairs. B also lost six retention pairs and 12 cross-panel pairs. No new variant improved revision and retention together.

## Architecture

All five readers run four Core passes. The specific control uses the **same aligned v4.1.5 checkpoint** and allows a transition only if a least-frequent word from the outgoing relation is visible in the query. It restricts transitions while leaving compute depth unchanged.

- **A** carries the 32-channel binding state and source pointer from every pass in the per-call read state. Only the newest pair drives the next transition. A shared scorer uses the most recent distinctive matching cue, supporting predicate, state and pointer concentration. Soft selection discounts exact duplicate paths. The resulting path biases the existing copy decoder. Generation and span copying still compete.
- **B** adds a shared 64 → 32 → 16 nonlinear projection for record phrases and all visible query words. The resulting similarities inform both edge ranking and candidate selection. It still uses explicit identity links and lexical transition eligibility. The new projection has no pretrained knowledge or synonym dictionary.
- **C** adds a training term to B. For each observed next token, score the raw paths through the same final hidden state and decoder. Sum generation, token copying and the first-token marginal of span copying by ID. Add 0.25 times the mean of the minimum-loss and minimum-entropy passes' negative log likelihoods. This adapts the dual-tick idea to pointer paths. It does not train a separate hidden-state decoder per tick. C uses B's soft selection at inference. The legacy training log's facts loss for C includes the auxiliary term.

Direct training often produces identical candidates across passes. During training only, each new reader adds a competing path by moving first-pass mass to the next endpoint in record order, wrapping at the end. The scorer sees the same observations and ordinary next-token labels. No gold hop, derived path, composition answer or extra prompt is supplied. This shared training change is part of the comparison against v4.1.5. The selector has no learned pass index.

## Reproduction

All new weights started from scratch. The three archived v4.1.5 reference weights were checked by fingerprint. Every run used seeds 1701, 1702 and 1703, 400 optimizer steps, batch size eight, and the same SHA-256 teaching stream. Token counts per seed were 46,572 prompt positions, 189,488 evidence positions and 6,400 targets. Training ran on the RTX 3080. All free generation and memory comparisons ran in CPU FP32. Every answer must be followed by a newline. The scoring scripts check stream, schedule, parameter counts and immutable weights.

Use a fresh output directory and the archived aligned v4.1.5 checkpoints. A rerun can regenerate the reference using the v4.1.5 study on a matching runtime. Scorecard assembly requires the archived fingerprints.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$out = 'checkpoints/v416-repeat'
$ref = 'G:/dev-slm-v415/checkpoints/v415'
& $py -m dev_slm_liquid.study_v412 $tok $out --arms v416a v416b v416c
& $py -m dev_slm_liquid.score_v416 $tok $out $ref
$env:OMP_NUM_THREADS = '1'
& $py -m dev_slm_liquid.score_v416 $tok $out $ref --trace
& $py -m dev_slm_liquid.score_v416 $tok $out $ref --lexical
& $py -m dev_slm_liquid.score_v416 $tok $out $ref --hard
& $py -m dev_slm_liquid.score_v416 $tok $out $ref --combine "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v416.py
```

A standalone untrained model can be initialized with `python -m dev_slm_liquid.runtime $tok "$out/initial-b.pt" --v416 B --gain 0.125`. To load a trained model, use `dev_slm_liquid.study_v412.restore(Path("checkpoints/v416-repeat/1701/v416b.pt"))`. The selector keeps candidate state local to the current forward call. The subject capacity remains 16 per context.
