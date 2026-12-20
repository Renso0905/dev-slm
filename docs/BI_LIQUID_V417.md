# Bi-Liquid BACA v4.1.7

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [v4.1.6 comparison](BI_LIQUID_V416.md) · [Scorecard](../reports/bi_liquid_v417.json)

**Use v4.1.7 for further structured lookup experiments. Keep v4.1.5 with the specific gate as the memory revision reference.** On the original training budget, v4.1.7 closed the gap between first-hop pointer selection and generation. It also recovered consistent verb renaming. Revision collapsed on one of three seeds. The model alone still failed reworded questions and query-only synonyms.

## Matched results

| Reader | Parameters | Direct /360 | Names /360 | Two hops /360 | Renamed two hops /360 | Three hops /120 | All depths /120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 | 2,007,617 | 360 | 360 | 360 | 346 | 120 | 0 |
| v4.1.5 specific | 2,007,617 | 360 | 360 | 360 | 346 | 120 | 120 |
| v4.1.6 A | 2,009,665 | 360 | 360 | 360 | 203 | 120 | 33 |
| v4.1.6 B | 2,012,225 | 360 | 360 | 360 | 229 | 118 | 21 |
| v4.1.6 C | 2,012,225 | 360 | 360 | 351 | 172 | 115 | 3 |
| v4.1.7 | 2,009,665 | 360 | 360 | 360 | 360 | 120 | 120 |

These are strict synthetic development results. The first five rows come from the archived [v4.1.6 scorecard](../reports/bi_liquid_v416.json). Each seed uses the same 120 two-link worlds with four verb and assignment combinations, and 40 three-link worlds with eight assignments. All depths requires all 24 free answers in a world, including the terminating newline. Renaming replaces the verbs in the records and query together. The indices and templates were used in earlier research. These scores do not estimate performance on a new benchmark.

### Mechanism and frozen controls

The model retains A's four temporary candidate states and learned selector. It requires a distinctive term to authorize a further hop, as in the v4.1.5 specific control. It also adds 12 to a branch logit when the visible query supports a least-frequent predicate term. It uses the learned path gate to mix the selected pointer into the **joint action distribution**. The remaining mass goes to the ordinary decoder, including spans, ordinary copying and vocabulary generation. The existing gate is reused, so the trainable parameter count is unchanged from A.

| Frozen replay | Direct /360 | Two hops /360 | Renamed two hops /360 | All depths /120 | Reworded /360 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.7 | 360 | 360 | 360 | 120 | 0 |
| Legacy output | 231 | 81 | 18 | 0 | 5 |
| Specific routing disabled | 360 | 360 | 360 | 120 | 0 |
| Retrofit to v4.1.6 A | 360 | 358 | 358 | 34 | 0 |

The legacy replay interprets the trained gate as the old log-bias strength. The ungated replay turns off both the distinctive-term transition rule and the added branch bonus, keeping the new decoder. The retrofit uses the complete frozen v4.1.6 A weights with v4.1.7 computations, with no extra training. These interventions stress compatibility. They cannot separate all the effects of joint training. In particular, disabling the transition changes after training kept all 120 joint worlds correct.

### Protected liquid memory

| Reader | Retention /360 | Old and new /360 | Both panels /360 | Revision and neighbor /360 | 16 subjects /768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 specific | 360 | 360 | 360 | 355 | 762 |
| v4.1.6 A | 360 | 360 | 360 | 335 | 766 |
| v4.1.7 | 360 | 360 | 360 | 240 | 768 |

For seeds 1701, 1702 and 1703 the revision counts were **0, 120 and 120** out of 120. On seed 1701 the original answer and the neighboring subject survived, but the model could not reliably reverse the response for the revised subject under both counterfactual assignments. The subject storage code was unchanged. The result calls for an investigation of the shared weights and revision behavior before promoting this variant.

## Separate context experiment

| Condition | Synonyms /360 | Rewording /360 | Both /360 | Alternate frame /360 | Synonym two hops /360 | Unexposed /360 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched model | 0 | 0 | 0 | 0 | 0 | 0 |
| Structured contexts | 360 | 360 | 360 | 360 | 360 | 0 |
| Redistributed contexts | 0 | 0 | 0 | 0 | 0 | 0 |

The three conditions preserved the matched direct, names, two-hop, consistent renaming and all-depth scores. The main training stream excludes 17 reserved token IDs. The optional extra exposure intentionally changes that condition. It supplies **160 synthetic sentences, 1,028 tokens**, in both the structured and redistributed conditions. The context module counts the first token following each one- or two-piece word, then uses cosine similarity of the resulting conditional distributions. It stores 1,305 additional scalar entries, including the integer keys. Even counting all of them brings the total to 2,010,970. The neural weights stay frozen.

The [sentence generator](../dev_slm_liquid/context_v417.py) deliberately assigns “has” and “owns” the same continuations, and does the same for “saw” and “noticed”. It also groups category words with the item and color vocabularies. This gives the reader strong lexical and answer-type information. In the redistributed control each word sees continuations from both groups within its grammatical class. Both conditions use identical token histograms. The table can extend predicates, never entity identities. A category cue gives the matching endpoint a fixed score bonus. Exact predicate matches take precedence after an initial diagnostic showed that ambiguous profiles could corrupt literal queries. Both conditions were rerun with that correction.

The combined probe changes the verb and wording at once. The alternate frame substitutes “object” for “item”, both included in the context sentences. The unexposed probe uses “possesses” and “spotted”. These whole words are outside the two teaching streams. The context results establish that the reader can use supplied distinctions. They do not demonstrate discovery of synonyms from unrestricted language or transfer to previously unseen words.

## Reproduction

Three fresh training runs used the original teaching stream, four passes, 400 optimizer updates, batch size eight, and the same 6,400 supervised next-token positions per seed. All neural training used the RTX 3080. Scoring used CPU FP32, frozen weights, and no answer choices. All facts used for training were directly observed. No derived answers or external benchmark data were used. Use a fresh output directory and the archived v4.1.6 A checkpoints.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$out = 'checkpoints/v417-repeat'
$prior = 'G:/dev-slm-v416/checkpoints/v416'
& $py -m dev_slm_liquid.study_v412 $tok $out --arms v417
$env:OMP_NUM_THREADS = '1'
& $py -m dev_slm_liquid.score_v417 $tok $out --prior $prior
& $py -m dev_slm_liquid.report_v417 $tok $out "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v417.py
```

For inference, load `dev_slm_liquid.study_v412.restore(Path("checkpoints/v417-repeat/1701/v417.pt"))`. The context table is opt-in and rebuilt from its teaching sentences by `dev_slm_liquid.context_v417.attach(model, tok, "context")` on a separate frozen CPU instance. The default model has no table.
