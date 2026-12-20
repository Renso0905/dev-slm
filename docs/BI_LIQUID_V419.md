# Bi-Liquid BACA v4.1.9

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen v4.1.8 baseline](BI_LIQUID_V418.md) · [Scorecard with individual seeds](../reports/bi_liquid_v419.json)

**v4.1.9 raised strict success across the tense grid from 34.0% to 66.7%.** The gain covers two of three verb pairs. “Hold / observe” regressed, and reversing which verbs appear in the records exposed a second weakness. Keep v4.1.8 for comparison.

## What changed

Each export contains its original v4.1.8 backbone, revision policy and pooled TinyStories table. No additional text, pretrained weights, gradient steps or entailment examples were used. The [new reader](../dev_slm_liquid/relations_v419.py) fits one normalized average of the original 48-dimensional story vectors per inflection family. It weights attested forms equally. English suffix rules and an explicit irregular past-tense list supply grammatical knowledge, including “see / saw” and “have / had”. They do not supply synonym pairs such as “own / have”. The association between *different* verbs comes from similarity of the fitted vectors.

The fit requires all three regular forms or two attested irregular forms and drops ambiguous memberships. It covered 1,351 forms in 458 families. This is a morphology-assisted inference experiment. The three backbones have different initializations. All three use the same fitted lexical extension. They provide no estimate of variation across corpus samples.

At the first [evidence step](../dev_slm_liquid/walk.py), the reader compares the complete word after the first visible source entity against the corresponding words in that entity's records. Words may span up to four BPE pieces. The next boundary must be visible. A literal word wins the lexical comparison. Otherwise a unique maximum needs cosine similarity above 0.25 and a margin above 0.05 to receive the existing scale of +12 on the branch score. The ordinary walk can still produce an answer when the lexical comparison declines to choose. This assumes short directed statements and a single-token source. It handles neither arbitrary syntax nor questions where the **time of the event** changes which fact is true.

| Resident component | Entries |
|---|---:|
| Backbone, liquid and evidence modules | 2,009,665 |
| Existing story vectors and keys | 395,920 |
| 458 predicate centers × 48 | 21,984 |
| 1,351 packed keys and family indices | 2,702 |
| Token continuation flags | 8,192 |
| **Total** | **2,438,463** |

The increase is 32,878 entries, leaving 61,537 to the 2.5M ceiling. The count includes integer and Boolean lookup entries. It excludes session state, working activations and serialized metadata, consistent with v4.1.8.

## Three-seed comparison

The [evaluation](../dev_slm_liquid/score_v419.py) uses the same development worlds for both models. In the primary experiment, records use “has / had” and “sees / saw”. Each query family has two verbs and two tenses per verb. Record and question tenses change independently, giving four record patterns × four question patterns. Each score requires **four correct free responses** across both verbs and both assignments, including the newline. Each world also has an all-tense score that requires passing every one of its 16 patterns.

There are 16 base worlds at indices 26100–26115, three families, two depths and 16 patterns per seed. That gives 1,536 strict comparisons per seed and 18,432 generated answers per model. The repeated observations are correlated. These scores describe synthetic development probes using familiar diagnostic verbs.

| Seed | v4.1.8 /1,536 | v4.1.9 /1,536 |
|---|---:|---:|
| 1701 | 512 (33.3%) | 1,024 (66.7%) |
| 1702 | 544 (35.4%) | 1,024 (66.7%) |
| 1703 | 512 (33.3%) | 1,024 (66.7%) |
| **Total** | **1,568/4,608** | **3,072/4,608** |

| Question verbs | v4.1.8 direct /768 | v4.1.9 direct /768 | v4.1.8 two hops /768 | v4.1.9 two hops /768 |
|---|---:|---:|---:|---:|
| Own / notice | 224 | 768 | 256 | 768 |
| Keep / watch | 288 | 768 | 304 | 768 |
| Hold / observe | 256 | 0 | 240 | 0 |

Strict success across **all 16 patterns** rose from 0/288 to 192/288 world, seed, family and depth combinations. Perfect consistency can also mean consistently choosing the wrong relation. The new reader drops “observe” because “observes” is outside the original table. The pooled vector for “hold” is closer to “see” (0.347) than “have” (0.213). The “hold / observe” correspondence is itself context dependent. A person holding an object need not own it.

### Controls and limits

| Reader | Strict comparisons /4,608 | Passed every tense /288 |
|---|---:|---:|
| v4.1.8 | 1,568 (34.0%) | 0 |
| v4.1.9 matcher using individual word vectors | 1,568 (34.0%) | 0 |
| v4.1.9 using predicate centers from shuffled stories | 2,496 (54.2%) | 96 |
| v4.1.9 using ordered stories | 3,072 (66.7%) | 192 |

Both controls leave the category reader and all backbone parameters fixed. The individual-word control bypasses the inflection averages while keeping whole-word matching, the same thresholds and the same branch bonus. Its overall score ties the baseline despite differences by family. The shuffled control fits only the new predicate centers from v4.1.8's within-story permutation. It preserves word frequencies, topic and morphology. It also passes every “own / notice” case. All 576 additional strict successes with ordered stories come from “keep / watch”. The 32.6 percentage point gain over baseline cannot be attributed entirely to learning from word order.

This experiment used familiar vocabulary to develop the matcher. The tests measure transfer to new combinations of assignments and tenses. They do not establish generalization to unseen verb families.

On the original 24-world lexical probe, “owned / sees” and “kept / watches” both moved from 0/72 to 72/72. “Holds / observed” fell from 72/72 to 0/72. “Runs / walked” and “sleeps / smiled” went from 72/72 to 0/72 against arbitrary possession/perception labels. This rules out perfect reproduction of those two misleading mappings. It does not establish correct rejection of unrelated verbs.

A post-fit reverse test puts the alternative verbs in the records and asks using “have / see” forms in the opposite tense on indices 27500–27515. Across the four record patterns and both depths, the total increased from 144/1,152 to 384/1,152. All 384 successes came from “keep / watch”. “Own / notice” fell from 48/384 to 0/384. Cosine similarity is symmetric, but choosing the nearest competitor is directional. “Have” is closer to “notice” (0.533) than “own” (0.425), even though “own” prefers “have” to “see” (0.341). General bidirectional semantic equivalence remains open.

## Preservation checks

Both versions were evaluated from disk on CPU FP32. Per-seed scores matched on every original structured, rewording and memory panel outside the separate lexical stress probe.

| Check | v4.1.8 | v4.1.9 |
|---|---:|---:|
| Direct, names, two-hop, renamed two-hop, original synonym and synonym two-hop (each) | 360/360 | 360/360 |
| All three requested depths | 120/120 | 120/120 |
| Four-link branch | 120/120 | 120/120 |
| Cycles | 112/120 | 112/120 |
| Reworded, with and without synonyms (each) | 306/360 | 306/360 |
| Alternate category wording | 354/360 | 354/360 |
| Retention, revision with neighbor, noise, recovery, reversed order and two reversals (each) | 360/360 | 360/360 |
| 16-subject capacity | 768/768 | 768/768 |

## Reproduction

Use the v4.1.8 inference bundles and the original ordered and shuffled story tables. Run in a fresh output directory. The scorecard compiler verifies the original seed and corpus fingerprints, per-section identities, entry counts, denominators and baseline replay.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$base = 'G:/dev-slm-v418/checkpoints/v418'
$out = 'checkpoints/v419-repeat'
& $py -m dev_slm_liquid.bundle_v419 $tok $base $out
foreach ($arm in 'v418','v419') {
    & $py -m dev_slm_liquid.score_v419 $tok $base $out $arm
}
foreach ($arm in 'unpooled','shuffled') {
    & $py -m dev_slm_liquid.score_v419 $tok $base $out $arm --sections lexical tense
}
& $py -m dev_slm_liquid.report_v419 $base $out "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v419.py
```

To load a standalone inference bundle in the local worktree, use the versioned loader. The underlying neural design remains v4.1.8. The v4.1.9 bundle installs and validates the additional reader.

```python
from pathlib import Path
from dev_slm_liquid.bundle_v419 import load_bundle

model = load_bundle(Path("checkpoints/v419/1701/v419.pt"))
```
