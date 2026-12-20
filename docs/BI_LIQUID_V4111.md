# Bi-Liquid BACA v4.1.11

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v4.1.9 reference](BI_LIQUID_V419.md) · [Full scorecard](../reports/bi_liquid_v4111.json)

**Keep the coverage repair as an opt-in control. Drop this contextual scorer from the combined candidate.** All four main comparisons start from the frozen v4.1.9 exports, independently of query tracking. Only the small projection heads were trained.

## Transfer to new assignments and wording

Each cell counts strict successes out of 336 per column. There are 16 worlds × seven verb pairs × three seeds. Each success requires both queries under both assignments, with free generation and a newline. Direct questions use “The teacher owns the”. The alternate frame uses “The thing the teacher owns is”. Reverse puts the alternative vocabulary into the records. The same worlds recur across columns. The new frame and the auxiliary probes were used only for evaluation.

| Reader | Direct forward | Direct reverse | Thing forward | Thing reverse | Total /1,344 |
|---|---:|---:|---:|---:|---:|
| Frozen v4.1.9 | 128 | 48 | 39 | 15 | 230 |
| Coverage alone | 128 | 128 | 39 | 45 | **340** |
| Coverage and verb projections | 64 | 144 | 24 | 55 | 287 |
| Coverage and context projections | 64 | 134 | 24 | 50 | 272 |

Coverage alone scored 124, 124 and 92 out of 448 per seed. The contextual model scored 103, 103 and 66. Its small training-loss improvement over the verb-only model did not carry into the transfer task. It lost all 48 forward direct “own / notice” successes. The models share a lexical table, so these seeds do not sample different language corpora.

Individual direct forward “observe” answers improved from 64/192 to 192/192 with coverage. “Hold” remained at 0/192. All 110 additional strict successes from coverage occurred in reverse, in the two “hold / observe” tense patterns. Nearest-neighbor choices can shift when a missing competitor acquires a vector. No general gain in both directions was demonstrated. The carry, possess and grasp transfer pairs each still contain at least one predicate without a family. The ordinary reader can produce answers when the lexical path does not select a record.

## Additional controls

* All four readers scored 192/192 individual literal answers. None produced the expected question mark and newline on any of 192 unrelated or 192 missing-relation prompts per reader. Declining to award the lexical bonus does not ensure abstention.
* A post-fit probe put both “grasped” and “contained” records under both “teacher” and “box”. It mapped “held” to grasping for the teacher and containment for the box. No arm passed both subjects under both assignments in any of 48 world-seed cases. The context scorer chose the grasping answers on both subjects. This artificial contrast tests sensitivity to the visible subject. It does not resolve natural ambiguity or distinguish holding an object from holding a meeting with the same subject.
* The coverage-only replay matched every original tense, lexical, structured and memory count by seed. Reverse transfer improved from 384/1,152 to 720/1,152. All 336 additional successes came from “hold / observe” records (144 direct and 192 composed). Forward transfer on that pair stayed at zero.

## Design and controls

The [coverage reader](../dev_slm_liquid/context_v4111.py) retains every v4.1.9 entry. Inferring all missing regular forms from any two attested words exceeded the size ceiling. The narrower rule requires an attested base and past with a missing third-person singular, skips collisions, and takes the normalized mean of the two vectors. It adds 330 triples, or 17,820 entries. Supply of grammar is explicit. Artifacts count integer and Boolean lookup values. Coverage costs 2,456,283 stored entries and either learned arm costs 2,460,379. No weights are downloaded.

This is a small test of contextual comparison using existing 48-dimensional story features. Each scorer uses two bias-free 48 × 32 projections and one 32 × 32 map. One projection gates verb features using the preceding word in stories and the anchored subject at inference. The capacity control feeds it the verb instead. The model averages lexical and learned cosine scores and retains the exact-match rule and confidence thresholds. The compact pilot omits object-side context, complete sentence representations and backbone continuation. These limits matter where the visible subject provides little disambiguation.

[Training](../dev_slm_liquid/study_v4111.py) reuses the pinned v4.1.8 TinyStories prefix, document deduplication and leakage filter. The same filtered stream contains 133,701 stories. We take the first 32,768 stories with at least two eligible positions, capped at eight per story. A position follows a recognized predicate and an article. The training target is the first BPE token after the article. A differentiable copy distribution looks back at earlier positions in the same story, with a 10% uniform component. This gives the score a gradient without training against the discrete inference decision. It is a restricted next-token prediction task. The scorer learns most from repetitions, a potential reason the loss transfers poorly.

The seven alternative evaluation pairs are excluded as predicate families from these updates. The underlying story vectors already saw the filtered corpus. No derived answer supervision or new text was supplied. The two learned arms match initialization by seed, order, 147,505 events, 114,737 next-token targets, 256 updates, batch size 128, AdamW learning rate 0.001 and weight decay 0.1. This optimizer is for the small standalone heads only. The frozen arms receive no updates. The comparison between the two learned arms isolates context at equal capacity. Comparison with coverage alone also varies the amount of optimization.

## Reproduction

Use the original pinned prefix and frozen v4.1.9 bundles. The local cache is verified against a digest of the NumPy archive on the study runtime. Use a fresh output directory.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$base = 'G:/dev-slm-v419/checkpoints/v419'
$stories = 'G:/dev-slm-v418/checkpoints/v418/stories.prefix'
$out = 'checkpoints/v4111-repeat'
& $py -m dev_slm_liquid.study_v4111 $tok $base $stories $out
foreach ($seed in 1701,1702,1703) {
    & $py -m dev_slm_liquid.score_v4111 $tok $base $out $seed
    & $py -m dev_slm_liquid.replay_v4111 $tok $base $out $seed
}
& $py -m dev_slm_liquid.report_v4111 $tok $base $out "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v4111.py
```

For a local compatibility check, installing the repaired table on the v4.1.10 cursor retained 118/120 repeated cycles, 113/120 middle-branch pairs and 80/96 reverse direct “hold / observe” comparisons across the two new tense patterns. This small cross-branch check is separate from the factorial study and from the scorecard.

No external benchmark or NextLat objective was used. The inference options remain separate from the original loader.
