# Bi-Liquid BACA v4.1.8

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [v4.1.7 comparison](BI_LIQUID_V417.md) · [Per-seed results](../reports/bi_liquid_v418.json)

**Use v4.1.8 for the synthetic revision and structured reasoning experiments.** It recovered every tested revision, protected against a single false observation and retained the v4.1.7 reasoning scores. The story vectors improved question rewording. The verb probes expose a strong grammatical shortcut, so reliable synonym understanding remains open.

## What counts as correct at all depths?

Consider three supplied records. The teacher saw the doctor. The doctor has the map. The map is green.

| Requested endpoint | Expected answer | Required links |
| --- | --- | ---: |
| Who did the teacher see? | doctor | 1 |
| What did that person have? | map | 2 |
| What color was the item? | green | 3 |

These are three separate prompts over the same records. All readers run four Core passes for each prompt. The test varies which person, item and color each link leads to, using two assignments per link. A world counts only if **all 3 × 8 = 24 generated answers** are correct, including the newline. This measures the requested depth of the answer. It does not assert that every internal pass is correct, that the model follows a unique reasoning procedure, or that every possible chain length works.

Forty synthetic worlds per training seed give 120 world-seed evaluations and 2,880 generated responses. The same worlds recur across seeds. In the direct and two-hop panels a world must pass both query verbs under both record assignments. There are 120 such worlds per seed. All results are development measurements. The public benchmark and the sealed entailment suite were untouched.

## Matched results

| Reader | Direct /360 | Names /360 | Two hops /360 | Renamed two hops /360 | All depths /120 | Four-link branch /120 | Cycle /120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 specific | 360 | 360 | 360 | 346 | 120 | 120 | 0 |
| v4.1.7 | 360 | 360 | 360 | 360 | 120 | 120 | 112 |
| v4.1.8 revision only | 360 | 360 | 360 | 360 | 120 | 120 | 112 |
| **v4.1.8 with story vectors** | **360** | **360** | **360** | **360** | **120** | **120** | **112** |

The four-link test varies a third-link branch and the property assignment across eight combinations. The first two links are fixed within each world. This is a limited test of longer traversal. In the cyclic test a fourth step can move past the requested third endpoint. The three v4.1.8 cycle scores were 40, 40 and 32 out of 40. [Generators and scoring](../dev_slm_liquid/score_v418.py) use free generation without choices or teacher forcing.

### Adaptive revision

| Reader | Revision and neighbor /360 | One false observation /360 | Recovery /360 | Reversed order /360 | Two reversals /360 | 16 subjects /768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 specific | 355 | 0 | 340 | 357 | 357 | 762 |
| v4.1.7 | 240 | 54 | 243 | 240 | 360 | 768 |
| **v4.1.8** | **360** | **360** | **360** | **360** | **360** | **768** |

All three readers scored 360/360 on retention, old and new facts, both panels and unchanged repetitions. Revision on seed 1701 rose from 0/120 to 120/120. The new stress panels use separate development indices starting at 18000. The one-error panel expects the prior response after a single conflicting read. Recovery adds a confirming observation. This assumes isolated contradictions may be noise. A genuine unmarked change can therefore take two observations to propagate.

[Revision](../dev_slm_liquid/revision.py) is a bounded, evidence-dependent rule. The private state keeps up to four confirmed action records and one pending contradiction per subject. An explicit correction is immediate. A repeated contradiction or a second conflicting action of the same kind commits the pending change. Agreement cancels the pending proposal. The existing liquid cell replays the confirmed features into a clean matrix for the affected subject. It never reads an answer directly from the record. Forks, panels, eviction and the shared fallback retain their existing boundaries. Correlated noise can still cause a false revision. The thresholds are fixed and the transient records increase session memory and write computation.

### Developmental language

| Frozen reader | Direct synonyms /360 | Synonym two hops /360 | Reworded /360 | Reworded with synonyms /360 | Alternate noun /360 | Cycle /120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4.1.5 specific | 0 | 0 | 0 | 0 | 0 | 0 |
| v4.1.7 and revision-only v4.1.8 | 0 | 0 | 0 | 0 | 0 | 112 |
| Story vectors, individual endpoints | 360 | 312 | 126 | 126 | 213 | 35 |
| Pooled, shuffled stories | 360 | 360 | 198 | 198 | 0 | 112 |
| **Pooled, ordered stories** | **360** | **360** | **306** | **306** | **354** | **112** |

The original v4.1.7 table with deliberately grouped contexts is excluded. The v4.1.8 table is fit from scratch, using a [pinned TinyStories training file](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-train.txt). Of 183,813 complete documents in the first 160 MiB, the [filter](../dev_slm_liquid/language_v418.py) excluded 48,485 and deduplicated 1,627, leaving 133,701 stories and 22,071,734 lowercase word occurrences. It applies the project's 53-chain filter, rejects documents containing multiple distinct nodes of any chain, excludes recognizable question frames, and keeps context windows within each story. The control permutes words within the same filtered documents before fitting. This retains topic and vocabulary information.

The model uses positive pointwise mutual information of left and right contexts at distances one and two, discounted for low counts and factored into 48 dimensions. No pretrained weights, hand-assigned synonym groups, or composed targets enter that fit. A visible subject anchors routing. The [lookup](../dev_slm_liquid/semantics.py) uses a similarity margin for unmatched predicates. The first implementation let a category word bias individual endpoints. It lost 77 cycle worlds relative to v4.1.7. After inspecting those development failures, the final version pools intermediate and terminal endpoints separately and abstains on ambiguous noun phrases. That change was selected on this development set, and needs independent confirmation.

The best evidence for useful language structure comes from the difference in rewording and the alternate noun “object” between ordered and shuffled stories. The earlier scorecard key `unexposed` refers to the old “possesses” and “spotted” pair. It is no longer a strict unseen-word test. Both story readers scored 240/360 there.

**Verb control.** Each row below uses 24 additional worlds per seed, with four required outputs per world. Intended mappings are assigned in order to “has” and “saw”. For unrelated pairs a high score reveals a shortcut.

| Pair | Ordered /72 | Shuffled /72 |
| --- | ---: | ---: |
| owns, noticed | 72 | 72 |
| keeps, watched | 72 | 72 |
| holds, observed | 72 | 72 |
| owned, sees | 0 | 0 |
| kept, watches | 0 | 0 |
| runs, walked | 72 | 72 |
| sleeps, smiled | 72 | 72 |

The reader favors present-tense words for possession and past-tense words for perception even when the meanings are unrelated. The fixed two-verb setup confounds meaning and tense. The next study should vary tense independently of relation in the records and reserve new lexical families and question forms.

## Budget and reproduction

The study replays archived seeds 1701, 1702 and 1703. The v4.1.5 specific control is the aligned v4.1.5 checkpoint with its frozen transition rule. v4.1.8 loads each v4.1.7 backbone exactly, preserving its 400-step training stream. The revision-only arm isolates the new update rule with no extra language budget. The full arm and shuffled control add equal story exposure. A single shared table per condition is used across all three backbones, so the experiment does not measure variation across independently sampled corpora.

The full reader uses **2,009,665 neural parameters + 387,840 vector values + 8,080 integer keys = 2,405,585 stored entries**. This counts the table conservatively. Session state and scratch activations are separate. A standalone initialization using `--v418` has the revision mechanism alone. The local bundles include the final story table.

```python
from pathlib import Path
from dev_slm_liquid.bundle_v418 import load_bundle

model = load_bundle(Path("checkpoints/v418/1701/v418.pt"))
```

To reproduce on the same runtime, use a fresh output folder. Obtain bytes 0 through 167772159 inclusive of the linked train file as `stories.prefix`. The loader rejects a different digest. No stories, vectors, neural checkpoints or session stores are versioned.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$out = 'checkpoints/v418-repeat'
$a = 'G:/dev-slm-v415/checkpoints/v415'
$b = 'G:/dev-slm-v417/checkpoints/v417'
& $py -m dev_slm_liquid.language_v418 $tok "$out/stories.prefix" $out
$env:OMP_NUM_THREADS = '1'
foreach ($arm in ('specific','v417','v418')) {
    $root = if ($arm -eq 'specific') { $a } else { $b }
    & $py -m dev_slm_liquid.study_v418 $tok $root $out $arm
    & $py -m dev_slm_liquid.score_v418 $tok $root $out $arm
}
foreach ($arm in ('stories','shuffled','pooled_stories','pooled_shuffled')) {
    & $py -m dev_slm_liquid.score_v418 $tok $b $out $arm
}
foreach ($arm in ('v418','pooled_stories','pooled_shuffled')) {
    & $py -m dev_slm_liquid.transfer_v418 $tok $b $out $arm
}
& $py -m dev_slm_liquid.report_v418 $out $b $a "$out/report.json"
& $py -m dev_slm_liquid.bundle_v418 $b $out
& $py -m pytest -o addopts="" -q tests/test_liquid_v418.py
```
