# Bi-Liquid BACA · Format transfer below 3M

**Changing the wording between moves helped the Core use two familiar vocabularies together.** The gain appeared on two of three seeds. Word order remained brittle, and story prediction regressed. Keep the default model unchanged.

This study for [issue #60](https://github.com/Renso0905/dev-slm/issues/60) includes 12 primary fits and six exploratory fits. All start from frozen copies of the same three project checkpoints.

## Why this test

In [#91](BI_LIQUID_INTERACTIONS.md), changing a two-word question from `up day` to `day up` reduced success from 97/144 opposite pairs to zero. Here the Core gets practice with varying input formats. We keep the underlying game unchanged across versions, including the order of the demonstrations.

Each example starts with a word on a three-word wheel and two cues. The next word moves one step around that wheel in one of two directions. For example, the following versions encode the same move.

| Form | Example | Practice |
| --- | --- | --- |
| XAB | red up day green | Original |
| XBA | red day up green | Varied |
| AXB | up red day green | Varied |
| ABX | up day red green | Varied |
| BXA | day red up green | Held out |
| BAX | day up red green | Held out |

A is up/down and B is day/night. The varied arms also see high/low for A or light/dark for B. A single move never uses both substitutions during practice. The stress test uses hot/cold and summer/winter, absent from game practice. These are arbitrary paired labels in a synthetic grammar. Success here would provide limited evidence about natural English.

In the [protocol](BACA_FORMAT_PROTOCOL.md) the three questions are scored separately. Can the model handle reversed cues? Can it combine the two alternate vocabularies? Can it handle two reserved arrangements? For the first two questions the change applies to just the records, just the query or both. The structure test uses each reserved arrangement throughout the problem.

## Training and isolation

Each seed (1701–1703) starts at the corresponding agreement checkpoint from #91. All 18 RTX 3080 fits use four passes and the same optimizer and schedule as #91. Only the learned Core changes. The budget of **2,883,067 entries** includes the retained parent and lexical tables. Each continuation uses **1,449,984 predictions** (768 batches × 32 plays × 59 next tokens). Each triple of batches practices single-cue rules, agreement rules and the old wheel game in that order. All positions contribute to causal prediction. The learner gets no rule labels, answer choices, entailment supervision or evaluation examples. The external harness stays sealed.

- **Fixed** continues with the original words and order.
- **Separate** chooses one arrangement and vocabulary for an entire play.
- **Mixed** reassigns them between moves. Separate and mixed have the same counts of each arrangement and vocabulary combination at every move position in a batch. Each arrangement uses original words half the time, with one quarter each for the A and B replacements. The assignments to individual examples differ.
- **Shuffled** exchanges outcomes independently between opposite twins on the mixed stream, retaining the moves across the batch at each position. Rehearsal is identical across all arms.

An independent decoder checks the serialized training data, compares each coherent move with fixed practice and checks both vocabulary and order exclusions. It never processes model inputs at inference. The evaluator verifies frozen weights, stream fingerprints and checkpoint identity.

## Scoring

The evaluation uses new orders for exception rules, where one cue combination reverses the direction of the other three. These rules are absent from coherent practice. Each problem shows all four combinations from each of three starts on one wheel. The query uses the opposite wheel and neither possible answer appears in the prompt. Every prompt has an opposite twin with the same word counts and query, but reversed move directions. A pair requires both answers, and a complete group requires all four pairs. There are 12 groups repeated across three seeds per format. The 1,440 prompts are distinct, but the 15 versions reuse the same problems. Treat these as paired development results.

The neural path predicts freely over the full vocabulary with frozen input and output layers. No engineered reader, cursor or pointer participates. Both reader controls receive the full prompt plus six pages. We also replay each varied model with learned matching disabled and with only the three query words.

For a format to pass, its complete-group rate must exceed each of the starting, fixed, shuffled, two reader and matching-disabled controls by at least ten percentage points. At least two seeds must improve against each control and none may lose. Every component must pass to claim its category. The comparison of mixed against separate uses the same margin and seed requirements. We also count groups solved on the original and every version in a category by the same seed.

## Primary results at four passes

Each cell is a complete-group count out of 36. Both reader controls, shuffled practice and query-only decoding solved zero groups across all versions. Separate and mixed saw the same formats equally often.

| Test | Prior | Fixed | Separate | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Original | 24 | 24 | 20 | 20 |
| Reversed cues everywhere | 0 | 0 | 18 | 18 |
| Reversed in records only | 0 | 0 | 5 | 11 |
| Reversed in question only | 0 | 0 | 6 | 12 |
| Alternate A | 0 | 0 | 19 | 20 |
| Alternate B | 6 | 5 | 17 | 21 |
| Both alternate vocabularies | 0 | 0 | 17 | 21 |
| Both in records only | 0 | 0 | 0 | 20 |
| Both in question only | 0 | 0 | 0 | 20 |
| Practiced AXB | 0 | 0 | 23 | 24 |
| Practiced ABX | 0 | 0 | 20 | 22 |
| Reserved BXA | 0 | 0 | 0 | 0 |
| Reserved BAX | 0 | 0 | 0 | 0 |
| BAX with both alternate vocabularies | 0 | 0 | 0 | 1 |
| Words absent from game practice | 0 | 0 | 0 | 0 |

**Vocabulary transfer passed for mixed practice.** All 20 original groups solved by that arm also passed every combined-vocabulary change (0, 11 and 9 across seeds). Separate practice got 17 groups when the alternate words appeared throughout the prompt, but none across either change between records and question. Mixed beat separate under the paired criterion in both of those tests. Of the 20 groups correct with alternate words only in the question, 19 also produced every newline correctly.

**Cue reversal was partial.** Mixed practice recovered 18/36 with reversed cues everywhere, including 12 groups for seed 1702 and six for 1703. Only 1702 transferred consistently when just one side changed. Eleven groups survived all reversal variants and the original. This falls short of the two-seed requirement. Separate practice also missed that requirement.

**Novel arrangements remained difficult.** Although mixed practice got 24/36 and 22/36 on the two practiced arrangements that move X, neither reserved arrangement yielded any complete groups with the original words. Both begin with B, a role never seen first in this schedule. The next comparison addresses that limitation.

All four cue combinations were visible in the examples. The results support applying a demonstrated mapping across selected vocabulary changes. They leave inference of missing cases, free-form language and general entailment open.

## Retention and costs

The earlier wheel game uses the #89 audit and includes newline. Story loss is the mean negative log likelihood on 16,384 previously filtered confirmation positions. Lower is better.

| Continuation | Old wheel pairs /432 | Story loss |
| --- | ---: | ---: |
| Prior | 432 | 10.544 |
| Fixed | 423 | 10.537 |
| Separate | 399 | 11.993 |
| Mixed | 432 | 13.455 |
| Shuffled | 425 | 13.562 |

Mixed practice preserved the old wheel skill. It lost four groups on the original exception format, and story loss rose on all three seeds. General language retention needs an explicit test alongside further synthetic practice. No live bank session or adaptive stopping policy was exercised.

On combined vocabulary in both the records and question, mixed practice solved 5, 9, 21 and 21 groups at one, two, four and eight passes. Eight passes left both unpracticed arrangements at zero. This is a fixed-depth replay, with no model selection or latency claim.

## Exploratory follow-up on position coverage

After seeing the structural failures, we repeated mixed and shuffled training from the same three #91 checkpoints. We changed one practiced order, replacing AXB with BXA. With XAB, XBA, BXA and ABX, each role now occurs in each position. The actual moves, vocabulary draws, shuffle decisions and other orders stayed identical. We reused the evaluation prompts. Replaying the primary study reproduced every original score and hash.

| Arrangement | Primary mixed | Follow-up mixed | Follow-up interpretation |
| --- | ---: | ---: | --- |
| BXA | 0 | 24 | Now practiced |
| AXB | 24 | 9 | Now held out, partial transfer on two seeds |
| BAX | 0 | 1 | Held out both times, gain on one seed only |

The matched shuffled control scored zero groups. The follow-up missed the structure criterion because BAX failed. Merely seeing each role in each position was insufficient in this comparison. The design changes exposure to two orders together, so their effects cannot be isolated. The vocabulary criterion still passed, with 15 groups solved jointly across all three vocabulary changes and the original. The follow-up kept 424/432 old wheel pairs and had a story loss of 13.946. The corresponding shuffled arm scored 417/432 with a loss of 14.168.

## Reproduce

Use the project Python environment with a fresh output directory. Use the same paths for `$tok`, `$root`, `$wheels`, `$previous` and `$cache` as in [#91](BI_LIQUID_INTERACTIONS.md). Set `$interactions` to the directory with the three pinned #91 agreement blocks. Input checkpoints and data are local and excluded from Git. Fresh training may produce different weights.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/formats-repeat'
python -m dev_slm_liquid.format_train $tok $root $wheels $previous $interactions $out
python -m dev_slm_liquid.format_probe $tok $root $wheels $previous $interactions $out
python -m dev_slm_liquid.format_eval $tok $root $wheels $previous $interactions $out --cache $cache --dest "$out/report.json"
```

The [scorecard](../reports/bi_liquid_formats.json) stores the two format codes (records then query), fingerprints, seed results and controls. The final digit in a code means original words (0), alternate A (1), alternate B (2), both (3) or new game words (4). Vectors give first-token hits /96, opposite pairs /48, complete groups /12, strict groups including newline /12 and newline count /96. The `solved` field lists the four-pass group indices. Timings may overlap other jobs.
