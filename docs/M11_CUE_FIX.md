# M11 after correcting one-link opposition

**Keep the original M10b checkpoint as the performance reference and use the corrected generator for future training.** On the corrected data, the 50% cooperative branch improved two-hop accuracy by two answers and lost one three-hop answer. The two models tied on the isolated 48 chains. Neither cleared a mastery gate. [Machine-readable results](../reports/m11_cue_fix.json) include the paired comparisons, retrieval checks and fixed-evidence diagnostics.

## Mode B results

All rows use seed 1701. Scores are correct answers on the unmodified external benchmark with no supplied premises or session history.

| Model | Mutual /702 | Combinatorial /750 | Overall /1,452 | Isolated /1,332 | Validation loss |
|---|---:|---:|---:|---:|---:|
| Historical M10b | 350 | 202 | 552 | 520 | 1.61769 |
| Historical M11 50% | 346 | 200 | 546 | 515 | 1.61731 |
| Corrected M10b | 342 | 198 | 540 | 509 | 1.61770 |
| Corrected M11 50% | 340 | 199 | 539 | 509 | 1.61720 |

Against the corrected baseline, M11 fixed seven answers and lost eight. The overall change was −0.07 percentage points with a paired 95% interval of −0.55 to +0.35. M11 used 6.10 GB peak allocated GPU memory versus 4.74 GB for M10b. It added 42,736 parameters. The small drop in validation loss reflects next-token prediction on memory-free text. It did not translate to better overall entailment.

Compared with the corresponding historical models, the corrected M10b changed by −0.83 points [−1.47, −0.21] and M11 by −0.48 [−1.12, +0.07]. The M10b losses span several relation families. Its official opposition totals stayed at 48 mutual and 13 combinatorial. The fixed-evidence one-link opposition/sameness result improved from 14 to 17 complete pairs out of 32 on both models. Balanced two-link opposition improved from 1 to 2 and temporal two-link stayed at 0. These small diagnostics use 16 underlying worlds. The official intervals resample whole chains 5,000 times. They capture variation across chains in this one seed, with no correction for multiple comparisons.

## Separating memory selection from reading

The reader sometimes follows a bridge to additional evidence and revises its initial choice. Comparing the logged first and final answers shows a tradeoff.

| Corrected model | Mutual, first → final | Combinatorial, first → final | Overall, first → final | Total calls |
|---|---:|---:|---:|---:|
| M10b | 359 → 342 | 188 → 198 | 547 → 540 | 3,930 |
| M11 50% | 353 → 340 | 187 → 199 | 540 → 539 | 3,919 |

The first answer still uses eight core passes and episodic memory. The official results use the final answer. Disabling revision would cost correct combinatorial answers on both runs.

**Evidence swap.** The two corrected models ended with different ordered evidence groups on 99 of 1,452 trials. Those trials accounted for all seven M11 wins and six of its eight losses. I replayed all 99 using each model with both sets of evidence. The replay checked trial identities, group order, completeness and exact reproduction of the original predictions with each model’s own sources. It did not search again or change the question or candidates.

| Reader on the 99 changed trials | M10b evidence | M11 evidence |
|---|---:|---:|
| M10b | 25 | 28 |
| M11 50% | 25 | 26 |

M11 did not lead under either fixed evidence set. The small differences suggest testing selection separately from the final read in the next branch experiment. These are post-hoc diagnostic counts on a selected subset, outside the official score. The replay uses the final selection, which can depend on a model’s confidence.

## Can the model address individual facts without a second encoding?

[The new diagnostic](../dev_slm/eval/fact_keys.py) reads the same observations once through the joint Prelude. It pools the resulting token states within each original observation and applies the existing key projection. Only the query-dependent memory bias changes. The original key is reused exactly for single-fact groups. This avoids spurious differences from rounding. Neither the core attention keys and values nor the trained parameters change.

| Fixed evidence | M10b group → fact keys | M11 group → fact keys |
|---|---:|---:|
| One link, normal grouping /256 pairs | 150 → 150 | 145 → 145 |
| One link, forced joint grouping /256 pairs | 20 → 103 | 22 → 95 |
| Two oppositions /256 pairs | 17 → 23 | 17 → 21 |
| Two oppositions with balanced mentions /256 pairs | 6 → 16 | 6 → 17 |
| Immediate vs final event /256 pairs | 10 → 9 | 9 → 11 |
| Four temporal link switches /128 worlds | 3 → 0 | 5 → 0 |
| Four opposition link switches /128 worlds | 4 → 0 | 4 → 0 |

The largest gain comes from forcing two normally separate facts into one group. Even after the gain, M11 solved 95 pairs there versus 145 with normal grouping. With balanced two-link evidence, M11 gained 4.30 percentage points [1.17, 7.42]. Neither model solved both label assignments in a single balanced two-link world using fact keys. Moreover, neither solved a complete four-way link switch with fact keys. **Keep the original memory reader as the default.**

These are exploratory tests using 128 worlds sampled with seed 84624 and names outside the procedural training pool. Each cue world uses two assignments of the middle and endpoint names. A complete pair requires both questions correct on the same facts. A link-switch world instead varies each of two links independently and requires four correct choices. The full answer and newline are scored with eight passes. Ties count as incomplete. Intervals resample whole worlds 5,000 times. No external benchmark prompts are used in this test.

**Implication for cooperation.** On the original 16-world fixed-evidence suite, disabling the trained branch reduced plain two-opposition pairs from 2 to 1 out of 32. It left all five other pair totals and all four complete-group totals unchanged. The next useful comparison is a small branch that combines the pre-read query and the memory-only result to update the next query. Compare it against an equally sized additive update with the same inputs. Retain group context, hold evidence fixed and require gains when either link changes before increasing the group size.

## What changed

In [the diverse generator](../dev_slm/data/cue_diverse.py), one-link mutual examples were using the cue for a two-edge chain. For example, the observation “spindle is the opposite of chapel” led to a prompt asking for a synonym of chapel, with spindle as its completion. With the corrected generator, one opposition calls for the opposite in either direction. Two oppositions still compose to sameness. Tests cover both directions using direct prompts and cloze completions for all seven relation families.

A replay of seed 1701 reproduced the historic input and packing digests. The change affected **3,640 of 131,072 procedural prompts**, including 14.0% of the 25,922 one-link mutual examples. It left the target token sequences, foils and packed observations identical. New training summaries record `curriculum.cue_version = 2`. The historical training exposure begins with `503fa13c`, the corrected exposure with `c503ca31` and the common packing digest with `e7acbb36`.

Both corrected checkpoints started from Stage 2 (`ce4fa4ca`) and used seed 1701, the same window plan, 512 updates and 1,572,864 scored targets. The base learning rate peaked at 0.00006. The M11 branch used a 10× multiplier, as in the original pilot. No benchmark questions, answers or external weights entered training. The optional fact-key intervention below was off during training and official evaluation.

## Reproduction

Use the repository virtual environment, local Stage 2 source, frozen store, tokenizer and shards. The scorecard also checks the original M10b and M11 pilot artifacts listed in [the sweep](M11_SWEEP.md). Choose an unused output directory under `runs`. Existing checkpoints and scorecards are preserved.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$py = '.\.venv\Scripts\python.exe'
$root = 'runs/m11_cuefix_repeat_1701'
foreach ($pct in 0,50) {
    $run = "$root/p$pct"
    & $py -B -m dev_slm.train.continuation --curriculum cue_diverse_bound --scn-percent $pct --steps 512 --seed 1701 --output $run
    if ($LASTEXITCODE) { throw "Training failed at $pct%" }
    $ref = @()
    if ($pct -eq 50) {
        $ref = @('--reference-run',"$root/p0",'--reference-log',"$root/p0-eval/candidate.json")
    }
    & $py -B -m dev_slm.eval.m11 --run $run --output "$run-eval" --mode-b @ref
    if ($LASTEXITCODE) { throw "Evaluation failed at $pct%" }
    & $py -B -m dev_slm.eval.fact_keys --run $run --output "$root/keys$pct.json"
    if ($LASTEXITCODE) { throw "Fact-key diagnostic failed at $pct%" }
}
& $py -B -m dev_slm.eval.cue_fix --root $root --output "$root/scorecard.json"
```
