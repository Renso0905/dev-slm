# Bi-Liquid BACA v6.4 — 6M (Compositional Learning)

[Model index](BI_LIQUID_BACA.md) · [Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.3 control](BI_LIQUID_V63_EXPANSION.md) · [Game generator](../dev_slm_liquid/v64_curriculum.py) · [Trainer](../dev_slm_liquid/v64_train.py) · [Evaluation](../dev_slm_liquid/v64_eval.py)

Can a conditional rule learned with many different names for the same four cue values transfer to new names? Does retrieving a previously demonstrated outcome help the model apply the rule on a different wheel?

## Paired comparisons

| Condition | Remap cue names | Copy earlier outcomes | Fits |
|---|---|---|---:|
| `control` | No | No | 6 archived v6.3 |
| `remap` | Yes | No | 6 |
| `copy` | No | Yes | 6 |
| `both` | Yes | Yes | 6 |

Each condition starts from the [same six 3M controls](BI_LIQUID_V63_RESCUE.md). Training seeds 6301/6302, 6303/6304 and 6305/6306 share readers 1701, 1702 and 1703 respectively. The preflight checks the v6.3 fingerprints, game and story streams, initial decoding, width and depth schedules before changing the game examples. The 6M architecture and optimizer are unchanged. During evaluation the control bundles must reproduce the earlier four-pass scores.

Each fit sees 1,536 updates with 16 game and 16 story windows, 59 predictions per window and 512 updates at each of two, four and six passes. That gives 2,899,968 targets per fit and 52,199,424 across the 18 new fits. Only the game examples in the conditional batches change. The remaining wheel practice and every story window are identical. All tokens use the original causal next-token loss. The trainer tests the protected reader before and after the midpoint memory revision.

## What changes inside a game

The unit of assignment is a pair of opposite plays with identical starts and cues. Each play contains 12 moves. Each of the four cue combinations occurs three times.

- **Remapping.** Choose 1,100 distinct alphabetic single-token words from the continuation story stream, excluding existing game tokens and historical test cues. Within each group of 11 words ranked by frequency, randomly reserve one for evaluation. These 100 words remain visible in stories. They never serve as cues during game training. On half the conditional pairs, sample four distinct words from the 1,000 training words. Map the four cue values consistently across both plays, retaining the order of each move. Alternate names for the same cue value map to the same word. Each seed uses 4,096 distinct ordered alphabets.
- **Copy curriculum.** Keep the first outcome for each cue combination. On the next two visits, repeat that outcome in place of the usual wheel transformation. For example, if the first outcome for a cue pair is green, its later outcomes in that play are also green. This trains retrieval using the same next-token objective. Across four successive quarters of conditional practice the copy fractions are 50%, 25%, 25% and 0%. The last quarter uses the original rule throughout.
- **Combined.** Use exactly the same paired assignments as in the individual conditions. Of 8,192 conditional pairs per fit, 4,096 use remapping, 2,048 use copying and 1,024 use both. The final quarter still includes remapping.

## Decision criteria

Lock inference at four passes and 0.625 input gain for all arms. The primary outcome is **complete conditional groups on held-out game cues**. Compare each arm to its paired control and compare the combined arm to remapping alone. Report each seed and lineage. A rise in single-word accuracy with zero complete groups leaves the primary question unresolved.

The evaluator substitutes the four symbols in both the demonstrations and the question. It uses 25 nonoverlapping alphabets per pool, 12 groups per alphabet and eight answers per group. That yields 300 groups or 2,400 individual answers per seed. The same underlying cases and demonstration orders appear with familiar cues, a 100-word sample of the training pool and all 100 reserved words. A separate copy probe asks for the first demonstrated outcome of the matching pair. Copy success alone cannot establish rule transfer.

An exploratory score counts opposite pairs with both answers correct. Each group contains four such pairs. This check was added after the first seed produced more correct individual words without solving a whole group.

Report familiar primary groups, eight historical reorders, strict wheels, story accuracy and loss, matching attention, historical unfamiliar cues and BXA/BAX orders alongside transfer. The existing six-seed development thresholds are 43,746/98,304 story hits, loss at most 2.80 nats, 42/72 primary groups, 324/576 reorders and 840/864 wheels. Training and evaluation leave the default and external benchmark unchanged.

## Reproduction

Use the verified tokenizer, filtered cache, frozen reader root, completed 3M matcher study directory and v6.3 expansion directory. Choose an unused output path.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/v64-repeat'
python -u -m dev_slm_liquid.v64_train $tokenizer $cache $v49 $rescue $out $control --preflight
python -u -m dev_slm_liquid.v64_train $tokenizer $cache $v49 $rescue $out $control
python -u -m dev_slm_liquid.v64_eval $tokenizer $cache $v49 $rescue $out $control "$out/summary.json"
```

The local plan must match the [archived preflight](../reports/bi_liquid_v64_plan.json), including pool hashes and every starting fingerprint, stream hash and depth schedule hash. The original bundle schema identifies the reader. The filename and JSON field `training_seed` identify the continuation. A completed fit has both a bundle and a JSON log. After interruption, preserve any partial files separately and use `--resume` to verify completed fits and start the rest from their pinned parents. Use one writer per output directory.
