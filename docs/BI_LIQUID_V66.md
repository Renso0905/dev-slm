# Bi-Liquid BACA v6.6 — 6M short remapping

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Earlier 6302 trace](BI_LIQUID_V65_EVIDENCE.md) · [Training](../dev_slm_liquid/v66_train.py) · [Evaluation](../dev_slm_liquid/v66_eval.py) · [Scorecard](../reports/bi_liquid_v66.json)

**Shorter remapping improved individual answers on every seed. Consistent transfer still depended heavily on 6302, and every short checkpoint lost substantial story accuracy.** Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as the default.

![Paired results at 192 and 1,536 updates by seed](BI_LIQUID_V66.svg)

## Primary comparison

We chose 192 versus 1,536 updates from the previous 6302 result. With fixed gated retrieval, the other five seeds improved from 4,674 to 6,526 correct reserved answers out of 12,000 (38.95% to 54.38%). They solved both members of 1,078 opposite pairs versus 792 of 6,000. Requiring all eight answers in a group reduced the gain to **one versus five groups out of 1,500**. The five early successes were new and the original success was lost.

| Seed | Reader | Reserved at 192 | Reserved at 1,536 | Fresh at 192 | Fresh at 1,536 | Familiar at 192 | Familiar at 1,536 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6301 | 1701 | 0 | 0 | 2 | 0 | 250 | 250 |
| **6302** | 1701 | **48** | **25** | **47** | **32** | 271 | 262 |
| 6303 | 1702 | 3 | 1 | 2 | 0 | 281 | 251 |
| 6304 | 1702 | 1 | 0 | 1 | 0 | 222 | 205 |
| 6305 | 1703 | 1 | 0 | 0 | 0 | 223 | 293 |
| 6306 | 1703 | 0 | 0 | 0 | 0 | 215 | 214 |
| **Five peers / 1,500** | | **5** | **1** | **5** | **0** | **1,191** | **1,213** |
| **All six / 1,800** | | **53** | **26** | **52** | **32** | **1,462** | **1,475** |

6302 accounted for 23 of the 27 additional reserved groups on net. Its 48 early successes included 41 new wins and seven it also solved at the end. The peer results show why an aggregate can mislead. For example, 6305 lost 70 familiar groups at 192 while 6303 gained 30.

### Is the gate responsible?

At 192 updates the five peers solved **seven** reserved groups with native retrieval and **five** with the gate. Their individual scores were nearly identical, at 6,513 and 6,526. On 6302 alone, the gate raised native performance from zero to 48 groups. Short training improved individual answers outside 6302 even without the gate. A universal +0.25 correction has little support on those peers.

| Updates | Native reserved | Gated reserved | Corrected reserved | Gated disjoint | Gated fresh | Gated reserved excluding 6302 |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | 6 | 24 | 174 | 30 | 32 | 6 |
| **192** | **7** | **53** | **226** | **52** | **52** | **5** |
| 288 | 8 | 53 | 194 | 55 | 61 | 5 |
| 384 | 5 | 28 | 216 | 39 | 37 | 4 |
| 1,536 | 1 | 26 | 143 | 32 | 32 | 1 |

All columns are out of 1,800 groups except the last, which is out of 1,500. Corrected scores supply the matching positions and measure what the model can do with that help. At 192, 6302 accounted for 210 of 226 corrected groups. At 96, 6301 solved 39 groups with corrected evidence and just one with the gate. Evidence use and access remain separate problems.

## Retention

| Updates | Gated story hits / 98,304 | Story accuracy | Familiar / 1,800 | Wheels / 864 | Historical reorders / 576 | Original groups / 72 |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | 27,373 | 27.85% | 1,645 | 854 | 440 | 55 |
| **192** | **29,379** | **29.89%** | **1,462** | **834** | **407** | **52** |
| 288 | 31,990 | 32.54% | 1,506 | 817 | 406 | 49 |
| 384 | 31,753 | 32.30% | 1,576 | 842 | 419 | 50 |
| 1,536 | 43,664 | 44.42% | 1,475 | 803 | 404 | 51 |

At 192 updates, strict wheels gained 31 pairs and story accuracy fell by 14.53 percentage points. Native story accuracy also fell from 44.44% to 29.91%. The story gap is present under both inference settings. Of the tested early checkpoints, 96 preserved the most wheels and familiar groups, while 288 scored the most fresh groups. None came close to the full continuation on stories.

**Next experiment.** Hold the total training budget and story stream fixed at 1,536 updates. Compare continuous remapping with an early remapping window followed by the original game curriculum. Track the same 192-update checkpoint through the later story training. This would test whether the early transfer gains survive while story performance catches up.

The [v6.7 phased remapping study](BI_LIQUID_V67.md) follows all six starts to 1,536 updates under four schedules.

## How to read this experiment

We used the six original Bi-Liquid BACA v6.4 remapping lineages. Each 3M balanced parent was expanded to the same 5,992,697-parameter variable-depth model. We regenerated the complete stream and depth schedule before training on the first 384 updates. This preserves the original data order, 24-step warm-up, learning rate and shuffled 2/4/6-pass training depths. The original 96-step decay starts at step 1,440, beyond all four short checkpoints. A compressed schedule with an earlier decay remains untested.

Each update uses 32 windows of 59 next-token targets, half stories and half games. The short runs processed 724,992 targets per seed, or 4,349,952 total. At step 192 the model has seen 362,496 continuation targets, one eighth of the full continuation budget. Comparisons across durations intentionally change both story and game exposure. They cannot isolate the effect of the number of remapping examples alone.

All six short runs matched the archived loss blocks at logged precision and passed the protected memory checks. All four short 6302 fingerprints matched the earlier replay. The 1,536-update models came from the original [v6.4 study](BI_LIQUID_V64.md). Each endpoint was checked against archived transfer scores. We kept all checkpoints outside version control.

### Inference and panels

Every model used four passes and 0.625 input gain. Each transfer panel has 2,400 questions per seed. A complete group requires all eight greedy full-vocabulary answers across four cue combinations and two opposite plays. The scorecard also reports individual answers, pairs and changes in solved groups against the same seed and inference setting at update 1,536.

- **Native** uses the model's own attention with zero added correction.
- **Gated** adds a fixed +0.25 multiple of the two-token suffix read at every position with a visible prior continuation. The existing confidence gate fades from full at 20% native support to zero at 40%. The coefficient was fixed across seeds from the earlier 6302 investigation. No retrieval weights were fitted in v6.6.
- **Corrected** supplies the three matching locations at the final question and reads them uniformly. It is a diagnostic of evidence use. The evaluator never supplies those locations in native or gated inference.

The familiar panel uses practiced cues. The reserved and disjoint panels reuse the two 100-word pools from v6.5. The fresh panel takes the next 100 eligible story words by frequency, outside those pools and the 1,000 training cues, with new assignments and shuffled demonstration orders using seed 6601. All panels reuse the underlying rules, targets and two-token grammar. These words can appear in stories. The fresh panel changes both vocabulary and order, so it cannot attribute a difference to either alone.

The five peers are paired comparisons across three frozen readers. Seeds 6301 and 6302 share reader 1701. The comparison at update 192 was chosen from 6302's earlier trace. The other checkpoint comparisons are exploratory. All panels are internal development tasks.

## Reproduction

Use the verified tokenizer, filtered story cache, v4.9 reader root, v6.3 rescue directory and original v6.4 continuations. Choose a fresh output directory. The training command writes the plan before fitting. Evaluation verifies each snapshot and writes a compact combined scorecard.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$out = 'checkpoints/v66-repeat'
$common = @($tokenizer, $cache, $root, $rescue, $v64, $out)
python -u -m dev_slm_liquid.v66_train @common
python -u -m dev_slm_liquid.v66_eval @common "$out/report.json"
python -m pytest -q tests/test_liquid_v66.py tests/test_liquid_v65_evidence.py tests/test_liquid_v65_gate.py
```
