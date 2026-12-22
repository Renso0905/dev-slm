# Bi-Liquid BACA v6.5 — When seed 6302 learns to use evidence

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Seed study](BI_LIQUID_V65_SEED.md) · [Transplants](BI_LIQUID_V65_TRANSPLANT.md) · [Scorecard](../reports/bi_liquid_v65_evidence.json)

**6302 first separates clearly from the other five seeds during 3M rehearsal, around updates 1,396–1,440.** A weaker directional signal appears much earlier. The sharp change is that its sign starts to agree with how the model interprets it. The first 192 updates of 6M remapping strengthen that agreement further. The model still struggles to retrieve the right evidence on its own.

![Six rehearsal trajectories and the 6302 remapping trajectory](BI_LIQUID_V65_EVIDENCE.svg)

## How we measured it

Each prompt has twelve demonstrated moves. Three match the final question's two cue words. We read the scalar the Core writes at each outcome, before attention or tanh. The visible moves determine forward and backward direction. The reserved panel contains 2,400 questions, arranged in 1,200 pairs with opposite moves and 300 groups requiring eight correct greedy answers. Each seed saw the same panel.

- **Direction sign** counts a negative mean of the three matching writes for forward and a positive mean for backward. We fixed that convention for every seed based on the earlier 6302 study. A low score can mean a consistent opposite convention.
- **Preferred sign** comes from forcing the final Core read to +1 and −1 on the same question and prefix. We compare the correct word's logit margin over the opposite answer. Labels are used only to score this response.
- **Agreement** counts matches between the mean write's sign and the preferred sign. This comparison is independent of which sign represents forward. Zero and tied responses do not count.
- **Corrected** scores replace the final read with equally weighted writes from the three matching demonstrations, using the usual length scaling and tanh. This diagnostic supplies the evidence locations. **Native** scores use ordinary inference. **Gated** scores add a causal two-token lookup at all positions with the prior confidence gate and a fixed coefficient of +0.25. The latter uses visible token IDs without a game parser. Its two-token window suits this grammar.

## A precursor and a later change in behavior

At rehearsal update 192, 6302's mean write was lower on forward than backward moves for 70.7% of opposite pairs. However, both means were typically negative. Only 3.0% of pairs flipped sign. By update 672 the ordering reached 96.8% but only 19.9% flipped, and agreement remained at 52.6%. The model could distinguish many pairs by relative magnitude long before it reliably used the sign.

| Rehearsal update | Direction sign | Opposite pairs flipping sign | Agreement | Corrected groups / 300 |
|---:|---:|---:|---:|---:|
| 0 | 49.6% | 1.1% | 50.0% | 0 |
| 1,344 | 70.0% | 41.0% | 56.2% | 0 |
| 1,392 | 63.3% | 30.1% | 55.8% | 0 |
| 1,396 | 65.5% | 33.6% | 58.0% | 1 |
| 1,412 | 76.5% | 54.8% | 62.9% | 0 |
| 1,416 | 77.4% | 55.9% | 64.8% | 1 |
| 1,440 | 85.0% | 70.0% | 72.3% | 15 |
| 1,536 | 88.8% | 80.2% | 78.7% | 56 |
| 2,304 | 83.3% | 67.5% | 74.5% | 18 |

One group at update 1,396 was transient. Scores returned to zero at 1,404, 1,408 and 1,412. Every sampled point from 1,416 through rehearsal end had at least one complete group. Other seeds occasionally solved groups earlier, but none exceeded 56.5% agreement or nine corrected groups across the 25 common rehearsal samples. The fine interval was selected after inspecting the 96-update trace. We cannot identify an exact first update from these samples.

### What changed between 1,344 and 1,440?

We independently switched the local features at demonstration positions, the scalar write projection and the receiving model. The recipient supplied its original prefix, question features, Core updates and output path. The table counts corrected groups. The [eight combinations](../reports/bi_liquid_v65_evidence.json) are keyed as `features.projection.recipient`.

| Evidence features | Write projection | Earlier recipient | Later recipient |
|---|---|---:|---:|
| Earlier | Earlier | 0 | 12 |
| Earlier | Later | 0 | 12 |
| Later | Earlier | 0 | 11 |
| Later | Later | 1 | 15 |

The later recipient could already use the earlier evidence. The later projection by itself recovered zero groups in the earlier model. The full later combination gave the best result. These interventions implicate the receiving computation and leave open which of the prefix, question features or recurrent updates matters most.

## All six remapping endpoints

The first two columns are raw mean writes for matching demonstrations on the reserved panel. The last three columns are corrected groups, each out of 300. Reversal negates the final corrected scalar. Normalization centers and scales the twelve visible outcome writes within each prompt before averaging the three matches and applying length scaling and tanh.

| Seed | Forward | Backward | Direction sign | Agreement | Corrected | Reversed | Normalized |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6301 | +0.115 | −0.170 | 9.2% | 22.4% | 1 | 56 | 1 |
| **6302** | **−0.342** | **+0.206** | **99.9%** | **93.3%** | **142** | **0** | **138** |
| 6303 | +0.031 | +0.025 | 49.5% | 51.8% | 0 | 0 | 0 |
| 6304 | +0.053 | +0.011 | 35.7% | 44.1% | 0 | 4 | 1 |
| 6305 | +0.130 | +0.126 | 49.0% | 50.2% | 0 | 0 | 3 |
| 6306 | −0.018 | +0.028 | 64.3% | 46.1% | 0 | 0 | 0 |

6302's individual matching writes followed the convention 94.6% of the time. Their mean had the expected sign on 2,398 of 2,400 questions. Forward was lower than backward on all 1,200 pairs. On another 100 words outside both game cue pools the direction sign reached 100% and agreement reached 91.9%.

6301, which shares reader 1701, usually wrote the opposite sign while its response still preferred negative for forward on 85.2% of questions. Reversing the corrected read helped, but a fixed −0.25 gated coefficient solved zero reserved groups on 6301 and every other seed. The positive coefficient solved 25 on 6302 and one on 6303. Negating an isolated read and subtracting a small correction from the native read have different effects. Normalization provided no general repair.

## What 6M remapping adds

After rehearsal, 6302 reached 43 corrected groups at agreement, 66 at formats and 23 at balanced practice. The separate 6M continuations from that balanced parent ended at 9 for control, 6 for copy, 83 for copy plus remapping and 142 for remapping. We replayed the remapping arm to inspect its trajectory.

| Remapping update | Agreement | Native matching mass | Native | Corrected | Gated | Gated on disjoint words | Gated on familiar cues |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 74.4% | 14.3% | 0 | 23 | 0 | 0 | 300 |
| 96 | 93.2% | 11.4% | 0 | 128 | 18 | 20 | 285 |
| 192 | 97.4% | 12.1% | 0 | 210 | 48 | 49 | 271 |
| 288 | 96.4% | 10.8% | 3 | 174 | 48 | 48 | 262 |
| 384 | 97.0% | 10.2% | 0 | 206 | 24 | 35 | 258 |
| 768 | 95.0% | 9.2% | 0 | 136 | 22 | 32 | 263 |
| 1,536 | 93.3% | 10.3% | 0 | 142 | 25 | 31 | 262 |

All group scores are out of 300. At 192 updates, the disjoint words also reached 233 corrected groups versus 166 at the end. The fixed gated branch retained more familiar groups at 192 than at the end, but fewer than at expansion. Native matching mass stayed low even as interpretation improved. The disjoint words reuse the same questions and grammar, and the 192-update comparison was identified retrospectively. These results cannot establish a general early stopping rule.

**Decision.** Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as the default. For a prospective comparison, evaluate shorter remapping continuations at 96, 192, 288 and 384 updates against 1,536 on additional seeds. Include independent cue assignments, story retention and strict wheels before promoting any checkpoint.

The [six-seed v6.6 follow-up](BI_LIQUID_V66.md) tested those four short checkpoints against the full continuation. Earlier stopping improved individual answers across seeds but reduced story accuracy substantially.

## Reproduction and limits

The first saved trained stage was rehearsal end. We reconstructed the six original 2,304-update control runs from their pinned starts and exact training streams. Each matched all 24 archived block losses at logged precision and its final fingerprint. A second 6302 replay sampled every four updates inside 1,344–1,440 and matched every common snapshot. The 1,536-update 6302 remapping replay matched the archived 64-update loss blocks and final fingerprint. These replays used 33,349,632 next-token targets on the RTX 3080. We kept all new snapshots local and left the original models unchanged.

We used four passes and 0.625 input gain throughout evaluation, expanding the 3M checkpoints with the existing function-preserving initialization. Each original stage's corrected scores matched its archive. The analysis covers six seeds from three readers. Only 6302 received fine sampling and a remapping trajectory. The negative-forward convention and +0.25 diagnostic coefficient came from prior observations on this seed.

Use the original tokenizer, story cache, v4.9 reader root, wheel directory, v6.3 rescue and expansion directories and v6.4 trials. Choose a fresh replay directory and scorecard path.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$replay = 'checkpoints/evidence-repeat'
$common = @($tokenizer, $root, $wheels, $rescue, $replay)
$study = $common + @($cache, $control, $v64)
python -u -m dev_slm_liquid.v65_rehearsal @common
python -u -m dev_slm_liquid.v65_evidence @study
python -u -m dev_slm_liquid.v65_rehearsal @common --fine
python -u -m dev_slm_liquid.v65_onset @study --fine
python -u -m dev_slm_liquid.v65_onset @study
python -u -m dev_slm_liquid.v65_evidence_report @study "$replay/report.json"
python -m pytest -q tests/test_liquid_v65_evidence.py tests/test_liquid_v65_seed.py
```
