# Bi-Liquid BACA v6.5 — 6M (Retrieval coefficient transplants)

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Gated retrieval](BI_LIQUID_V65_GATE.md) · [Runner](../dev_slm_liquid/v65_transplant.py) · [Full swaps](../reports/bi_liquid_v65_transplant.json) · [Partial swaps and ablations](../reports/bi_liquid_v65_transplant_partial.json)

**6302's four coefficients did not transfer its advantage.** All five peers solved exactly the same complete transfer groups with 6302's weights as with their own. In the reverse direction, every peer vector erased 6302's successes on all three transfer panels. The fitted vector and the receiving model both matter. This experiment cannot locate the responsible component inside the receiver.

## Full transplants

We copied the four float32 signed weights controlling one-, two-, three- and four-token suffix reads. Every other weight, the input gain, four-pass depth, native matcher, receiver's writes and gate stayed in place. All six own-vector controls reproduced the [previous scores](../reports/bi_liquid_v65_gate.json). Each swap preserved the receiver's matching mass and gate statistics. We used fresh in-memory copies and performed zero updates.

A group requires eight correct greedy answers from the full vocabulary. Each panel has 300 groups per receiver. Reserved words were excluded as training cues. Rearranged prompts reuse the reserved words with different assignments and demonstration order. Disjoint prompts use 100 other story words. The panels share the same underlying questions and two-cue grammar.

### 6302 donates to five peers

The last three columns show complete groups. Every transfer win and loss was checked against the same receiver with its own vector.

| Receiver | Familiar, own → 6302 | Reserved answers / 2,400, own → 6302 | Reserved groups, both | Rearranged, both | Disjoint, both |
|---|---:|---:|---:|---:|---:|
| 6301 | 250 → 250 | 1,021 → 810 | 0 | 0 | 0 |
| 6303 | 259 → 252 | 1,234 → 1,237 | 1 | 2 | 0 |
| 6304 | 207 → 206 | 802 → 806 | 0 | 0 | 0 |
| 6305 | 300 → 295 | 744 → 759 | 0 | 0 | 0 |
| 6306 | 234 → 219 | 1,062 → 1,042 | 0 | 0 | 1 |
| **Total** | **1,250 → 1,222** | **4,863 → 4,654** | **1** | **2** | **1** |

The five receivers lost 29 familiar groups and gained one. Strict wheels stayed at 659/720. Historical reorders rose from 333 to 336/480, original groups fell from 44 to 42/60 and story hits fell from 36,376 to 36,358/81,920. Even 6301, which shares frozen reader 1701 with 6302, lost 211 reserved answers.

### 6302 receives five peer vectors

| Donor | Familiar | Reserved | Rearranged | Disjoint | Reserved answers / 2,400 | Historical reorders / 96 | Story hits / 16,384 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **6302 (own)** | **262** | **23** | **23** | **25** | **1,396** | **69** | **7,287** |
| 6301 | 233 | 0 | 0 | 0 | 859 | 65 | 7,289 |
| 6303 | 246 | 0 | 0 | 0 | 1,070 | 69 | 7,292 |
| 6304 | 246 | 0 | 0 | 0 | 1,083 | 69 | 7,291 |
| 6305 | 247 | 0 | 0 | 0 | 1,174 | 69 | 7,292 |
| 6306 | 245 | 0 | 0 | 0 | 1,075 | 65 | 7,287 |

Strict wheels remained 144/144 in every case. These are five interventions on the same receiver, so they do not constitute five independent replications of 6302.

## Which coefficient matters?

6302's vector was approximately [−0.1061, +0.2501, −0.0237, +0.8081]. Its two-token weight was positive and every peer's was negative. We added exploratory partial swaps in both directions and then zeroed subsets of each receiver's own vector. The original thresholds and panels stayed fixed. In the standard games the two-token suffix directly identifies earlier cue pairs, so this is a structurally advantaged lookup.

| 6302 configuration | Familiar | Reserved | Rearranged | Disjoint |
|---|---:|---:|---:|---:|
| Own four weights | 262 | 23 | 23 | 25 |
| Replace only the two-token weight, range over five peers | 242–252 | 0 | 0 | 0 |
| Keep own two-token weight, replace the other three | 249–260 | 25–34 | 31–34 | 31–35 |
| Zero the two-token weight | 263 | 0 | 0 | 0 |
| Keep only the two-token weight | 262 | 25 | 28 | 31 |

The two-token read alone recovered substantial transfer on 6302. It lost five previously solved reserved groups and gained seven. Replacing only that weight in the five peers with 6302's added no reserved groups. Keeping 6301's own negative two-token weight while importing 6302's other three weights yielded four reserved groups on 6301. The preferred sign appears to depend on the receiver, and the swaps also changed magnitude.

### Each seed keeps only its own two-token weight

| Six-seed totals | Familiar | Reserved | Rearranged | Disjoint | Story hits | Historical reorders | Wheels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Own four weights | 1,512 | 24 | 25 | 26 | 43,663 | 402 | 803 |
| Own two-token weight only | 1,519 | 28 | 30 | 31 | 43,694 | 401 | 803 |
| Possible | 1,800 | 1,800 | 1,800 | 1,800 | 98,304 | 576 | 864 |

The simpler branch kept every previously solved familiar group and added seven. Both configurations solved 53/72 original groups. Of the 28 reserved groups, 25 came from 6302, two from 6301 and one from 6303. The third reader still solved none. The remaining coefficient came from the four-weight fit. We did not train a single-weight model or measure a runtime improvement. The implementation still computes all four reads.

**Decision.** Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as the default. A gated two-token branch is worth testing on independent practice streams with fresh evaluations. The present gains are small, exploratory and concentrated on one seed. The evidence does not establish a universal sign, broad vocabulary transfer or generalization to other grammars.

The [evidence trajectory study](BI_LIQUID_V65_EVIDENCE.md) follows the internal signal through rehearsal and remapping, then swaps the writer and receiving computation across the transition.

## Reproduction

Use the tokenizer, story cache, original remapping checkpoints, earlier lookup directory and gated adapter directory from the [gated experiment](BI_LIQUID_V65_GATE.md). Supply fresh output paths. No checkpoints are written.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
python -u -m dev_slm_liquid.v65_transplant $tokenizer $cache $v64 $adapters $gate "$gate/transplants.json"
python -u -m dev_slm_liquid.v65_transplant $tokenizer $cache $v64 $adapters $gate "$gate/partial.json" --partial
python -m pytest -q tests/test_liquid_v65_transplant.py tests/test_liquid_v65_gate.py
```

Keys list the receiver first and donor second. Each full swap and own-vector control includes the standard battery. In the partial scorecard, `pair` imports only the donor's second coefficient and `rest` imports its other three. For each receiver, `all` replays its own vector, `pair_only` zeros its first, third and fourth weights, and `without_pair` zeros its second weight. All 38 follow-up rows include the four cue panels. Only the six `pair_only` rows repeat the standard battery in this scorecard. Gains and losses are relative to that receiver's own four-weight gated model.
