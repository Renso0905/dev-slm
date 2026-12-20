# Bi-Liquid BACA v4.1.10

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen v4.1.9](BI_LIQUID_V419.md) · [Paired scorecard](../reports/bi_liquid_v4110.json)

**Use the parameter-free cursor as the next structured reasoning control.** It recovered the first token on all 5,760 single-token trials. It produced 5,674 complete answers. All 86 remaining failures occurred on seed 1703. The independent two-word probe failed on all four arms.

## Which change helped?

Each entry counts strict worlds out of 120 (40 worlds × 3 frozen seeds). Repeated cycles require all eight edge assignments. Branch pairs require both orders with the same facts and the same bag of question words. Every answer must include its newline. All four arms use the same CPU FP32 weights and decoder.

| Panel | v4.1.9 | Count only | Ordered walk only | Both |
|---|---:|---:|---:|---:|
| Repeated three-link cycle, original diagnostic | 3 | 118 | 3 | 118 |
| One link | 0 | 120 | 0 | 120 |
| Two links | 4 | 120 | 4 | 120 |
| Three links | 9 | 117 | 9 | 117 |
| Four links | 4 | 111 | 4 | 111 |
| Branch at second link, original diagnostic | 0 | 0 | 33 | 113 |
| Branch at first link | 56 | 108 | 56 | 108 |
| Branch at third link | 9 | 0 | 54 | 108 |
| Branch at third link, multi-piece verbs | 13 | 0 | 52 | 104 |

Counting helps when traversal already follows the correct links. It can hurt when the selected pass follows the wrong branch. For example, “saw saw met” and “saw met saw” both require three passes. The second step must choose different records. The ordered walk alone scored 33/120 in this implementation. The earlier exploratory hook scored 69/120 because it changed visibility before computing the logits, including on the fourth pass. Here only the eligible outgoing records change during requested transitions. The original scoring resumes beyond the last cue so selection can be tested separately.

[Implementation](../dev_slm_liquid/progress_v4110.py) uses a forward-local schedule. A complete, visible question must have one single-token source mention followed by one to four literal predicate words before the register boundary. Each word may have up to four BPE pieces. The first hop retains the v4.1.9 reader. Later hops use the corresponding occurrence to restrict outgoing records. Repeated cues or a single cue select the matching candidate in the newest-first trajectory. Distinct multi-cue questions retain category selection because “the item the teacher has is” can ask for an earlier answer. Multi-chunk inputs, incomplete cues and unknown predicates keep the original behavior. The reader does not learn syntax or detect all missing evidence. A predicate may occur in the records yet be unavailable at the current node.

The one-through-four depth tests reuse indices 24100–24139. Repeated cycles at 24000 and middle branches at 24200 were used for development. The first, late and multi-piece probes use separate indices starting at 28200, 28300 and 28400 with a new “one” frame. The latter two share graph structure. All are synthetic development results. The intervals in the scorecard resample whole worlds 10,000 times keeping seeds paired. They only describe variation on each template. Total timed scoring across the three seeds took 108.8 seconds for v4.1.9 and 122.3 seconds for both changes under concurrent CPU load. These timings include input preparation and diagnostics.

## Limits and next experiments

* The original tense, lexical, structured, memory and reverse panels matched every archived score for each seed. The reader reuses 2,438,463 stored entries per export and adds no trained tensors. It uses additional temporary working space. No training, new text, changes to revision or sealed benchmark access occurred.
* On 36 two-word responses per arm (“red car” etc.), all arms missed the first word and stopped early. The existing endpoint representation favors the final token. Investigate span selection alongside termination. Keep the current decoder as the control.
* A learned tracker should beat this cursor on unfamiliar syntax, distractors, ambiguous predicates and incomplete paths before adoption. The direct-fact training stream provides no derived-hop targets. Keep that boundary intact.
* Compare v4.1.11 independently against v4.1.9. Keep v4.1.12 conditional on explicit authorization for the NextLat objective. Reserve v4.1.13 for components that show individual gains under matched controls.

## Reproduction

Use the existing v4.1.9 bundles. The loader installs the inference behavior explicitly, with no duplicate checkpoints.

```python
from pathlib import Path
from dev_slm_liquid.progress_v4110 import load_bundle
from dev_slm_liquid.supplied import load

tok = load(Path("G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json"))
model = load_bundle(Path("G:/dev-slm-v419/checkpoints/v419/1701/v419.pt"), tok)
```

Use a fresh output directory for each replay.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$base = 'G:/dev-slm-v419/checkpoints/v419'
$out = 'checkpoints/v4110-repeat'
foreach ($seed in 1701,1702,1703) {
    & $py -m dev_slm_liquid.replay_v4110 $tok $base $out $seed
    & $py -m dev_slm_liquid.score_v4110 $tok $base $out $seed
}
& $py -m dev_slm_liquid.report_v4110 $out "$out/report.json"
& $py -m pytest -o addopts="" -q tests/test_liquid_v4110.py
```
