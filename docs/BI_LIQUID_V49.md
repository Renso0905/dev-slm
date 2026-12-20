# Bi-Liquid BACA v4.9

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Baseline scorecard](../reports/bi_liquid_v49.json) · [NextLat experiment](BI_LIQUID_V49_NEXTLAT.md)

**Use v4.9 as the frozen BACA development baseline.** It combines the [ordered cursor](BI_LIQUID_V4110.md) and the [vocabulary repair](BI_LIQUID_V4111.md). It excludes the learned context scorer. Each export has the original v4.1.9 neural weights for its seed. The baseline receives no further optimization.

## What the export contains

| Component | Resident entries |
|---|---:|
| Neural weights | 2,009,665 |
| Story vectors and keys | 395,920 |
| Predicate centers, lookup keys, indices and continuation flags | 50,698 |
| **Total** | **2,456,283** |

The count leaves 43,717 entries to the 2.5M ceiling using the preceding scorecards' convention. Temporary cursor state, session memory, activations and metadata are separate. The repaired table has 788 centers and 2,341 surface keys. The cursor adds no trained weights. It restricts later transitions by visible predicate occurrence and selects the requested pass for repeated cues and one-word relations. The protected subject memory, confirmation rule, four Core passes and copy decoder remain unchanged.

The [standalone loader](../dev_slm_liquid/bundle_v49.py) restores all weights and tables without the v4.1.9 source file. It checks the tokenizer identity, cursor policy, count and tensor digest. It requires an explicit arm for either experimental export. The cursor is software, so the same tensor fingerprint can describe both the coverage-only reader and v4.9. The bundle schema and behavior checks distinguish them. The three seeds are independent models, with no voting or choice of best seed.

```python
from pathlib import Path
from dev_slm_liquid.bundle_v49 import load_bundle

model = load_bundle(Path("checkpoints/v49/1701/v49.pt"))
```

## What survived consolidation

All nine archived comparisons matched on each of the three seeds. The check includes the five v4.1.9 sections replayed with coverage, the transfer and subject probes, and the v4.1.10 order and multiword probes. For ordered worlds, the check compares individual world IDs as well as stage totals. The other archived checks compare counts.

| Development probe | Strict result | Unit |
|---|---:|---|
| Direct, new names, composed, renamed composition | 360/360 each | World and seed |
| Three requested depths together, four-link branch | 120/120 each | World and seed |
| Original distinct-verb cycles | 112/120 | All eight assignments |
| Repeated three-hop cycle | 118/120 | All eight assignments |
| Middle branch with order swapped | 113/120 | Both prompts |
| New fork with one return to the original entity | 108/120 | Both prompts |
| Revision and neighbor, retention, noise, recovery | 360/360 each | Paired histories |
| Sixteen-subject capacity | 768/768 | Subject checks |
| Tense grid | 3,072/4,608 | Both questions under both assignments |
| Reverse tense transfer | 720/1,152 | Same strict criterion |
| Seven lexical pairs across two frames and directions | 340/1,344 | Same strict criterion |

The ten order panels produced **6,000/6,000 correct first tokens and 5,902/6,000 complete answers**. All 98 misses are on seed 1703. The new fork at 31000–31039 uses two prompts with the same bag of relation words and different endpoints. Its 240 first tokens were correct and 228 answers terminated correctly. The aggregate includes repeated assignments, shared templates and the same worlds across seeds. It is descriptive.

On the earlier supplied-evidence test, all 2,160 permutations of three ownership records passed. Direct ownership using unfamiliar items fell to 284/360. Only 40/360 base answers were correct with evidence removed. Disabling the liquid prompt path still gave 360/360 on the base task with supplied evidence. That particular task does not isolate a causal contribution from liquid memory.

## What still fails

The [combined-language probe](../dev_slm_liquid/joint_v49.py) asks two questions over the same graph. For each wording it swaps which branch starts with “sees”. At three hops, one branch leads back to the original entity. Each entry requires correct free answers for both assignments, including a newline.

| Reader | Sees, one hop | Observes, one hop | Sees, three hops | Observes, three hops |
|---|---:|---:|---:|---:|
| v4.1.9 | 113 | 120 | 53 | 53 |
| Cursor alone | 113 | 120 | 106 | 53 |
| Coverage alone | 113 | 120 | 53 | 53 |
| **v4.9** | **113** | **120** | **106** | **53** |

Each denominator is 120. The cursor requires literal predicate matches across the suffix. A first-hop synonym can earn the lexical bonus while disabling ordered progress. Coverage alone gave no gain here. The probe uses new synthetic indices 32000–32039 and was designed for diagnosis. A future test should connect a confident lexical match to the cursor while protecting literal precedence, ambiguity fallback and time-sensitive contrasts.

No seed passed a two-word “color car” answer (0/36), the teacher/box sense contrast (0/48), or the expected abstention on missing and unrelated predicates (0/192 individual responses each). The supplied-evidence test also recorded 0/360 correct on each missing-link condition. A correct pointer does not guarantee the model can emit a complete answer or reject missing evidence.

## Public Benchmark V2

The short-grammar scores did not generalize to this public instruction-following task. All three seeds saw the same 16 situations, with each model's own replies used for repair history. Across 1,308 responses, 53 qualified (4.05%) and 1,102 were invalid. No seed completed any six-turn situation, even with supplied evidence. The scorer recorded zero unsupported turns and zero timeouts. The result implicates reading and generation, although the aggregate cannot isolate which mechanism failed on each turn.

| Seed | Qualified /436 | Invalid /436 | Six-turn fixed search /16 | Six-turn supplied /16 |
|---|---:|---:|---:|---:|
| 1701 | 25 | 301 | 0 | 0 |
| 1702 | 28 | 365 | 0 | 0 |
| 1703 | 0 | 436 | 0 | 0 |

The raw logs include fragments and repetitions up to the generation limit. This deserves a separate investigation of token boundaries, multiword copying and instruction following. The designs and loop counts differ between this panel and the short BACA probes, so their percentages cannot be interpreted as an isolated effect of prompt length.

The [adapter](../dev_slm_liquid/public_v49.py) uses the unmodified public `benchmark5s.final.execute` callback. It reads only the delivered prompt and ordered records, with a fresh bank per turn. It uses eight Core passes, at most 96 source IDs, and greedy generation up to 16 IDs with EOS or newline stopping. The cursor itself still covers at most four explicit relation occurrences. This is a separate public free-response evaluation. It does not run rankings, generate private cases, train on the benchmark or open the sealed entailment suite. The compiler replays logged responses against reconstructed retrieval and scoring, including history-dependent repairs. Raw replies and model files stay local.

## Reproduction

Use the pinned V8K tokenizer, previous exports and verified filtered TinyStories cache. The optional `--stories` argument to the language command can rebuild a missing cache from the pinned 160 MiB source prefix. Choose a fresh output location. For the original setup use Windows CPU FP32 for response panels and CUDA for the language comparison. Each CPU scoring process uses one OpenMP thread.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$base = 'G:/dev-slm-v419/checkpoints/v419'
$data = 'G:/dev-slm-v4111/checkpoints/v4111/filtered.npz'
$out = 'checkpoints/v49-repeat'
& $py -m dev_slm_liquid.bundle_v49 $tok $base $out
& $py -m dev_slm_liquid.nextlat_v49 $tok $data $out
& $py -m dev_slm_liquid.joint_v49 $tok $base $out
foreach ($seed in 1701,1702,1703) {
    & $py -m dev_slm_liquid.score_v49 $tok $out $seed
}
$env:PYTHONPATH = (Get-Location).Path + '\tests\isolated5i;' + (Get-Location).Path
foreach ($seed in 1701,1702,1703) {
    & $py -B -m dev_slm_liquid.public_v49 $tok $out $seed
}
& $py -B -m dev_slm_liquid.report_v49 $tok $out "$out/baseline.json"
```
