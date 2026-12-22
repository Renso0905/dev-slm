# Bi-Liquid BACA v6.8A — How 6302 interprets evidence

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Rehearsal history](BI_LIQUID_V65_EVIDENCE.md) · [Phased remapping](BI_LIQUID_V67.md)

**Changing the recurrent update alone recovered 91% of the change in evidence response in 6302.** In the reciprocal swap, restoring the earlier block removed 94%. Moving the same learned change into 6301 improved its margin a little and produced zero complete groups. Keep Bi-Liquid BACA v6.0 — 6M (Balanced) as default. This study used frozen snapshots and zero training targets.

![Recurrent swaps and the emergence of evidence response](BI_LIQUID_V68.svg)

## What the scalar measures

The reserved panel has 2,400 questions, 1,200 opposite pairs and 300 groups of eight. A group needs eight correct full-vocabulary greedy answers. Each question has twelve demonstrations. We average the three matching writes, multiply by the square root of the prompt length and apply tanh to get the corrected final read c. Earlier positions retain native attention. Only this diagnostic supplies match locations.

Let M(c) be the correct logit minus the opposite logit. Our primary statistic D is the mean of **(M(c) − M(−c)) / 2**. Positive values mean the evidence helps distinguish the right answer from its opposite. D can improve even when a third word wins. Agreement separately compares the write sign with the preferred sign under forced unit reads. All labels and interventions are confined to evaluation.

## Which component changed?

At updates 1,344 and 1,440, we crossed four sources independently within each seed. We supplied the prefix of Core outputs, final question features, all four applications of the shared recurrent block, and the final Core output projection. The decoder outside the Core was identical across each pair. Both corrected reads were tested in all 16 combinations. All early and all late replays matched the reference intervention logits exactly. Each unmodified corrected endpoint reproduced its archived counts and agreement.

| 6302 receiver | D with earlier read | Groups | D with later read | Groups |
|---|---:|---:|---:|---:|
| All earlier | 0.162 | 0 | 0.280 | 1 |
| Later prefix only | 0.162 | 0 | 0.283 | 1 |
| Later question features only | 0.218 | 0 | 0.296 | 0 |
| Later output projection only | 0.178 | 0 | 0.311 | 3 |
| **Later recurrence only** | **1.183** | **10** | **1.515** | **18** |
| Earlier recurrence in later receiver | 0.231 | 0 | 0.325 | 1 |
| All later | 1.285 | 12 | 1.572 | 15 |

The proposed criterion required recovery and removal of at least 70% of the all-late minus all-early D gap with **each** read. The recurrent block met it. Group identity changed even when the margin recovered. With early evidence the recurrent swap and complete later receiver shared only four solved groups. The unmodified native endpoints both solved zero groups. Final projected vector norms averaged 26.03 in the early control, 25.42 after swapping recurrence and 27.72 in the late receiver with the earlier read.

| Within-seed contrast, earlier evidence fixed | 6301 | 6302 | 6303 | 6304 | 6305 | 6306 |
|---|---:|---:|---:|---:|---:|---:|
| Change in D from later recurrence alone | −0.020 | +1.021 | −0.018 | +0.019 | −0.011 | +0.004 |

The five peers are matched temporal controls. The six seeds share three frozen readers. Selection of 6302 and the interval came from earlier experiments.

## How and when does it develop?

Each pass applies a linear map to [h, f, f × c], then SiLU, another linear map, residual addition and normalization. The hidden state h starts at the local question vector f. The scalar c stays fixed across passes. The [component study](../reports/bi_liquid_v68_parts.json) split the recurrent block after seeing the primary result. Each percentage uses the full receiver gap as denominator.

| Changed weights | Recovery, early / late read | Removal, early / late read |
|---|---:|---:|
| Whole recurrent block | 91% / 96% | 94% / 97% |
| First linear layer | 79% / 82% | 89% / 90% |
| Only its f × c columns | 61% / 62% | 73% / 73% |
| Second linear layer | 6% / 7% | 14% / 15% |
| Normalization | <1% / <1% | <1% / <1% |

The first layer passed the same numerical criterion in this exploratory subdivision. Its evidence-dependent columns alone fell short on recovery. The effects need not add. Substituting the later block on just pass 1, 2, 3 or 4 raised D from 0.162 to 0.424, 0.396, 0.404 or 0.458 respectively with earlier evidence. Each single substitution solved zero groups. The later receiver's mean hidden-state distance between c and −c grew from 6.96 after one pass to 13.49 after four, compared with 6.40 to 11.53 earlier. Distance by itself has no direction.

With **only recurrence varying** against a fixed 1,344 background, D reached 0.231 at 1,392, 0.480 at 1,416, 0.831 at 1,424, 1.149 at 1,432 and 1.183 at 1,440. It climbed to 2.053 at 1,536 and remained 1.963 at 2,304. Across the 25 common snapshots, this measure peaked at 2.106 for 6302 at update 1,632. The largest value among the five peers was 0.365 (6305 at 1,248). Only 6302 has four-update resolution, so the timing does not identify a particular causal training example.

## Does it repeat?

**New cue assignments.** We froze the recurrent contrast and repeated it on the 100 words from the v6.6 fresh pool, reassigned and reordered with seed 6801. Recovery and removal were 89% and 92% with early reads, 96% and 97% with late reads. The later recurrence alone solved 11 and 19 groups respectively. The questions, grammar and targets were reused. Just four eligible story words remained outside the previous pools. In a separate 96-question check with these four words, 6302's early-read D rose from 0.012 to 0.622 with the recurrent swap. All four receiver variants with either read solved zero of twelve groups. This small check cannot establish vocabulary generalization.

**Different seed.** Reader 1701's two starting models differed only in matcher weights. In a separate exploratory test we added the change in 6302's recurrent parameters from 1,344 to 1,440 to a copy of 6301's earlier recurrence. We kept 6301's own prefix, question vector, projection and evidence. A control rotated the change by 128 of the 256 active hidden units, consistently across both linear layers. One rotation provides no estimate of a null distribution.

| 6301, earlier read | D | Agreement | Pairs | Groups |
|---|---:|---:|---:|---:|
| Original | 0.009 | 50.8% | 6 | 0 |
| Own later recurrence | −0.011 | 50.4% | 13 | 0 |
| Add 6302 change | 0.129 | 52.5% | 23 | 0 |
| Add rotated change | 0.020 | 51.5% | 4 | 0 |
| Replace with 6302's later recurrence | 0.164 | 53.2% | 27 | 0 |

Adding 6301's change to 6302 reduced D from 0.162 to 0.100 with 6302's earlier read. A compatible starting state or evidence code may matter. Neither swap demonstrates reliable reproduction.

**Next training proposal.** Reconstruct optimizer state by exact replay to 1,344, then compare original, exchanged, within-type reordered and independent 96-update windows for 6301 and 6302. Hold later streams, budgets, batch types, depth and schedules fixed within each recipient. Track the first layer, D, native performance and complete groups through 2,304. If every 6302 continuation succeeds while 6301 stays flat, investigate the earlier trajectory. Keep forced signs, cue locations and evaluation labels out of training.

## Reproduction

Use the archived v6.5 rehearsal folders, tokenizer, filtered story cache, v4.9 reader root and v6.3 rescue directory. Run from the repository root with the original CUDA environment. The function-preserving expansion uses four passes and input gain 0.625. Select a fresh output directory.

```powershell
$env:OMP_NUM_THREADS = '1'
$common = @($tokenizer, $cache, $root, $rescue, $replay)
$out = New-Item -ItemType Directory -Path 'checkpoints/v68-repeat'
foreach ($name in 'receiver','trace','panel','parts','transfer') {
    python -u -m "dev_slm_liquid.v68_$name" @common "$out/$name.json"
    if ($LASTEXITCODE -ne 0) { throw "Failed $name" }
}
python -m pytest -q tests/test_liquid_v68.py
```

[Receiver](../reports/bi_liquid_v68_receiver.json) · [Trace](../reports/bi_liquid_v68_trace.json) · [Reassignment](../reports/bi_liquid_v68_panel.json) · [Cross-seed test](../reports/bi_liquid_v68_transfer.json)

Cell keys give the read source, then prefix, question, recurrence and projection indices. Zero means early and one means late or the current trace step. Optional trailing digits specify recurrent sources by pass. Transfer indices 2, 3 and 4 select added change, rotated change and donor block. Parts keys give read, recipient and component. Group IDs are zero-based. Native counts use the unmodified second model.
