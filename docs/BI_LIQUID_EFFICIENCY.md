# Bi-Liquid BACA · Training efficiency on the RTX 3080

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Issue #62](https://github.com/Renso0905/dev-slm/issues/62) · [Frozen v4.9](BI_LIQUID_V49.md) · [All 54 runs and confirmation](../reports/bi_liquid_efficiency.json)

## Recommendation

Use **outer32** as the next experimental language continuation. Keep **control32** as the reasoning comparison. Both preserve the dense recursive Core and all 120 paired revision and retention checks on the development screen. The hybrid has the lower language loss and peak allocation. The comparison has the better literal and ordered scores on additional worlds. Neither replaces frozen v4.9. Both still failed every tested missing-link and two-word answer.

The hybrid applies [SCALE-inspired](https://arxiv.org/pdf/2506.16659) column normalization to the Prelude and Coda hidden matrices. The shared Core keeps NorMuon. The original AdamW groups include the tied embedding, projection, gains, liquid cell and pointer. Only parameters with gradients update. The language trajectory receives causal text alone. No retrieved page, cursor label or session write enters the loss.

One model still has **2,009,665 neural parameters** and **2,456,283 total resident entries** including fixed story and predicate tables. The 3M allowance was unnecessary. The 60M experiment below is independent. The small study restores the original lexical tables from a verified local parent and saves only neural parameters in a separate experimental folder.

## Matched language continuation

Every arm starts from its seed's v4.9 snapshot. The [earlier verified TinyStories stream](BI_LIQUID_V49_NEXTLAT.md) supplies 2,048 distinct 65-token windows and 256 separate evaluation windows. These are held out of continuation, though earlier lexical-table fitting saw the larger corpus. That table is inactive during language scoring. The compiler checks both sequence digests. Seeds 1701–1703 use the same 131,072 targets and 16,384 evaluation targets per model. The Core runs four times with full backpropagation. The sealed harness is excluded.

| Arm | Batch | Steps | Mean held-out nats ↓ | Median seconds ↓ | Peak MiB ↓ | Revision /120 | Retention /120 |
|---|---:|---:|---:|---:|---:|---:|---:|
| control8 | 8 | 256 | 6.9882 | 41.137 | 152.8 | 120 | 120 |
| control32 | 32 | 64 | 6.9610 | 10.461 | 484.7 | 120 | 120 |
| column32 | 32 | 64 | 6.6533 | 8.735 | 480.3 | 80 | 80 |
| ff32 | 32 | 64 | 6.6544 | 9.845 | 373.4 | 80 | 80 |
| **outer32** | **32** | **64** | **6.6663** | **9.529** | **372.7** | **120** | **120** |
| control64 | 64 | 32 | 6.9995 | 5.006 | 917.6 | 104 | 108 |
| reduced64 | 64 | 32 | 6.9679 | 4.211 | 914.3 | 102 | 102 |
| sliced64 | 64 | 32 | 6.9680 | 4.582 | 692.9 | 102 | 102 |
| column128_full | 128 | 16 | 8.0177 | 2.058 | 1,788.3 | 80 | 80 |
| column128 | 128 | 16 | 8.0177 | 2.068 | 1,345.9 | 80 | 80 |

Timing covers the synchronized training loop after transfer of the entire stream to CUDA. It excludes tokenization, evaluation and saving. Peak is the largest PyTorch allocation across seeds, excluding driver and reserved memory. The PC ran concurrent CPU checks. Timings are descriptive. Hardware was an RTX 3080 10 GiB under Windows with PyTorch 2.9.1+cu130, FP32 weights and BF16 autocast.

The **4.32×** median speedup versus control8 includes a fourfold change in update count and peak learning rate. Relative to control32 the hybrid was about **1.10×** as fast and used 23% less peak allocation. This comparison changes both matrix treatment and loss slicing. The reduced64/sliced64 and column128_full/column128 pairs isolate slicing. At batch 128 the smaller vocabulary working set saved 442 MiB with very similar elapsed time. Lower loss alone was a poor selection criterion. Seed 1701 lost all 40 revision checks with column32.

### How the controls work

- [Optimization](../dev_slm_liquid/efficiency.py) divides each FP32 hidden-matrix gradient column by its L2 norm over output units with a 1e-8 floor. A step multiplier of 0.2 times the square root of output width targets a common update RMS. Zero columns stay zero. Cautious decay uses 0.1 and all active gradients share a global norm clip of 1. This adapts the paper to the existing tied vocabulary path. It does not reproduce the paper's last-layer-only momentum.
- [Study configurations](../dev_slm_liquid/study_efficiency.py) give the batch, base LR multiplier, optional hidden multiplier (default 1), column scope (default all eligible hidden matrices) and loss threshold. The base LR is 0.0001. WSD uses max(1, floor(steps/20)) warmup steps and floor(steps/5) decay steps. The batch-32 candidates peak at 0.0004. The same-LR column32_fixed comparison reached 8.5115 nats. The reduced and gentle arms cut the hidden rate to one quarter and one tenth. The ff32 arm changes feedforward matrices in all blocks.
- When there are more labels than the configured threshold, the existing checkpointed projection and CE recompute vocabulary slices during backward. Zero disables slicing. Both selective batch-32 arms use 1,024-token slices, two per update. Small runs use full CE below the threshold. No auxiliary prediction head was enabled.
- These were sequential exploratory screens. After the first revision failures we added smaller steps, new batch controls and then restricted matrix groups. Each group reversed run order for the middle seed. These results do not establish significance or from-scratch token efficiency.

## External information and transfer

[Paired evidence scorecard](../reports/bi_liquid_external.json) · [Development probes](../dev_slm_liquid/score_efficiency.py) · [Additional worlds](../dev_slm_liquid/confirm_efficiency.py)

The external test uses indices 41000–41039. Each fixed question has two versions of the same six records. Swapping ownership changes the answer without changing the bag of words. All five tested readers passed both versions in 120/120 world-seed pairs. For the original question alone, disabling the supplied evidence path yielded 5/120 correct for outer32 and control32, and 9/120 for control8 and frozen v4.9. This supports dependence on supplied evidence in that template. It cannot identify which internal memory component was necessary or establish general reasoning.

After screening, we compared the fixed candidates on 80 additional worlds per seed (42000–42079) per panel. Each world requires both answers, including termination, with the existing CPU FP32 greedy decoder. The fork changes predicate order on a fixed graph. The other panels swap the two starting branches and use a literal first verb or its synonym.

| Arm | Ordered fork /240 | Three-hop sees /240 | Three-hop observes /240 |
|---|---:|---:|---:|
| control8 | 234 | 234 | 121 |
| control32 | 237 | 235 | 119 |
| outer32 | 233 | 233 | 126 |

These worlds share templates and graph indices across seeds. The hybrid gained 15 synonym cases and lost 10 relative to control8. The results give no clear overall reasoning winner. The earlier 40-world screen also recorded 0/120 for each missing-link condition and 0/36 for multiword production in every continuation. No benchmark or diagnostic answers were used for optimization.

## Selective CoLA on the separate wide prototype

[Architecture](../dev_slm_liquid/wide.py) · [Profiler](../dev_slm_liquid/profile_wide.py) · [Batch 16](../reports/bi_liquid_wide.json) · [Batch 64](../reports/bi_liquid_wide_b64.json)

The prototype has two Prelude blocks, three shared Core blocks repeated four times and one Coda. A bounded 64-channel multiplicative cell processes prior event IDs once per call. Each row supplies its own fixed-length, already visible records. The Prelude encodes each record separately. The first Core block reads the external K/V with pre-RoPE queries and a zero null slot on each pass. No prompt output writes back to the records. The caller is responsible for supplying only visible history. This is a research model with no persistent store, v4.9 cursor, full symbol reader or copy decoder. It is not a drop-in v4.9 export.

For the 960-wide model, [CoLA](https://arxiv.org/abs/2502.10940) replaces only the up and down projections in the Prelude and Coda with rank-384 linear → SiLU → linear paths. Attention, the SwiGLU gate and the **28,760,064-parameter Core** remain dense. The matched dense arm narrows only those outer FFNs to 1,792. The Core is initialized first so that its weights match across treatments.

| Layout | Parameters | Batch 16 peak MiB | Batch 64 peak MiB | Batch 64 targets/s, two trials |
|---|---:|---:|---:|---:|
| Proposed 768/2048 | 40,177,089 | 1,114 | 3,253 | 32,156 / 29,887 |
| Dense 960/2560 | 60,012,609 | 1,428 | 3,933 | 26,338 / 26,705 |
| Selective CoLA | 53,377,089 | 1,392 | 3,948 | 26,565 / 27,056 |
| Matched dense | 53,377,089 | 1,344 | 3,744 | 27,948 / 27,727 |

Keep the dense design for further study. At batch 64 the matched dense model used about 204 MiB less than CoLA and was faster in both runs. The larger 60M dense model also fit comfortably. The profiler used disposable random tokens, four prior events, six 16-ID records per row and 64 targets per prompt. It ran three warmups and twelve measured updates per trial in forward and reverse layout order, with column updates on all eligible matrices. These measurements establish feasibility only. No quality training of the wide model was performed.

## Reproduction

Run from the repository root with the pinned tokenizer, verified cache and frozen source exports. Use a fresh directory for each study. The default runs all arms in one group. To reproduce the original sequence, use the four groups below. All measurements are per model, with no voting. Checkpoints and the raw stream stay local.

```powershell
$env:OMP_NUM_THREADS = '1'
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$data = 'G:/dev-slm-v4111/checkpoints/v4111/filtered.npz'
$root = 'G:/dev-slm-v49/checkpoints/v49'
$out = 'checkpoints/repeat'
$groups = [ordered]@{
    initial = 'control8 column8 control32 column32 column32_fixed control128 column128 column128_full'
    reduced = 'reduced32 reduced64 reduced128'
    gentle = 'gentle32 gentle128 control128_linear control64 sliced64'
    selective = 'ff32 outer32'
}
foreach ($key in $groups.Keys) {
    $arms = $groups[$key].Split(' ')
    & $py -m dev_slm_liquid.study_efficiency $tok $data $root "$out/$key" --arms $arms
    & $py -m dev_slm_liquid.score_efficiency $tok $root "$out/$key" --arms $arms
}
& $py -m dev_slm_liquid.score_efficiency $tok $root "$out/initial" --arms v49
& $py -m dev_slm_liquid.external_efficiency $tok $root "$out/initial" "$out/selective" "$out/external.json"
& $py -m dev_slm_liquid.confirm_efficiency $tok $root "$out/initial" "$out/selective" "$out/verification"
& $py -m dev_slm_liquid.report_efficiency "$out/combined.json" "$out/initial" "$out/reduced" "$out/gentle" "$out/selective" --verification "$out/verification"
& $py -m dev_slm_liquid.profile_wide "$out/wide16.json" --batch 16
& $py -m dev_slm_liquid.profile_wide "$out/wide64.json" --batch 64
```

To reload the local hybrid for one seed, pass the verified parent folder and that seed's experimental folder to `restore` in `dev_slm_liquid.study_efficiency`. For example, `restore(Path("G:/dev-slm-v49/checkpoints/v49"), Path("checkpoints/selective/1701"), 1701, "outer32")` returns the frozen experimental reader on CPU.
