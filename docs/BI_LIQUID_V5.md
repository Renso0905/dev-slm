# Bi-Liquid BACA v5.0–5.5 results

**Keep frozen v4.9 at four passes.** None of the planned changes met the [predefined requirements](BACA_V5_PROTOCOL.md). Even the earlier opt-in `outer32` continuation missed two paired full-bank reads on seed 1701 in both phases. It remains a training comparison only. No checkpoint was promoted. The [scorecard](../reports/bi_liquid_v5.json) includes the per-seed measurements, input and model fingerprints, policy comparisons and rejection reasons.

## Design

The 3M ceiling includes 2,009,665 neural parameters and 446,618 fixed lexical entries. The depth mixer adds 8,192 and each auxiliary experiment adds one training-only 16,384-weight head. The largest combination has 2,480,859 entries during training and 2,464,475 at inference. Temporary states, working memory and optimizer buffers count toward CUDA memory separately.

Each run starts again from the same seed's frozen export. Seeds 1701–1703 get identical sets of 2,048 unique filtered TinyStories prefixes per phase, 64 next-token positions each. There are 64 updates of 32, with four Core passes, FP32 weights, BF16 autocast, 0.0004 base learning rate, WSD with 3 warmup and 12 decay steps, gradient clipping at 1 and checkpointed CE in slices of 1,024 positions. The first phase reproduces the earlier [efficiency study](../reports/bi_liquid_efficiency.json) input hashes. Rerunning the control produced slightly different weights from the prior study (absolute NLL difference below 0.0005 per seed). A separate check of the original three saved checkpoints reproduced all screen memory counts, passed world IDs and safety counts under both policies, including the two lost capacity reads. The second phase uses different training and held-out prefixes. NLL is the mean negative log likelihood over 16,384 held-out positions per seed. The existing lexical tables were built on the broader source corpus. They are inactive for plain text CE. No external weights, memory answers, entailment labels or sealed tests were used.

### What changed

- **v5.0** changed only the Core matrix update. The control has NorMuon with column updates on the prelude and coda and the existing AdamW groups. [VS and NSR](https://arxiv.org/pdf/2601.14603) use bias-corrected variance and momentum lookahead with beta 0.95. NSR uses variance coefficient 1,000. [MONA](https://arxiv.org/pdf/2605.26842) adds a smoothed gradient difference with decay 0.9. These adaptations keep the repository's Newton–Schulz iteration, shape scaling and cautious weight decay.
- **v5.1** used [excess loss](https://arxiv.org/abs/2404.07965) from the starting model. Self-RHO gives each token weight 1 plus half its positive excess NLL capped at two nats, then normalizes by total weight. The ordering experiment uses four queues by parent surprisal, moving from easy to hard with recent loss improvement influencing queue choice. Every prefix is used once. Reference scoring is timed. `curriculum` enables both changes.
- **v5.2** tested a [depth attention](https://arxiv.org/abs/2603.15619) adaptation. A rank-16 projection modifies the per-head depth query at the same token across the prelude and recent recurrent states. Its output starts at zero. This tests dynamic depth mixing within the existing reader, without a new cross-layer KV kernel.
- **v5.3** added one auxiliary at weight 0.1 with a 256 to 64 projection and detached vocabulary rows. [TOP](https://arxiv.org/pdf/2508.19228) ranks distinct future tokens by first occurrence in a four-position window truncated at the end. Hard MTP predicts the second token ahead. [Soft MTP](https://arxiv.org/pdf/2610.38331) uses explicit KL to the detached next-position prediction. The future text only supplies targets.
- **v5.4** compared fixed four passes against a visible-cue policy for every model. The policy uses the longest parsed chain in the batch, with at least two passes and a four-pass fallback if a plan is unavailable. Each answer reuses its prompt's cache depth. Liquid memory probes without supplied records always use four passes. A separate sweep tested cosine stopping with a 0.15 distance threshold, the cue-based minimum and an eight-pass cap.
- **v5.5** used new reasoning worlds and new story prefixes to repeat the control and all three planned combinations. Each combination includes both curriculum changes and the depth mixer, with the optimizer and objective indicated in its name. This covers the proposed methods without enumerating every subset. An exploratory follow-up repeated the two strongest individual changes and paired them without ordering. This last pairing was selected after inspecting the screen and is excluded from promotion.

## Results

A paired case needs both free answers, including the terminating newline. The primary measure pools an ordered fork, a literal three-hop query and a synonym three-hop query. Each panel uses 24 worlds per seed. The same worlds are used across seeds, giving 216 seed-by-world scores. Single-hop questions count toward timing only. Screen indices start at 50000, confirmation at 60000. The memory and multiword batteries are repeated unchanged. Capacity tests 16 subjects across 16 assignments per seed and requires both opposing assignments to be correct for each subject.

Tables show pooled successes with denominators in headers. Train time and peak allocated memory are medians on an RTX 3080 with PyTorch 2.9.1+cu130. Reader times are median CPU seconds for the four panels, 192 prompts per seed, shown as fixed / routed. The CPU workers overlapped other evaluation and GPU work. Small timing differences are noisy. No end-to-end GPU serving speedup is established.

### Screen

| Method | Four /216 | Routed /216 | NLL | Train s | Peak MiB | Reader s | Revise /72 | Retain /72 | Separate /72 | Capacity /768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen | 170 | 170 | - | - | - | 3.68 / 3.34 | 72 | 72 | 72 | 768 |
| outer32 | 170 | 157 | 6.6663 | 9.83 | 372.7 | 3.51 / 3.13 | 72 | 72 | 72 | 766 |
| vs | 174 | 164 | 6.6859 | 9.74 | 374.1 | 3.70 / 3.03 | 72 | 72 | 72 | 766 |
| nsr | 174 | 164 | 6.6910 | 9.63 | 374.1 | 3.47 / 3.21 | 72 | 72 | 72 | 766 |
| mona | 164 | 156 | 6.6619 | 9.54 | 375.6 | 3.16 / 3.15 | 72 | 72 | 72 | 766 |
| rho | 176 | 161 | 6.6594 | 11.12 | 373.2 | 3.36 / 3.10 | 72 | 72 | 72 | 766 |
| order | 167 | 162 | 6.5683 | 11.37 | 373.2 | 3.28 / 3.33 | 71 | 71 | 67 | 752 |
| curriculum | 163 | 161 | 6.5682 | 11.48 | 373.2 | 3.52 / 3.38 | 69 | 69 | 66 | 724 |
| depth | 175 | 161 | 6.6650 | 9.90 | 383.1 | 3.59 / 3.12 | 72 | 72 | 72 | 766 |
| top | 167 | 155 | 6.6660 | 9.53 | 449.7 | 3.66 / 3.18 | 72 | 72 | 72 | 766 |
| mtp | 168 | 155 | 6.6667 | 9.55 | 450.7 | 3.93 / 3.30 | 72 | 72 | 72 | 766 |
| soft | 167 | 155 | 6.6672 | 9.86 | 642.7 | 3.65 / 3.46 | 72 | 72 | 72 | 766 |
| vs_top | 165 | 162 | 6.5827 | 12.16 | 462.1 | 3.78 / 3.15 | 69 | 69 | 66 | 719 |
| nsr_soft | 164 | 161 | 6.5878 | 12.35 | 655.1 | 3.51 / 3.00 | 69 | 69 | 66 | 724 |
| mona_soft | 167 | 163 | 6.5569 | 11.77 | 656.5 | 3.28 / 2.86 | 62 | 68 | 66 | 681 |
| rho_depth | 178 | 165 | 6.6583 | 11.46 | 384.5 | 3.08 / 2.68 | 72 | 72 | 70 | 765 |

### Confirmation

| Method | Four /216 | Routed /216 | NLL | Train s | Peak MiB | Reader s | Revise /72 | Retain /72 | Separate /72 | Capacity /768 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen | 166 | 166 | - | - | - | 3.81 / 3.21 | 72 | 72 | 72 | 768 |
| outer32 | 177 | 175 | 6.6543 | 9.97 | 372.7 | 3.49 / 2.84 | 72 | 72 | 72 | 766 |
| vs_top | 168 | 159 | 6.6458 | 11.99 | 463.9 | 3.49 / 3.05 | 62 | 68 | 66 | 680 |
| nsr_soft | 160 | 158 | 6.6510 | 11.67 | 656.8 | 3.56 / 3.08 | 63 | 69 | 66 | 705 |
| mona_soft | 171 | 160 | 6.6265 | 11.82 | 658.3 | 3.24 / 3.10 | 54 | 54 | 53 | 592 |
| rho | 177 | 177 | 6.6574 | 10.85 | 373.9 | 2.89 / 2.69 | 72 | 72 | 70 | 760 |
| depth | 177 | 176 | 6.6525 | 9.50 | 384.9 | 2.98 / 2.64 | 72 | 72 | 70 | 760 |
| rho_depth | 177 | 177 | 6.6550 | 11.13 | 385.4 | 2.80 / 2.51 | 71 | 71 | 67 | 753 |

## Interpretation

The decision rule requires at least two percentage points more paired reasoning accuracy, gains on two seeds and no losing seed, mean NLL within 1%, at least 5% savings in one efficiency measure with neither time regressing over 5%, and no per-seed memory or safety loss against either reference. Lower NLL alone cannot pass.

- Self-RHO gained six pairs over the control, all on seed 1701. It cost 13.2% more training time including reference scoring. Depth mixing gained five on the same seed. VS and NSR each gained seven there and lost three on 1703.
- The MONA combination had the lowest screen NLL but lost 10 revision cases and 87 full-bank cases versus frozen. On confirmation it lost 18 and 176 respectively. All three planned combinations lost paired reasoning accuracy against the training control in both phases.
- Pairing Self-RHO and depth mixing without ordering increased the screen score to 178, with changes of +7, 0 and +1. It used 16.7% more training time than the control and lost context separation. In confirmation, each change alone and the pairing tied the control on every seed. The gains did not repeat.
- The fixed frozen reader handled all 72 external rebindings in each phase. It scored zero on the 36 strict multiword outputs and both 72-case missing-link panels in each phase. The relative checks protect existing capabilities only. These development probes cannot establish broad reasoning mastery.
- Cue routing averaged three prompt passes. On the control, it reduced the screen from 170 to 157 correct pairs and confirmation from 177 to 175. On frozen v4.9 the primary score stayed equal but single-hop accuracy fell from 69 to 64 out of 72 on the screen and 70 to 64 on confirmation.

### Depth sweep

Eight additional worlds per panel and seed starting at 52000. Each cell gives three-hop pairs out of 72 and single-hop pairs out of 24.

| Model | 1 pass | 2 | 4 | 8 | 12 | 16 | 25 | Cue | Cue + cosine |
|---|---|---|---|---|---|---|---|---|---|
| outer32 | 0 / 14 | 0 / 24 | 55 / 24 | 49 / 24 | 33 / 21 | 33 / 16 | 33 / 16 | 50 / 24 | 50 / 24 |
| depth | 0 / 15 | 0 / 24 | 56 / 24 | 51 / 24 | 35 / 22 | 35 / 16 | 35 / 16 | 51 / 24 | 51 / 24 |

Four passes were best for these three-hop tasks. At 12 or more, seed 1703 lost every three-hop pair. Longer inference after training at four passes does not test whether training with variable depth would help.

## Reproduction

Use a checkout with the earlier verified tokenizer, filtered cache and frozen bundles. Supply their paths in `$tok`, `$cache` and `$root`. Run from the repository root with the project Python environment active. Use fresh output directories. The final protocol below runs the follow-up arms alongside the main runs. Their timings can vary with execution order.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$a = 'checkpoints/v5-repeat'
$b = 'checkpoints/v5-repeat-confirm'
$arms = 'outer32','vs_top','nsr_soft','mona_soft','rho','depth','rho_depth'
python -m dev_slm_liquid.v5_train $tok $cache $root $a
python -m dev_slm_liquid.v5_memory $tok $root $a
python -m dev_slm_liquid.v5_reader $tok $root $a
python -m dev_slm_liquid.v5_reader $tok $root $a --sweep --arms outer32 depth
python -m dev_slm_liquid.v5_train $tok $cache $root $b --phase confirm --arms $arms
python -m dev_slm_liquid.v5_memory $tok $root $b --arms frozen $arms
python -m dev_slm_liquid.v5_reader $tok $root $b --phase confirm --arms frozen $arms
python -m dev_slm_liquid.v5_report $tok $cache $a $b "$b/report.json"
```

Two initial measurements were replaced. The cue parser needed additive attention bias converted from the boolean mask. Scoring now checks the actual pass histogram. The added depth branch needed a seed independent of run order. The study uses seed plus 202 and rejects unmatched depth starts. All affected screen runs were repeated. Only corrected results appear in the scorecard. No checkpoints, corpora or memory stores are included.
