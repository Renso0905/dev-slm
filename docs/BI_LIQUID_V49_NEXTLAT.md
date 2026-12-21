# Bi-Liquid BACA v4.9 NextLat continuation experiment

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [Frozen baseline](BI_LIQUID_V49.md) · [Experimental scorecard](../reports/bi_liquid_v49_nextlat.json)

**Keep the auxiliary objective experimental.** The matched next-token control reproduced the increase from 5,902 to 5,997 complete ordered answers. NextLat reduced held-out language loss by 0.000247 nats per token relative to this control. That corresponds to a perplexity reduction of about 0.025%.

The owner explicitly authorized this isolated study. The baseline, original training gates and project pretraining defaults remain unchanged. The v4.9 loader rejects experimental files unless the caller names the arm.

## Matched result

| Measure | Frozen v4.9 | NTP continuation | NextLat continuation |
|---|---:|---:|---:|
| Story loss, nats per token | 10.335749 | 6.988170 | 6.987923 |
| Loss immediately after known predicate forms | 10.352498 | 6.640089 | 6.639422 |
| First token on order panels /6,000 | 6,000 | 6,000 | 6,000 |
| Complete ordered answers /6,000 | 5,902 | 5,997 | 5,997 |
| Strict order worlds /1,200 | 1,127 | 1,197 | 1,197 |
| Original distinct cycles /120 | 112 | 119 | 119 |
| Tense grid /4,608 | 3,072 | 3,072 | 3,072 |
| Reverse transfer /1,152 | 720 | 704 | 704 |
| Two-frame transfer /1,344 | 340 | 319 | 319 |
| Revision and neighbor /360 | 360 | 360 | 360 |
| Sixteen subjects /768 | 768 | 768 | 768 |

The frozen and continued models have different exposure. Only the last two columns isolate the auxiliary loss. The 95 additional complete ordered answers came from better termination on seed 1703. Both continued arms lost lexical successes. The historical “possesses / spotted” panel fell from 240/360 to 120/360 in both arms. Direct ownership of unfamiliar items improved from 284/360 to 320/360. Every reported behavioral count matched between NTP and NextLat across ten development sections and three seeds. This does not imply identical logits or identical errors on every example.

| Seed | NTP loss | NextLat loss | Paired change |
|---|---:|---:|---:|
| 1701 | 6.962990 | 6.962961 | −0.000028 |
| 1702 | 7.235348 | 7.235136 | −0.000212 |
| 1703 | 6.766171 | 6.765671 | −0.000501 |

Changes use paired unreduced losses accumulated in double precision. The empirical 95% interval across 10,000 whole-story bootstrap draws is [−0.000314, −0.000179]. An exploratory subset of 2,882 positions per seed immediately after an exact predicate-table form gave −0.000667 [−0.000785, −0.000553]. This is a lexical screen without part-of-speech annotation. These intervals condition on three seeds and the selected corpus. They do not establish seed-level significance, event understanding or transfer to a new natural-language domain.

## What was trained

The [study](../dev_slm_liquid/nextlat_v49.py) is a one-step Smooth L1 adaptation of [Next-Latent Prediction](https://arxiv.org/pdf/2511.05963). After four Core iterations and Coda normalization, a 256-dimensional state and a detached 64-dimensional embedding of the following token enter a bias-free 320 → 64 → 256 SiLU predictor. Its target is the detached next normalized state. The objective is causal token cross-entropy plus 0.1 times the mean per-coordinate Smooth L1 loss. No KL term or multi-step rollout was included. The auxiliary head has 36,864 parameters. It is separate from the model and optimizer for the shared weights. It is never exported.

The backbone sees only causal text, with no evidence pages, task labels, synthetic answers or session writes. The shifted token goes to the auxiliary head only at the earlier prediction position. Each window stays within one story, masks adjacent pairs involving reserved IDs, and excludes the final unavailable transition. This tests sequence representations, not successive passes of the query cursor. The cursor and vocabulary table are used during reader evaluation.

The source is the digest-verified v4.1.11 cache of lowercase, punctuation-stripped TinyStories, with the v4.1.8 document filter and deduplication. Take one 65-token prefix per sufficiently long story. Select 2,048 unique prefixes from the beginning, then 256 disjoint prefixes from the end. Each provides 64 next-token targets. These evaluation stories are held out from the continuation, but were in the corpus used for the earlier shared lexical table. That table is inactive in plain causal scoring.

For each seed, reload the same frozen v4.9 snapshot separately for each arm. Use identical data order, 256 updates, batch size eight, 131,072 targets, the existing hybrid Muon/AdamW optimizer with peak learning rate 0.0001, 12 warmup and 51 decay steps, weight decay 0.1 and gradient clipping at 1.0. The training-only head uses its own AdamW and the same learning-rate schedule. CUDA bfloat16 autocast was used on an RTX 3080. Inference evaluations reload the saved exports. All nine exports have 2,456,283 resident entries each. Timings and CUDA allocator peaks are recorded per run. Concurrent CPU evaluation makes timings approximate.

## Reproduction

Use the environment variables, baseline exports and evaluation commands in [the baseline notes](BI_LIQUID_V49.md). The following commands explicitly opt in to the research comparison. They create the two additional snapshots in each seed folder. All development results are from free decoding except language loss. The public V2 panel and the separate cross-feature diagnostic belong to the frozen baseline evaluation.

```powershell
& $py -m dev_slm_liquid.nextlat_v49 $tok $data $out --experiment
& $py -m dev_slm_liquid.language_v49 $tok $data $out
foreach ($seed in 1701,1702,1703) {
    & $py -m dev_slm_liquid.score_v49 $tok $out $seed --arms ntp nextlat
}
& $py -m dev_slm_liquid.report_v49 $tok $out "$out/experiment.json" --experiment
```

To load the experimental model explicitly, use `load_bundle(Path("checkpoints/v49/1701/nextlat.pt"), arm="nextlat")` from `dev_slm_liquid.bundle_v49`. The control uses `ntp.pt` and `arm="ntp"`.
