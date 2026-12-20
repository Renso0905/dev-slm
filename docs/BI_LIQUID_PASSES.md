# Protecting BACA memory and training for additional passes

**Keep the existing four-pass default.** A compressed correction preserved all measured bank capabilities. Letting the reader follow longer visible queries also made five- and six-hop questions tractable. The separate advantage from variable-depth training failed to repeat on the main test. No training recipe met every [predefined condition](BACA_PASS_PROTOCOL.md) across both phases.

The [scorecard](../reports/bi_liquid_passes.json) contains the seed-level results, weight fingerprints, depth schedules, measured costs, rejection reasons and intermediate checks. All changes are opt-in under issue #60. No external weights, sealed evaluations or task-specific entailment labels were used.

## Matched experiment

Twenty-four RTX 3080 continuations crossed two update scopes with two training schedules over seeds 1701–1703 and both disjoint v5 story splits. The frozen reference received no updates. The runs began with the same seed's v4.9 export and used one causal next-token loss per position. Each continuation had 64 updates of 32 filtered stories with 64 targets each, 131,072 targets in all, plus 16,384 held-out targets. Each schedule spent 256 Core passes over its 64 batches. Variable training repeated 2, 4, 2, 8. Both used FP32 parameters, BF16 autocast, 0.0004 base learning rate, WSD, gradient clipping at 1, the outer32 optimizer partition and 1,024-position vocabulary checkpointing. The protected arms updated only the Core and loop controls, 468,448 eligible weights. Tensor hashes verify the rest stayed frozen.

Each table reports pooled successes for the initial screen / confirmation. Strict success needs both answers with termination. The reasoning tests used 24 worlds per panel and seed. Seeds repeat the same worlds, so scores count seed-by-world trials. The memory tests repeat the established v5 bank battery. New story windows and reasoning problems were used in confirmation. The held-out prefixes come from the wider corpus used for the original lexical tables, which are inactive during text prediction.

| Training | Full bank /768 | Revision /72 | Retention /72 | Context separation /72 | Three hops at four passes /216 | Five or six hops at eight passes /144 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen v4.9 | 768 / 768 | 72 / 72 | 72 / 72 | 72 / 72 | 168 / 151 | 123 / 123 |
| Standard, fixed | 766 / 766 | 72 / 72 | 72 / 72 | 72 / 72 | 178 / 170 | 137 / 144 |
| Core only, fixed | 680 / 768 | 66 / 72 | 67 / 72 | 59 / 72 | 170 / 151 | 123 / 123 |
| Standard, variable | 758 / 724 | 72 / 69 | 72 / 69 | 70 / 66 | 182 / 172 | 144 / 144 |
| Core only, variable | 704 / 768 | 68 / 72 | 68 / 72 | 60 / 72 | 170 / 151 | 123 / 123 |
| Compressed guard, fixed | 768 / 768 | 72 / 72 | 72 / 72 | 72 / 72 | 176 / 166 | 137 / 144 |
| Compressed guard, variable | 768 / 768 | 72 / 72 | 72 / 72 | 72 / 72 | 176 / 166 | 144 / 144 |

The last two rows are follow-up interventions on the two standard training runs. They activate the correction during the entire liquid bank session and on short supplied-evidence requests. Long requests and ordinary text use the trained weights. All eight-pass long scores use the same extended cue reader. Short requests use the original four-cue reader. Full-bank capacity tests 16 subjects in 16 assignments per seed and requires both opposing labels per subject.

| Training | Four-pass held NLL | Eight-pass held NLL | Median training s | Median peak allocated MiB |
|---|---:|---:|---:|---:|
| Standard, fixed | 6.6663 / 6.6543 | 6.7030 / 6.6895 | 9.97 / 9.80 | 373.5 / 373.5 |
| Core only, fixed | 8.8563 / 8.8470 | 8.8824 / 8.8762 | 8.45 / 8.98 | 320.1 / 320.1 |
| Standard, variable | 6.7167 / 6.6985 | 6.7297 / 6.7122 | 9.55 / 10.16 | 603.1 / 603.1 |
| Core only, variable | 8.9123 / 8.8920 | 8.8817 / 8.8686 | 8.30 / 8.99 | 551.1 / 551.1 |

Peak allocation reflects training before guard construction. Timings overlapped CPU workers. Small speed differences are inconclusive.

## Memory protection

Freezing the writer and output layers still left the Core in the path from memory to generated answer. Seed 1703 lost 88 full-bank pairs in the fixed Core-only screen and 64 in the variable screen. Four-pass NLL was about 33% worse than with full updates.

The follow-up uses a rank-24 truncated singular value decomposition of the difference between the starting and trained parameters. Small tensors use exact differences. A write or read session adds these corrections to the trained weights, including during query encoding. The trained tensors are unchanged outside that scope. A guard must be rebuilt for each checkpoint. It cannot repair records already written under a different encoder. This is a checkpoint-level intervention. It does not keep the shared Core invariant during optimization or establish in-place migration of a live store.

| Persistent component | Entries |
|---|---:|
| Neural model | 2,009,665 |
| Existing lexical tables | 446,618 |
| Corrections | 520,674 |
| Total with guard | **2,976,957** |

The 3M cap covers persistent model entries. The original export is read from disk to construct the corrections offline, with temporary SVD workspace. Only the adapted parameters, lexical tables and correction factors are required for subsequent inference. The guard adds no optimizer state. Median CPU setup was 0.13 s for factorization and installation. A paired, warmed single-query four-pass CPU measurement on an empty bank state went from 14.95 to 19.78 ms, a 32.5% median paired increase. This excludes tokenization and writes. There is no GPU serving latency claim.

A separate replay of confirmation seed 1701 captured intermediate parameters. This seed was chosen after observing the largest ordinary variable-training regression. The final replay weight hashes differ from the main run, although final capacity counts match. Rebuild the correction before each memory assessment.

| Update | Standard fixed /256 | Standard variable /256 | Guarded fixed /256 | Guarded variable /256 |
|---|---:|---:|---:|---:|
| 16 | 256 | 256 | 256 | 256 |
| 32 | 256 | 254 | 256 | 256 |
| 48 | 254 | 240 | 256 | 256 |
| 64 | 254 | 212 | 256 | 256 |

All 12 guarded main checkpoints and eight replay snapshots reached the maximum on all 15 bank measures. The guard also passed 72/72 external rebinding pairs per phase and schedule. Missing-link rejection and strict multiword generation remained at zero, as in frozen v4.9. On seed 1702, the guarded short reader lost one synonym pair in the screen, scoring 60/72 versus 61/72 over the three short reasoning panels. This failed the per-seed rule despite the higher pooled score.

## What the extra passes accomplished

Each ordered pair shares its six records and cue multiset. Swapping the fourth and fifth predicates changes the required endpoint. Confirmation reverses the two predicate roles and changes an edge. The original four-cue cursor cannot track both longer prompts. The extended reader permits eight visible cues without adding weights. Neither reader sees the target or evaluation depth.

| Reader and weights | Four passes /144 | Eight passes /144 |
|---|---:|---:|
| Original cursor, frozen | 2 / 2 | 1 / 3 |
| Extended cursor, frozen | 4 / 2 | 123 / 123 |
| Extended cursor, fixed training | 5 / 1 | 137 / 144 |
| Extended cursor, variable training | 6 / 1 | 144 / 144 |

The variable schedule improved eight-pass scores on every seed in the screen by 4, 2 and 1 pairs. Confirmation gains were 0, 0 and 0. Training at variable depth did not consistently improve the benefit of additional passes. Always using eight also hurt short reasoning, with 158 / 151 pairs versus 182 / 172 for four on the variable model.

The mixed dispatcher separates rows by visible length and valid cue count, restores their original order, and keeps unrecognized or short queries at four. Each mixed check ran 64 short and 32 long prompts. Paired hit IDs matched the corresponding isolated subsets. This dispatch uses an extra encoding step. The implementation is for development experiments.

An exploratory transfer panel used the confirmation checkpoints with 24 new five-hop and 24 new six-hop worlds per seed. Each pair holds the query fixed and swaps two record endpoints. Its repeated predicates differ from the ordered fork test.

| Weights | Four /144 | Visible five or six /144 | Eight /144 |
|---|---:|---:|---:|
| Frozen | 0 | 131 | 131 |
| Fixed training | 1 | 135 | 143 |
| Variable training | 1 | 144 | 144 |

All nine additional exact-depth successes over fixed training came from one seed. The variable model's median CPU time for 96 transfer prompts was 2.01 s at the visible depth versus 2.91 s at eight. This panel used homogeneous batches and a small synthetic vocabulary. General transfer remains unverified.

## Reproduce locally

Run from the repository root with the Python environment active. Set `$tok`, `$cache` and `$root` to the verified v5 tokenizer, filtered story cache and v4.9 bundle directory. Use a fresh output directory. The original study ran independent CPU workers concurrently.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$b = 'checkpoints/passes-repeat'
python -m dev_slm_liquid.pass_train $tok $cache $root $b
foreach ($part in 'memory','answers') {
    python -m dev_slm_liquid.pass_eval $tok $root $b --part $part
}
foreach ($phase in 'screen','confirm') {
    python -m dev_slm_liquid.pass_route $tok $root $b --phase $phase
}
python -m dev_slm_liquid.pass_guard $tok $root $b
foreach ($arm in 'control','variable') {
    python -m dev_slm_liquid.pass_session $tok $root $b --arm $arm
    python -m dev_slm_liquid.pass_checkpoints $tok $cache $root $b --arm $arm --capture
    python -m dev_slm_liquid.pass_checkpoints $tok $cache $root $b --arm $arm
}
foreach ($arm in 'frozen','control','variable') {
    python -m dev_slm_liquid.pass_transfer $tok $root $b --arm $arm
}
python -m dev_slm_liquid.pass_report $b "$b/report.json"
```

Use `pass_session.guarded` to load a measured development checkpoint and its correction, `pass_guard.bank_mode` under inference mode around an entire liquid bank session, and `pass_route.predict` for mixed development examples. The latter enforces the existing development-only generator. Keep the reader and guard paired by fingerprint. No weights or stores are committed.
