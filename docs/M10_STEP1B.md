# M10 Step 1b • Diverse-phrasing cue-contrast continuation (3-seed confirmation)

**Three independent continuation seeds (`1701`, `1702`, `1703`) confirm two distinct effects at 10M (512 steps, 1,572,864 scored targets, zero new parameters):**

1. **Prompt-format & interface unlock (+17.7 pp on Mode B):** Replacing M9's rigid 24-token prose with diverse natural phrasings, variable prefix lengths (14–72 tokens, including 4-block `\n\n`-separated multi-note contexts), and compact 6-token completions with newline/period boundaries lifted **both** `cue_diverse_bound` (**37.40%** mean overall, **48.91%** mutual) and the matched unbound control `cue_diverse_roles` (**37.46%** overall, **47.39%** mutual) from Stage 2's **19.70%** and M9's **25.07%**. Because the scrambled control gained nearly identically on overall Mode B, that +17.7 pp jump is primarily a format/memory-access unlock rather than new multi-hop composition.
2. **Genuine episodic relational binding on strict zero-shot diagnostics (3/3 seeds):** Where format and frequency shortcuts cannot solve the task (unseen words + unseen `"Question: ...?\nAnswer:"` phrasing), intact `cue_diverse_bound` beat the matched control `cue_diverse_roles` on every seed:
   - **Zero-shot 1-link Opposite vs. Same complete cue pairs:** **`14/32` (43.8%)** on all three seeds (`14, 14, 14`) vs. **`2.0/32` (6.3%)** for `cue_diverse_roles` (`3, 2, 1`) and `1/32` for M9.
   - **Frozen-weight list linking (Miconi & Kay, unseen words):** Near bridge **`9.3/16` (58.3%, +11.21 nats)** vs. `4.0/16` (+7.41 nats); Far bridge (2 hops past bridge, absent from the linking sentence) **`5.3/16` (33.3%, +7.61 nats)** vs. `2.0/16` (+3.70 nats), with exact `0.0` rollback drift.
   - **Mode B Mutual Entailment:** `cue_diverse_bound` beat `cue_diverse_roles` on 3/3 seeds (`48.91%` vs. `47.39%` mean, `+1.52 pp`).
3. **Remaining gap:** Two-step within-group cue switching on unseen question phrasing (`opp_2link_freq_equal`, `temporal_2link_imm_vs_final`) remains at `0/32–1/32` across all three 512-step seeds, and Mode B double-opposition combinatorial accuracy remains low (`14.7/96` bound vs. `13.0/96` roles).

## 3-seed paired results (512 steps, 1.57M tokens each)

| Seed & Arm | Train Tok-0 Acc | Val NLL | Mode B Mutual (702) | Mode B Comb (750) | Mode B Overall (1,452) | Opp Comb (96) | 1-Link Opp/Same Pairs (32) | Bridge Near (16) | Bridge Far (16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 (`before`) | — | 1.640 | 20.80% | 18.67% | 19.70% | 14 | 5 | 6 (+4.11) | 2 (+1.06) |
| M9 Intact (`1701`) | — | 1.612 | 28.77% | 21.60% | 25.07% | 9 | 1 | 7 (+10.90) | 3 (+4.90) |
| `1701` `cue_div_roles` | 49.4% | 1.620 | 48.15% | 28.93% | 38.22% | 13 | 3 | 4 (+7.42) | 2 (+3.63) |
| `1701` `cue_div_bound` | 74.3% | 1.618 | **49.86%** | 26.93% | 38.02% | 13 | **14** | **10 (+10.74)** | **5 (+7.36)** |
| `1702` `cue_div_roles` | 49.3% | 1.620 | 46.30% | 28.13% | 36.91% | 14 | 2 | 4 (+7.41) | 2 (+3.73) |
| `1702` `cue_div_bound` | 75.3% | 1.616 | **48.72%** | 26.93% | 37.47% | 15 | **14** | **9 (+10.92)** | **6 (+7.99)** |
| `1703` `cue_div_roles` | 49.0% | 1.620 | 47.72% | 27.47% | 37.26% | 12 | 1 | 4 (+7.41) | 2 (+3.73) |
| `1703` `cue_div_bound` | 75.0% | 1.617 | **48.15%** | 26.00% | 36.71% | 16 | **14** | **9 (+11.98)** | **5 (+7.48)** |
| **3-seed mean (`roles`)** | **49.2%** | **1.620** | **47.39%** | **28.18%** | **37.46%** | **13.0** | **2.0/32** | **4.0/16 (+7.41)** | **2.0/16 (+3.70)** |
| **3-seed mean (`bound`)** | **74.9%** | **1.617** | **48.91%** | **26.62%** | **37.40%** | **14.7** | **14.0/32** | **9.3/16 (+11.21)** | **5.3/16 (+7.61)** |

*Note:* All six runs started from the same 9,868,292-parameter Stage 2 checkpoint (`ce4fa4ca...`), used identical `exposure_sha256` within each seed pair, and passed zero-leakage filtering with no benchmark prompts, choice arrays, or banned entities in training.

## Next experiments

1. **Longer training at 10M (1,536 steps = 3× budget):** Test whether 2-step cue switching and combinatorial accuracy unlock simply from converging past 75% Token-0 accuracy across the 20+ phrasing styles.
2. **Parameter-matched iterative working memory (`M10-WM` vs. `M10-WM-NoExchange`):** Test whether letting retrieved M5 tokens update iteratively across shared-weight refinement rounds (with per-token live keys) unlocks 2-step within-group composition where frozen 1-layer Prelude encoding plateaus.
