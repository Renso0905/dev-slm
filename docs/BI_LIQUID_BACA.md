# Bi-Liquid BACA model names

Use **Bi-Liquid BACA vX.Y — Size (Variant)** on first mention. The version identifies the research generation, the size gives the parameter budget, and the variant identifies the training or architectural choice. In a Bi-Liquid BACA table, use a shorter label such as **v6.2 — 6M (Variable Depth)**. Within one version and size, the variant alone is enough.

## Model and study index

| Name | Earlier label or identifier | Role |
|---|---|---|
| [Bi-Liquid BACA v5.9 — 3M (Balanced)](BI_LIQUID_BALANCE.md) | Balanced 3M, #93 | Parent shared by the v6.0 continuations |
| [Bi-Liquid BACA v6.0 — 3M (Continued)](BI_LIQUID_V6.md) | 3M continued | Same size as #93 with additional training |
| [Bi-Liquid BACA v6.0 — 5M (Core Only)](BI_LIQUID_V6.md) | 5M Core-only | Wider recurrent update |
| [Bi-Liquid BACA v6.0 — 6M (Balanced)](BI_LIQUID_V6_BALANCED.md) | Balanced 6M, 6M original | Default and [field guide](BI_LIQUID_V6_6M_FIELD_GUIDE.md) reference |
| [Bi-Liquid BACA v6.1 — 6M (Gated)](BI_LIQUID_V61.md) | Output Gate, arm E, `output` | Token-dependent output gate |
| [Bi-Liquid BACA v6.2 — 6M (Control)](BI_LIQUID_V62.md) | v6.2 control | Fixed-depth comparison at the v6.2 width |
| [Bi-Liquid BACA v6.2 — 6M (Variable Depth)](BI_LIQUID_V62.md) | Variable depth, `depth` | Reasoning reference trained at two, four and six passes |
| [Bi-Liquid BACA v6.3 — 3M (Matcher Study)](BI_LIQUID_V63_RESCUE.md) | Matcher Rescue | Experiment comparing control, optimizer and temperature across six training seeds |
| [Bi-Liquid BACA v6.3 — 6M (Variable Depth)](BI_LIQUID_V63_EXPANSION.md) | Six control expansions | Continues each v6.3 3M control with the v6.2 Variable Depth recipe |
| [Bi-Liquid BACA v6.4 — 6M (Compositional Learning)](BI_LIQUID_V64.md) | Remapping and copy curriculum | Tests unfamiliar game cues with the same starts and architecture as v6.3 |
| [Bi-Liquid BACA v6.5 — 6M (Relational Diagnostics)](BI_LIQUID_V65.md) | Frozen evaluation of the v6.4 panel | Traces cue identity, evidence routing and scalar reads across 24 checkpoints and varies the number of independent rules |

**Which 3M checkpoint?** The v5.9 (Balanced) label is retrospective. Use #93 or `.balanced.pt` to locate the parent. The [earlier v5.9 generation test](BI_LIQUID_REASONING.md#v59--generation) describes a separate evaluation. The v6.0 (Continued) checkpoint is a sibling of the 5M and 6M continuations. All three start from #93.

**Which 6M control?** Use v6.0 (Balanced) for comparisons with the default. Use v6.2 (Control) to isolate the effect of variable depth. The [width audit](BI_LIQUID_V63_AUDIT.md) explains why their wheel scores differ.

## Reporting inference settings

Keep the model name tied to its trained weights. Record inference passes and input gain separately, along with the seed and evaluation panel when reporting scores.

| Bi-Liquid BACA model | Inference passes | Input gain | Use |
|---|---:|---:|---|
| v6.0 — 6M (Balanced) | 4 | 1 | Default |
| v6.0 — 6M (Balanced) | 4 | 0.5 | Half-gain replay of the same weights |
| v6.2 — 6M (Variable Depth) | 2 | 0.625 | [Reasoning reference](BI_LIQUID_V63_PREFLIGHT.md) |

The v6.3 preflight evaluated existing v6.2 weights. The v6.3 matcher study trained 3M models. Its six control checkpoints became the parents of the v6.3 6M models. Cite the specific study arm and training seed when reporting results.

Use the original filenames, command names, arm IDs and scorecard keys to reproduce historical runs. Earlier reports cover [relational memory](BI_LIQUID_V3.md), [the frozen v4.9 reader](BI_LIQUID_V49.md), [v5.0–5.5](BI_LIQUID_V5.md) and [v5.6–5.9](BI_LIQUID_REASONING.md).
