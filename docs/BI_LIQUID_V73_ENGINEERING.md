# Bi-Liquid BACA v7.3 pre-training audit

[Issue #142](https://github.com/Renso0905/dev-slm/issues/142) · [Full checkpoint audit](../reports/bi_liquid_v73_audit.json) · [Matched development control](../reports/bi_liquid_v73_matched.json) · [Regression tests](../tests/test_v73.py)

**Ready for assessment at step zero.** This is a separate scratch export, schema `baca-v7.3.0`, seed 7101. All 100,000,000 learned parameters match the v7.2 starting values element for element. Changes to the computation, memory routing and loss give those weights different behavior. The only added persistent calibration state is 192 FP32 values (768 bytes). Exact reload agrees with a fresh CPU construction, including next-token probabilities with and without a book. The audit verified the four checkpoint hashes before and after probing. No v7.3 optimizer update, external pretrained weights, sealed evaluation, corpus fitting or task-specific entailment labels entered the build.

## What was restored

The [journal](../dev_slm_liquid/v73/journal.py) replays the authorized SQLite snapshot before retrieval. Only confirmed, active rows can become candidates. The [liquid bank](../dev_slm_liquid/v73/liquid.py) rebuilds neural state per round from admitted observations. The full scoped history can inform a context decision even when more than eight events are needed. The model can use earlier admitted evidence through its working slots. Pending observations and inactive branches stay outside the pointer and matrix.

| Capability | Implementation and intervention | Result on the full checkpoint |
|---|---|---|
| Liquid associative writing | Feed the addressed 16-vector back to the 64-channel cell. Use its candidate and bounded write in the 32 × 16 matrix update. Disable with `liquid_write=False` | Largest matrix change 0.14649 |
| Habituation | Independent 0.90 trace for repeated, calibrated drives. Toggle `habituation` | Peak trace 0.40951. Disabling changed the matrix by 0.00235 |
| Desensitization | Independent 0.97 trace for strong repeated drives. Toggle `desensitization` | Peak trace 0.14127. Disabling changed the matrix by 0.00034 |
| Statistical surprise | Score a conflicting outcome before counting it, using a smoothed frequency and the uniform reference after eight confirmations. Toggle `surprise` | With eight blue observations, two green observations stayed pending. Without surprise the second confirmed a replacement |
| Context discovery | Accumulate evidence for a consistent change. Split above log(16) after confirmation, with up to eight inferred histories per explicit context. Toggle `discovery` | Three consistent surprises opened history 1. Disabling discovery kept history 0 |
| Tentative histories and rollback | Fork above log(4). A return to the old outcome cancels the probe. Expire unresolved probes after eight subsequent observations. Toggle `speculation` | Pending reads requested clarification with exactly unchanged hidden states. A return to blue rolled back. Disabling speculation removed the trial branch |
| Context restoration | Compare the observed value with sampled inactive histories. Require a unique positive fit. Toggle `restoration` | Eight blue, eight green and three blue observations restored history 0. Disabling restoration opened history 2 |
| Adaptive retention | Four nominal half-lives of 1, 4, 16 and 64 time units. Learned rates bounded to 0.5–2 times nominal age both state and matrix. Toggle `retention` | Disabling elapsed-time aging changed the matrix by 0.06031. Equal timestamps still produce separate writes |
| Prototype routing and soft reads | Match normalized cues with active bias 0.10 and margin 0.15. Mix eligible clusters at temperature 0.10. Toggle `prototypes` and `soft_context` separately | Three weights of 0.0125, 0.0163 and 0.9713 became 0, 0 and 1 with hard selection. Removing prototypes changed hidden state by up to 0.184 |

The matrix changes above are maximum absolute differences on eight identical observations, each compared with the enabled configuration. They establish active mechanisms. They give no estimate of task accuracy. All interventions are available in [Options](../dev_slm_liquid/v73/spec.py).

### Differences from earlier liquid experiments

- The [original controller](../dev_slm_liquid/liquid.py) supplied quantiles at 60%, 95% and the maximum. This build estimates those from 512 seeded synthetic vectors at initialization. A channel outside the calibration range bypasses its own suppression. The minimum measured gain was 0.8721. Thresholds need a training-only distribution check before a long fit.
- The older eight-prior and slow-trace conditions could never trigger both gains inside an eight-record pack. Regulation now begins on the fourth consistent admitted event. The two traces work independently. Statistical discovery retains the longer journal threshold. New signatures and revisions reset the traces.
- The [older context bank](../dev_slm_liquid/contexts.py) could read tentative neural states. Here a speculative branch holds record references and counts. Only confirmation can publish those observations to the reader. Soft prototype mixing uses cues inside the active regime. Explicit context and statistical history selection happen first. This deliberately avoids blending stale or tentative facts back into an answer. The legacy fixed codebook and private task outcome metadata are absent.
- At most eight regimes are retained per explicit context. A new split evicts the earliest created inactive regime at capacity. Observations from distinct IDs can originate from the same source. Trust and source independence remain the publisher's responsibility. This mechanism assumes a single current value per episodic subject and predicate. It can misinterpret a genuinely multivalued relation as change.

## Direction, retrieval and answer generation

[Direction checks](../dev_slm_liquid/v73/direction.py) bind the missing argument for recognized short questions and default a bare chain to forward order. Explicit reverse queries remain available. The verifier rechecks every source, destination, direction and predicate up to the requested hop. It checks for alternative answers across visible eligible facts even when only one record fits. A learned role proposal cannot certify an answer. The following are supported endpoints or grounded decisions, measured against one record, “Ada likes Ben.”

| Prompt | v7.2 | v7.3 |
|---|---|---|
| Who likes Ada? | Ben | abstain |
| Who likes Ben? | Ada | Ada |
| Who does Ada like? | abstain | Ben |
| Who does Ben like? | abstain | abstain |
| Ada likes | Ben | Ben |
| Ben likes | Ada | abstain |

The [search](../dev_slm_liquid/v73/search.py) retains scoped lexical and dense retrieval, four fetches, eight whole records and 256 tokens per pack. It adds rarity-weighted query and bridge coverage to the admission order, reserving the best fitting literal match when available. Two records, `button|color|blue` and `blue|means|open`, supported the query `button color means`.

| Distractors | v7.2 required records in first pack | v7.3 required records in first pack | v7.3 verified path |
|---|---|---|---|
| 0, 6 | 2/2 | 2/2 | both hops |
| 16, 48, 96 | 0/2 | 2/2 | both hops |

Both candidates reached the initial fetch in every case. A separate test made the second record unavailable until a bridge term appeared. Fixing the query prevented the second hop. Two incompatible semantic values now produced clarification under both tight and full evidence budgets. **The untrained decoder's first greedy action matched the complete supported endpoint in 0/5 chain fixtures.** Use [session.generate](../dev_slm_liquid/v73/session.py) with `Options(grounded=True)` to withhold unsupported answers. Ordinary generation reports verification separately. Raw logits do not enforce grounding.

### Retrieval learning

The hard cutoff previously removed the direct score gradient for rejected candidates. During gradient computation in training mode, a supplementary next-token loss with coefficient 0.10 scores individually feasible fetched records. It averages token frequencies with one linked neighbor step where available, then uses a softmax mixture and a 5% uniform background. Only shifted, scored continuation tokens contribute. No supporting IDs or relevance labels are provided. Unpacked values cannot flow to the decoder through this loss. Switch it off with `retrieval_grad=False`. The default trainer and schedule also rotate a feasible excluded record into training packs. Explicit options control exploration. Evaluation always disables exploration and the extra loss.

With `lexical=False` and 16 distractors, both facts missed the pack in all four rounds. For the first token of “open”, their first-round auxiliary score derivatives were −0.00947 and −0.01448. All eight derivatives had the desired negative sign. A separate regression checked nonzero gradients to both neural query/key pairs. This establishes a path to learn. A common token can still reward irrelevant passages. Records outside the initial candidate sets get no direct gradient, and the neighbor mixture only looks one link ahead. Measure held-out recall with lexical assistance removed before attributing gains to learning.

## System audit and remaining risks

- **Capacity.** The [ledger](../reports/bi_liquid_v73_audit.json) assigns 43,524,608 parameters to the repeated core and 13,586,816 to working memory, together 57.11%. The four shared blocks, 16 slots, refiners, local recurrence, tied 8K vocabulary, matcher, ordered traversal, 2–12 token copying, decision distributions and verification projections remain. Facts are replaceable in the external journal. The architecture cannot guarantee that language training stores zero facts in parameters.
- **Comparability.** Earlier checkpoints, sources and scorecards remain separate. The [v7.1 controls](BI_LIQUID_V71_ENGINEERING.md) for variable depth, protected reader groups, matcher boost, remapping, row and per-start reads remain available. Protected groups and boost require explicit experiment setup. The model retains the full-width tied vocabulary and does not import the historical trained Balanced reader, low-rank expansion, old auxiliary heads or private task solver. It is a combination of mechanisms. No claim of identical historical behavior follows.
- **Interference.** Adding seven other properties of one subject at equal time lowered the cosine of the original key's read from 1.0 to 0.736 in v7.3 and 0.572 in v7.2. This single fixture measures vector drift. It does not establish factual recall or a reliable improvement. Stress this with paraphrases, multiple subjects and unseen aliases.
- **Control battery.** The [matched report](../reports/bi_liquid_v73_matched.json) verifies the prompt digest against the [prior report](../reports/bi_liquid_v72_matched.json). Same 384 text-only prompts, 192 pairs, four layouts, four passes, seed 7101. All four scratch v7 versions solved 0/12 groups. Earlier trained Balanced, v6.3 3M and expanded v6.3 controls scored 14/36, 63/72 and 58/72 across their seeds. These training histories differ. No 7B comparison or general intelligence result has been established.
- **Runtime.** A BF16 RTX 3080 backward pass at 1,024 positions, six rounds, 256 evidence tokens and 2,288 span actions produced finite gradients for all 175 parameter tensors. Peak tensor allocation was 1,025.2 MiB before optimizer state. A separate full CPU step-zero runtime round trip preserved weights, EMA, cursor and hidden predictions. No optimizer moments, post-update resume, sustained throughput or long-run memory stability have been measured for this version.
- **Boundaries.** Scope and revision checks, durable replay, cache invalidation, pending suppression, proposal rejection and empty admission have regression coverage. The exact index and log replay scale with visible records. Complex grammar, general entailment, free-form verification and large-library latency remain open. No training corpus, contamination audit, final token ledger or independent benchmark was run here.

**Recommendation.** Assess free generation separately from support. Before a long run, lock the proposed data and equal-token comparisons, measure fresh held-out search with and without assistance, and profile one authorized optimizer step plus restart on the local machine. Training remains paused.

## Reproduce without updating weights

Use the pinned local tokenizer and dedicated checkpoint paths. Outputs are exclusive. Choose fresh paths for reruns.

```powershell
python -m dev_slm_liquid.v73.export $tok checkpoints/v73/initial.pt
python -m dev_slm_liquid.v73.audit $tok $v70 $v71 $v72 checkpoints/v73/initial.pt runs/audit-new.json
python -m dev_slm_liquid.v73.compare $tok checkpoints/v73/initial.pt reports/bi_liquid_v72_matched.json runs/matched-new.json
python -m pytest -m "not gpu"
python -m pytest -m gpu tests/test_v73.py
```

Set `$v70`, `$v71` and `$v72` to the respective old exports. Skip the export command when the v7.3 file already exists. The audit and matched control require CUDA.
