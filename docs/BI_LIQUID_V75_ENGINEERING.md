# Bi-Liquid BACA v7.5 — 100M pre-training assessment

[Issue #146](https://github.com/Renso0905/dev-slm/issues/146) · [Changes since v7.4](BI_LIQUID_V74_ENGINEERING.md) · [Frozen diagnostics](../reports/bi_liquid_v75_audit.json) · [Text-only comparison](../reports/bi_liquid_v75_matched.json) · [Regression tests](../tests/test_v75.py)

**Candidate for review at step zero.** The new export uses schema `baca-v7.5.0`, seed 7101 and exactly 100,000,000 unique trainable entries. It has the same tensor values and parameter ledger as the v7.4 scratch start. It changes the execution and training policies, evidence handling and diagnostics. No corpus fitting, pretrained weights, entailment labels or sealed evaluation were used. Earlier code and exports remain separate. The audit compared all six v7 checkpoint digests before and after its checks.

The four 1,024-wide recurrent blocks, 16 working slots, tied 8,192-token table, gated refiners, local recurrence, causal matcher, role and span machinery, depth attention, cooperative features, conditional adapter and liquid feedback remain. The revised [forward path](../dev_slm_liquid/v75/model.py) uses v7.5 evidence, search and memory implementations. The v7.4 decoder and neural feature modules are intentionally shared as source code. No earlier checkpoint is needed to construct or restore v7.5.

## Ten changes and what the checks establish

| # | Change | Evidence and limits |
|---|---|---|
| 1 | [Competing-path verification](../dev_slm_liquid/v75/path.py) | An authorized catalog can veto a proposed answer when other viable endpoints exist. Only admitted evidence can supply the answer. Conflicting blue and green continuations produced clarification at 12, 16, 20 and 256 tokens and with a crowded-out 245-token record. Distinct predicate segmentations are checked too. A true dead end can still be discarded. |
| 2 | [Predicate meaning](../dev_slm_liquid/v75/semantics.py) | “Ada is in Rome” supports a location query and no longer certifies residence. “Ada lives in Rome” supports residence. A passive “Who is liked by Ada?” works. The clause grammar remains limited. “Which control does the press use?” still abstains on the structured fixture. Strict grounding requires `Options(grounded=True)`. |
| 3 | [Continuation credit](../dev_slm_liquid/v75/search.py) | The auxiliary loss requires a complete observed continuation span at the cut, a query-compatible sequence of relations and a unique endpoint. Credit stays inside the fetched, feasible candidate pool. On the garage distractor the score derivative moved from −0.30762 in the earlier probe to +0.01273, which penalizes the distractor. Both useful links still receive negative derivatives. Reverse paths, altered predicates, hidden alternatives and later token matches are tested. The language loss still applies when no contrast is available. Use `retrieval_grad=False` for an auxiliary-off comparison. |
| 4 | [Matched budgets](../dev_slm_liquid/v75/curriculum.py) | All four arms use 16,384 input positions per default update, with equal widths and cuts. The 512-position, one-masked-position fixture scored 16,352 targets per update. Differences in either ledger stop the trainer. Adjacent relation pairs survive rotation. The 100-window mix repeats exactly over 25 updates of 32 windows. Resume checks compare source, schedule and arm identity. |
| 5 | [Neural and symbolic controls](../dev_slm_liquid/v75/audit.py) | Separate proposed actions, support verdicts, strict acceptance, fetches and admissions. Disable traversal while retaining soft binding, remove path copying, withhold records, freeze the query or silence linear outputs temporarily. The session exposes proposed tokens even if the strict answer is withheld. Only use final answer IDs for display. |
| 6 | [Timed liquid checks](../dev_slm_liquid/v75/audit.py) | Probe the original property key in the neural matrix at gaps 0, 1, 4 and 16, with and without key protection. Report cosine, norm ratio and drift independently of decoded color. The protected read retains about 19.1% of initial magnitude at gap 1 and 0.00070% at gap 16. The decoder still emits blue. This measures an existing decay behavior and leaves the half-lives unchanged. |
| 7 | [Typed revisions](../dev_slm_liquid/v75/journal.py) | Episodic predicates are single-valued by default except the configurable set `likes`, `owns`, `contains`, `supports`. Independent properties cannot confirm one another by swapping values. Declare coupled actions explicitly, for example `Options(coupled=(("red","blue"),))`. One conflicting observation required clarification. A coupled observation confirmed the change, which survived restart. Another session abstained. |
| 8 | [v6.9I arm](../dev_slm_liquid/v75/curriculum.py) | `matched_arms` returns Balanced-mixture, learned, equal-row and equal-start schedules. Equal-start credit is exercised for 1,919 phases followed by 385 unassisted phases. The 2/4/6 depths occur 768 times each. Two writes from one start and one from another receive ¼, ¼ and ½. This is the visible-key matcher policy. It does not establish robustness on books. |
| 9 | [Bounded replay](../dev_slm_liquid/v75/memory.py) and scoped index reuse | At most 64 eligible recent events by default, with preference for explicitly mentioned subjects. Each remains individually subject to the record budget. Reuse detached keys only on a matching authorized snapshot, model, dtype and device. Reserve up to four candidate slots for exact visible addresses within the 32-candidate fetch. The 8-record, 256-token pack cap remains. Older records remain searchable. |
| 10 | [Optimizer and restart checks](../dev_slm_liquid/v75/stability.py) | Independent synthetic model, seed 75119. Exercise Muon, AdamW, boosted matcher, clipping, EMA, RNG, candidate trace, restored optimizer state, activation checkpointing and temporary checkpoint cleanup. The script accepts a tokenizer and report destination, with no path to a candidate model. |

## What worked and what remains open

* In the 67-record press experiment the relevant rule was absent from the first fetch and present in the second for both installations. Amber produced blue and silver produced green. Reordering kept the answers. Freezing the query prevented discovery. Disabling the lexical bonus prevented admission. Disabling copying lost the answer. Silencing 130 linear outputs still solved these examples along different retrieval trajectories. These are useful controls for the future trained model.
* On the separate 384-prompt development panel the untrained model correctly predicted zero first tokens and completed zero of 12 strict groups. No conclusion about learned language, general reasoning or 7B parity follows from this baseline.
* With 4,096 synthetic records the first CPU forward took 8.41 s and two warm requests took 0.80 and 0.89 s on this workstation under concurrent load. All four library sizes produced the one blue record among red distractors. Cold indexing and journal resolution still scale with the authorized library. The replay cap is a recency trade-off. This is one exact-address query at each size.
* The full RTX 3080 BF16 backward check covered 1,024 live positions, 256 evidence tokens, six rounds and 2,288 span actions. All 186 parameter tensors received finite nonzero gradients. Peak allocation of 1,134.7 MiB excludes optimizer state.

## Restart and hardware boundary

The [first development run](../reports/bi_liquid_v75_stability.json) matched the next IDs, evidence candidates and loss, with bit differences in parameters and EMA. The [deterministic repeat](../reports/bi_liquid_v75_deterministic.json) reproduced the next IDs, fetches, admissions, loss, updated parameters and EMA exactly. It used deterministic PyTorch algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Enable the same settings for exact comparisons. Generic callers still choose their own kernel policy.

The repeat ran 10 warm-up microsteps, 100 timed microsteps including three full 16,384-position updates, a save/replay check and 100 sustained **512-position** updates using independently generated tokens and a synthetic 96-record book. Peak allocated memory was 2,756.9 MiB, peak reserved memory was 2,896 MiB and minimum sampled free board memory after updates was 6,087 MiB. The after-update samples cannot measure every transient board allocation. These were stress checks on a separate random model. They do not establish throughput for 100 full-budget updates or a realistic corpus.

## Reproduction

Use the local development environment. Set the tokenizer and previous checkpoint variables to their existing files. New files are opened exclusively. Run the export command only for a fresh checkpoint destination. The stability command creates only a disposable synthetic model and its temporary runtime file. The other checks do not step an optimizer.

```powershell
python -m dev_slm_liquid.v75.export $tok checkpoints/v75/initial.pt
python -m dev_slm_liquid.v75.audit $tok $v70 $v71 $v72 $v73 $v74 checkpoints/v75/initial.pt runs/v75-check.json
python -m dev_slm_liquid.v75.compare $tok checkpoints/v75/initial.pt reports/bi_liquid_v72_matched.json runs/v75-panel.json
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python -m dev_slm_liquid.v75.stability $tok runs/v75-restart.json
python -m pytest -m "not gpu"
python -m pytest -m gpu tests/test_v75.py
```

For a future development pilot, call `matched_arms` with already approved and filtered sources, an alternate cue alphabet and paired relation rows. Feed the chosen stream to `Trainer.developmental_batch`. Supply a disjoint development panel for scheduled readiness checks. The caller is responsible for validating corpus provenance, leakage filters, family splits and the semantic pairing of games. No data approval or pilot is implied by this report. A fair comparison should measure derived answers absent from source spans, unseen relations, missing evidence, conflicting facts and timed retention with memory and copying removed independently. A 7B comparison remains open.
