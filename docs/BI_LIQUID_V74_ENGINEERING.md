# Bi-Liquid BACA v7.4 at step zero

[Issue #144](https://github.com/Renso0905/dev-slm/issues/144) · [Checkpoint diagnostics](../reports/bi_liquid_v74_audit.json) · [Matched control](../reports/bi_liquid_v74_matched.json) · [Regression tests](../tests/test_v74.py)

**Ready for architecture assessment.** The standalone `baca-v7.4.0` export has 100,000,000 unique trainable entries, seed 7101 and zero optimizer updates. It matches fresh construction exactly. No pretrained weights, corpus fitting, task-specific entailment supervision or sealed evaluation entered this build. The audit verified the SHA-256 values of all five exports before and after the probes. The four earlier implementations and their results remain separate.

## What changed for a user

The default [generation session](../dev_slm_liquid/v74/session.py) read a scoped installation record and two procedures. “press cartridge control” returned blue for the amber cartridge. Updating only the installation to silver changed the generated answer to green. Both outputs matched the supported source spans. On the same records v7.3 and v7.4 with path copying disabled both repeated the separator eight times. With strict grounding, “Which control does the press use?” still abstained. The test exercises a structured query and a short path. The grammar and search policies contribute directly to this outcome.

## Fifteen changes and how to inspect them

| # | Capability | Implementation, controls and verification |
|---|---|---|
| 1 | Path-guided output | [Decoder](../dev_slm_liquid/v74/decoder.py) mixes a learned query/endpoint gate into the single-token or whole-span distribution. Only supported, admitted endpoints are eligible. A previously read endpoint can reenter the bounded decoder pack. Compare `path_copy=False`, the actual reply and the independent support verdict |
| 2 | Persistent scoped neural state | [Memory](../dev_slm_liquid/v74/memory.py) retains per-subject matrices, 64-channel state, traces, recent keys and cue clusters between turns. Chronological appends advance once. Replacements, reordered history or a scope, context, options or model mismatch rebuild the view. Compare `persistent=False` for the v7.3 pack-local path |
| 3 | Neural relational binding | [Path](../dev_slm_liquid/v74/path.py) reads a soft distribution over forward and reverse role features plus a null option alongside discrete traversal. It affects predictions even without an anchored proof. `neural_binding=False` disables soft binding and learned edge priorities. Deterministic support checks remain |
| 4 | Multi-action revision | The [journal](../dev_slm_liquid/v74/journal.py) recognizes closed, unambiguous permutations of pending outcomes within a single subject and context. Two- and three-action cycles, unrelated subjects, isolated conflicts and the `complementary=False` control have tests. This assumes one current outcome per action and may misinterpret coincidental swaps |
| 5 | Trainable retrieval | [Search](../dev_slm_liquid/v74/search.py) adds late token interaction through shared learned projections, a contextual query, a reduced optional lexical prior and training exploration. The auxiliary loss contrasts each observed continuation match or one-link bridge with nonmatching feasible candidates. It gives both links credit even when only one fits. Toggle `late_interaction`, `lexical` and `retrieval_grad` separately |
| 6 | Developmental training integration | [Development](../dev_slm_liquid/v74/curriculum.py) and [Trainer](../dev_slm_liquid/v74/train.py) assemble the batch, remap paired cues, vary depth, withdraw assistance, schedule learning rates, evaluate readiness and normalize shifted-target losses. The boosted matcher gets a real optimizer group. See the runtime section below |
| 7 | Multiple paths and backtracking | Retain up to eight competing branches by default. Reconsider earlier choices as records arrive and abandon dead ends. A tied first edge deliberately goes wrong in the test. The wider search recovers, while `branches=1` fails. `directions=("forward","reverse")` enables explicitly mixed traversal. Open-ended planning and automatic mixed-direction inference remain unproven |
| 8 | Historical depth attention | [Features](../dev_slm_liquid/v74/features.py) queries earlier outputs and the input anchor at the same position, preserving causality. Disable with `depth=False`. Maximum probability change on the compact chain was 0.02603 |
| 9 | Liquid influence on search and relations | A mention of a known subject can steer the first search. Later liquid reads also steer subsequent search and relation queries. Disabling `liquid_search` and `liquid_relation` changed probabilities by 0.000416 and 0.000131 respectively |
| 10 | Cooperative features | Thirty-two gated pairs of bounded features contribute a learned residual every round. Disabling `cooperation` changed probabilities by 0.00477 |
| 11 | Context-conditioned adaptation | A rank-32 weight delta conditions on the token state and its change from the anchor. The gate is bounded and no parameter changes during a request. Disabling `adapter` changed probabilities by 0.02541 |
| 12 | External predicate families | Publish semantic records such as `adores|family|likes` in the reserved `lexicon` namespace. The authorized snapshot resolves aliases before traversal. Dictionary rows stay outside answer pages. Ambiguous definitions and cycles fail closed. Tests cover direction, access and `families=False` |
| 13 | Streaming cue preview | [Stream](../dev_slm_liquid/v74/session.py) buffers fragments, previews the visible cue using an isolated view, and publishes only on explicit finish. Cancel discards the buffer. Stale or repeated completion is rejected. The caller supplies the event boundary |
| 14 | Consistent copy eligibility | Both pointer routes exclude control IDs, newline ID 272 and missing record IDs. Contiguous spans remain within a single source version, length 2–12. Tests check normalization and all-invalid inputs. Vocabulary generation remains independent |
| 15 | Retention and interference | [Independent controls](../dev_slm_liquid/v74/retention.py) separate cold restart, unrelated subjects, same-subject properties, revision and session isolation. `protect_keys=False` removes the regularized correction that suppresses writes along up to sixteen recent other property keys |

## Weight allocation

Both language refiners shrink from 1,012 to 884 intermediate channels. This frees 393,216 entries while retaining all four 1,024-wide recurrent blocks and the 16-slot workspace. The [ledger](../dev_slm_liquid/v74/spec.py) reallocates 65,536 to depth attention, 131,072 to cooperative features, 98,304 to adaptation, 65,536 to liquid feedback and 32,768 to emission. The export retains 192 nontrainable synthetic calibration values. Session matrices and dictionary records live outside the parameters. New weights and resized layers make this a separate scratch start. Equality with the v7.3 initial parameters is neither expected nor assumed.

## Step-zero evidence and limits

- **Retrieval.** The two required records were in the first pack and the first greedy action was “open” with 0, 6, 16, 48 and 96 distractors, both normally and with the lexical bonus removed. Turning off token interaction as well succeeded only at 0 and 6. BM25 still generates candidates. Shared embeddings can reward identical tokens at initialization. On a supplementary six-chain check with 48 distractors, the full model produced all six expected endpoints. Removing the bonus produced five, missing the lamp-size chain. No claim of learned semantic retrieval follows.
- **Learning signal.** In the eight-token budget probe both positive records were individually feasible alongside shorter distractors. Only the bridge was packed. All eight derivatives of the auxiliary scores for the two useful records over four rounds were negative. A pool without nonmatching candidates supplies no contrast. Never-fetched records still receive no direct credit. The auxiliary weight is 0.10.
- **Revision and retention.** The hammer returned “on” before and after 24 unrelated additions, requested clarification after one reversal, and returned “off” after a complementary observation and again after a SQLite restart. The lock stayed “on”. Another session abstained. The neural state is cached in memory for the active view. SQLite stores the journal. A restart reconstructs the tensors. The history can exceed eight records. Evidence and decode packs remain capped at eight records and 256 IDs. Cold replay and exact indexing still scale with visible history.
- **Interference.** At equal timestamps the relative drift of the initial property read after seven more properties of the same subject was 2.0392 for v7.3, 1.9647 for unprotected v7.4 and 0.00003195 for protected v7.4. Unrelated subjects changed the original read by less than 0.000001 in this fixture. These ratios measure vector change. Both v7.4 conditions still emitted the correct color. Tests with variable gaps and larger histories are needed to estimate factual retention.
- **Language.** The same 384 unassisted text-only prompts, 192 pairs and 12 complete groups as v7.3 gave zero complete groups. The model has no acquired language skill from this build. The earlier trained controls have different experience. A 7B comparison has not been run.
- **Compute.** A six-round BF16 pass at 1,024 live positions with 256 evidence IDs and 2,288 spans gave finite, nonzero gradients in all 186 parameter tensors on the RTX 3080. Peak allocation was 1,134.7 MiB before optimizer state. A separate step-zero CPU runtime round trip preserved the weights, moving averages, cursor and predictions. Optimizer state after an update, sustained speed, large-library fit and trained generalization are unmeasured.

## Runtime and reproduction

The session API uses adaptive evaluation by default. Use `Options(grounded=True)` to require exact support and withhold mismatching output. The low-level API defaults to four fixed rounds. Pass a session-owned `Memory()` to successive low-level calls under `torch.no_grad()` for persistence. With the library API the active view is retained automatically. Eligibility for raw Book objects belongs to the caller.

The developmental stream consumes approved, filtered equal-length Window blocks. Its 100-window mix uses 25 language, 10 naming, 20 relations, 20 books, 10 manuals, 8 revisions, 5 analogy and 2 forward-replay windows. The historical balanced control uses 16 language and 16 relation windows. Match positions across experimental arms. The first 16 relation windows form eight adjacent opposite pairs. Provide their cue IDs and a disjoint alternate alphabet. Pass a separate held-out readiness panel at the marked phases. The 2,304-phase schedule includes 768 of each depth, optional early remapping, temporary equal-row reads, and a fading lexical bonus. The v6.9I per-start policy remains an independent option. The caller controls source identity, external leakage screening, corpus approval and token budgets. No dataset or training run is bundled.

Run with the pinned development tokenizer. Set the earlier export variables to their local paths. Export and audit outputs require fresh filenames.

```powershell
python -m dev_slm_liquid.v74.export $tok checkpoints/v74/initial.pt
python -m dev_slm_liquid.v74.audit $tok $v70 $v71 $v72 $v73 checkpoints/v74/initial.pt runs/recheck.json
python -m dev_slm_liquid.v74.compare $tok checkpoints/v74/initial.pt reports/bi_liquid_v72_matched.json runs/recheck-text.json
python -m pytest -m "not gpu"
python -m pytest -m gpu tests/test_v74.py
```

Skip export if the checkpoint already exists. These commands take no v7.4 optimizer step. The comparison and full audit require CUDA.
