# Project status

Last updated 2026-12-16 through M16-D (#34). This page summarizes progress against [REQUIREMENTS.md](REQUIREMENTS.md) and the [blueprint](SLM_BLUEPRINT.md). Update it with every milestone.

## In brief

- **No entailment rung is mastered.** The best recipe averages 39.8% on Mode B across five seeds. Chance is 15.7% and each rung needs 80%.
- **The blueprint's core comparisons are unanswered.** No completed run shows that recursion (M1) beats a dense model (M0), or that episodic memory (M2) beats recursion alone. No dense baseline exists at 10M, the size every result since Stage 2 uses.
- **The 10M candidates share a parent.** Matched continuations use 512 updates (1.57M scored tokens) from the Stage 2 checkpoint. M15, M16-B and M16-D are frozen diagnostics.
- **Keep M12 as the reference.** [M14 through M16-C](M14_M16C.md) found a grouping shortcut and improved isolated copying. [M16-D](M16D.md) shows a large benefit from externally selecting a relevant fact. The unaided reader completed zero of 256 ordinary alias swaps.

## Current best

| | Value |
|---|---|
| Recipe | Stage 2 checkpoint + 512-step corrected `cue_diverse_bound` curriculum, trained with the additive M12 read branch, branch removed at inference ([M12](M12.md), [M13](M13.md)) |
| Reference checkpoint | `runs/m12_1701/additive-inference`, SHA-256 `a77b92d68d54ed757c9cf74678f802f31ce7c7d604706736644c906955647d8a`, 9,868,292 inference parameters |
| Mode B, seed 1701 | 588/1,452 (40.50%), isolated 48 chains 556/1,332 (41.74%) |
| Mode B, 5-seed mean | 578.4 (39.8%), versus 530.6 (36.5%) for the matched baseline without the branch |
| Validation loss | 1.6166 nats per token (memory off) |

The seed 1701 checkpoint was chosen partly on the benchmark. The five-seed mean is the better estimate. Seed 1702 scored higher (597) but is not the reference, because selecting the maximum would add more benchmark selection.

### Per rung, seed 1701, against chance

Chance is the reciprocal of the array size. Rung mastery in `entailment-lab` requires 80% of a rung's items to meet their own mastery criterion.

| Rung | Options | Trials | Chance | Correct | Accuracy |
|---|---:|---:|---:|---:|---:|
| Level 1 mutual | 4 | 114 | 25.0% | 75 | 65.8% |
| Level 2 mutual | 6 | 222 | 16.7% | 134 | 60.4% |
| Level 3 mutual | 8 | 366 | 12.5% | 170 | 46.4% |
| Level 1 combinatorial | 4 | 114 | 25.0% | 42 | 36.8% |
| Level 2 combinatorial | 6 | 222 | 16.7% | 65 | 29.3% |
| Level 3 combinatorial | 8 | 414 | 12.5% | 102 | 24.6% |
| **All** | | **1,452** | **15.7%** (228.5) | **588** | **40.5%** |

The isolated 48-chain subset has a chance level of 15.9% (211.5 of 1,332). Combinatorial trials split into 654 two-hop and 96 three-hop.

## Reading earlier results

Earlier documents report Mode B without a chance level. Two corrections apply when reading them.

1. **Scores before M9 sit close to chance.** Stage 2 scored 286 (19.7%), about 58 answers above chance. The Stage 3 continuations scored 263 and 264, M8 scored 268 and 278, and the M4–M7 readers scored 259–286.
2. **Training-seed variation is larger than most reported differences.** M13 measured a baseline spread of 11.9 answers (sd) across five seeds. Retraining the same seed moved results by about 3. The paired chain bootstrap used before M13 covers chain variation only. Single-seed differences under about 25 answers (Stage 3, M4–M8, the M11 sweep, M12's cooperative vs additive gap) are not established.

| Milestone | Mode B /1,452 | Above chance (228.5) | Seeds | Finding that holds up |
|---|---:|---:|---:|---|
| Stage 2 reference | 286 | +58 | 1 | Base model for everything below |
| Stage 3, M4–M8 | 259–286 | +30 to +58 | 1 | No difference established |
| M9 intact links | 364 | +136 | 1 | Likely real (+78 vs Stage 2), not replicated |
| M10b diverse cues | 3-seed mean 543 | +315 | 3 | Mostly an answer-format gain; the scrambled control gained as much |
| Corrected M10b (`p0`) | 5-seed mean 530.6 | +302 | 5 | Current baseline |
| M12 additive, removed | 5-seed mean 578.4 | +350 | 5 | +47.8 over `p0` (sd 8.0), every seed positive |

## Stage gates

| Stage | Gate in [REQUIREMENTS.md](REQUIREMENTS.md) | Status | Evidence |
|---|---|---|---|
| 0 | Scaffold, tier configs, exact parameter counts | **Met** | `tests/test_config.py`, CI |
| 1 | Tokenizer invariance, 53-chain filter, dry-run scorecard | **Met**, then changed | Tokenizer tests pass. All current models use V = 8,192 (#14), not the blueprint's 4,096 |
| 2 | M1-2M beats M0-2M on 2–3 hop entailment | **Not shown** | No hop-level comparison was reported. Overall scores differ by about one point, near chance (see below). Never written up in `reports/` |
| 3 | M2-2M beats M1-2M on no-premises recall and entailment | **Untested with current code** | The only M2-2M run predates the M2 query/dropout fix (#12) and scored below M1 |
| 4 | 2M → 5M → 10M scorecard, M3 upgrades | **Partial** | M3-10M-V8K trained. M0-10M never trained, M2-10M stopped at 210M of 500M tokens, 5M never trained, no scaling scorecard |

### The 2M ablation (local runs, 13 Dec, not in `reports/`)

All three runs used 500M tokens, the 4,096 tokenizer and the quick evaluation protocol with four shots and no premises. The scores come from `runs/m*_2m_500m/eval_full.json`. The quick protocol uses a subset of trials, so its chance level may differ slightly from 15.7%.

| Model | Params | GPU hours | Val loss | Entailment, zero-shot | Entailment, teach-LoRA |
|---|---:|---:|---:|---:|---:|
| M0 dense | 1.97M | 0.85 | **1.982** | 14.0% | 14.5% |
| M1 recursive, R = 8 | 1.93M | 1.33 | 1.991 | 15.1% | 15.9% |
| M2 + memory, R = 8 | 2.00M | 1.46 | 1.992 | 10.1% | 11.2% |

The dense model had the lowest loss. All entailment scores are at or below chance. Zero-shot, no model passed a rung on any of the five suites. With teach-LoRA, each passed one of six VP-MTS rungs and nothing else. Neither recursion nor memory showed a benefit at this scale and budget.

## Known gaps

1. **No dense baseline at 10M.** Results since Stage 2 cannot separate the architecture from training and data.
2. **Architecture is tested by bolting modules onto a trained model.** Modules added this way start cold at a learning rate of 6e-5. M10-WM barely moved, the M11 branches tied the baseline and the M12 branch hurt while active. The M13 gain comes from training with a branch that is then removed: an effect on training, not a new architecture.
3. **Earlier benchmark exposure.** Thirteen rounds used the same 1,452 trials. M14–M16-C used 27 development chains and left the other 26 closed. Earlier selection had already used them.
4. **The purity invariant needs a precise wording.** Corpus preparation (`procedural_qa`, including two-hop chaining and opposites) and M8–M13 (`procedural_relations`, `cue_contrast`, `cue_diverse`) add generated text with inverse statements, path endpoints and question–answer completions. No benchmark items enter training, and leakage filters apply. The project's claim is now relational behaviour from next-token prediction on a designed curriculum, not on developmental English alone. Invariant 3 does not yet say this, and the curriculum enters as a continuation rather than in pretraining for every arm.
5. **Incomplete suite coverage.** M14–M16-C included small transfer samples. Full five-suite results still exist only for the 2M runs.
6. **Unplanned scope.** [M6_M7](M6_M7.md) and [M10](M10.md) refer to a 60M model and scaling gates that appear in neither the requirements nor the blueprint.
7. **Documentation drift.** [ARCHITECTURE.md](ARCHITECTURE.md) and the blueprint still describe V = 4,096. ARCHITECTURE gives entry LoRA rank 1, while the blueprint specifies 8 / 12 / 16. Fifteen milestone documents must be read in order to find the current reference; this page replaces that step.

## Proposed next steps

The next proposed frozen experiment is [M16-E](M16D.md#where-the-result-stops). Test whether internal memory scores can improve evidence use on fresh examples before committing another training run. The longer-term comparisons below remain open.

1. **Preserve the development split.** Continue to reserve the 26 confirmation chains. The [development scorecard](../reports/m14_m16c_development.json) identifies the exact split used for the 10M experiments.
2. **Rerun the matched pretraining ablation with current code.** Train M0, M1 and M2 at 2M on the 8,192 tokenizer with three seeds, equal token budgets, and the corrected curriculum mixed into pretraining for every arm. This takes about 4 GPU hours per seed for the three arms. Then repeat at 10M, with M0-10M first.
3. **State the curriculum policy** in invariant 3, with the human's approval.
4. **Score all five suites on every milestone,** at least as a regression check.
5. **Return to two-hop composition** only after step 2, training new components from initialization or with the matched baseline.
6. **Fix the documentation drift** listed above and decide whether 60M is in scope.
