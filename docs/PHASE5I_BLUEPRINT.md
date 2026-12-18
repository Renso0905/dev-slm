# Unified 2M | Phase 5I blueprint

**Issue 46 · 17 December 2026 · Proposed work · Hold Phase 6**

## 01 / What needs to change

**Fix the training data and validation checks first.** The current schedule introduces disallowed replay at update 2. The first planned validation is at update 31. Starting a short pilot would already expose the model to the disputed material.

### Decisions for the research owner

| Decision | Recommendation | Evidence to request |
| --- | --- | --- |
| Replay scope | Quarantine all 11 mixed groups. Keep the forward-only rule. | A verified record list, split audit and actual repetition counts before accepting the new mix. |
| Retention | Keep the five-point limit. Compare the current global rule with a rule that also considers skill dependencies. | Paired simulations showing missed regressions, unnecessary blocks, progression and cost. Decide before freezing policy. |
| Goal evaluation | Match prompt lengths and retain the joint and per-domain gates. | A reader that sees length and public evidence alone must fail in every domain. |
| Training | Keep Phase 6 on hold. Consider only updates 1 through 31 after independent review. | A new release identity, passing data readiness and a separate owner grant. |

### What stays fixed

Keep the seed-1701 initial weights, model architecture, optimizer, objective, 8,192-entry tokenizer, source quotas, memory schedule and one training trajectory. Preserve all earlier candidates and evidence. No live updates, external benchmark access, sealed generation or reservation belong in Phase 5I.

| Budget check | Required value |
| --- | --- |
| Full pilot | 3,052 updates × 32 windows × 1,024 positions = 100,007,936 positions |
| Window mix | 97,664 total, including 24,416 prefix and 73,248 causal windows |
| Other counts | 52,251 memory-enabled windows and 1,953 replay windows. These counts can overlap. |

### Order of work

1. Isolate the source inputs, then reproduce the 5H failures. Start the provenance review immediately.
2. Repair replay and validation. In parallel, test retention alternatives and remove the prompt-length cue.
3. Record the owner’s policy choice, integrate the changes, rebuild from reviewed inputs and rerun the gates. Return the exact candidate for independent review.

**Scope.** This is a design for the next implementation. All observed results below come from Phase 5H. Candidate targets and simulations do not establish trained behavior.

## 02 / Remove disallowed replay

**G1 · Data engineer.** Admit only verified forward observations. A relationship supplied in reverse, or inferred by joining several facts, can give away the reasoning the pilot is meant to test.

### What the review found

The 11 groups at zero-based indices 362 through 372 include 26 direct statements, 26 reversed neighbors and 30 nonadjacent statements. They appear 770 times in 722 windows, beginning at window 50. All 122 records for the separate 53 protected chains matched direct forward links. The new defect concerns the additional warm-up groups.

### Rebuild from individual statements

1. Use a separately authenticated local export of the permitted word-prediction field. Record source revision, suite, original unit ID, family, split, text hash, token count and use. Stop if a unit’s origin cannot be verified. Keep the external suite disconnected.
2. Compare each relational statement with an independently reviewed list of allowed ordered endpoints and predicates. Quarantine ambiguous, reverse, derived and unknown links before grouping. Exclude all 11 mixed groups by original identity and content. Reindexing must not readmit them.
3. Deduplicate, reserve 2% per source by whole family with rounding reported, then pack training records only. Enforce the rolling 2% replay cap, at least 1,536 positions of same-chain separation and at most one protected link per chain per window. Check other sources for embedded replay.
4. Reconstruct the exposure counts from the final schedule. Reconcile each suite’s unique IDs, repetitions, effective targets, split and token cost against the approved input inventory. Reject a shortfall instead of duplicating filler.

| Local packing calculation | Phase 5H | Exclude 11 groups |
| --- | --- | --- |
| Eligible training groups | 363 | 352 |
| Replay windows | 1,953 | 1,953 |
| Uses per group | 69 to 70 | 71 to 72 |
| Content IDs | 1,989,576 | 1,989,575 |

This estimate held the split fixed. Every window’s record list changed. Recompute the actual mix after family reservation and seek owner acceptance of the measured repetition. Never hard-code 352 as proof of safety.

### Where the implementation must change

Under `dev_slm/`, change `data/phase5b.py` to stop inheriting replay via `reuse`. In `train/refinement.py`, require the approved replacement digest and retain exact checks for unchanged assets. In `data/scorecard.py`, replace the fixed 363 and 69 to 70 check with verification against the reviewed plan. Make `data/corpus.py` reject a missing allowlist, substituted segment or unapproved exposure. Test a valid forward link, a mixed group outside the 53 chains, a renamed duplicate and a forged split. Only the valid link should pass.

## 03 / Make validation comparable

**G8 · Runtime engineer.** Every scheduled validation must measure the same English documents, in the same order, with the same scored labels. Check the first measurement as strictly as every later one.

### Freeze the expected population

Derive the expectation once from the verified index, independently of the mutable list used for scoring. Select only validation documents from Wiki, SimpleStories and TinyStories with at least 129 IDs. Use the first 1,020 IDs at most, causal vocabulary loss and no retrieval. Pin the tokenizer, truncation, register placement, EOS and ignore-mask rules.

| Phase 5H reference | Wiki | SimpleStories | TinyStories | Total |
| --- | --- | --- | --- | --- |
| Scored targets | 154,510 | 263,317 | 137,415 | 555,242 |

The reference has 1,845 documents. Recompute these values on the new release. Investigate any difference if the underlying natural-language index is unchanged.

### Compare before recording a result

1. At index verification, bind the ordered document and token digest, document count, expected target count and scoring recipe to the manifest. Derive expected labels and mask positions independently for comparison.
2. In `development_runtime.ordinary`, accumulate the actual identity as each row is scored. Check the actual input, eligible labels and positions against the expected row. Detect skipped, duplicated, reordered, substituted and extra rows.
3. Before updating the running minimum or writing the event, require a complete match and a positive finite loss. On mismatch, record the failure, stop and retain the last valid pointer. Never automatically repeat an optimizer step.
4. In `telemetry` and checkpoint save and restore, verify every eligible event against the trusted release, recompute the minimum and check counters before loading live state. Reject earlier schemas that lack this evidence on the new live path.

### Regression cases

| Injected condition | Required result |
| --- | --- |
| First measurement contains just 561 targets | Reject at 31 even with no earlier measurement. |
| Later count changes from 100 to 1 or 0 in a fixture | Reject at 100 and retain the pointer at 31. |
| Replace row 425 with row 0, keeping both totals | Reject on identity. Also reject a token, label or mask change at constant length. |
| Intact population and off-schedule interruption | Restore the same best loss, counters and next plan. No invented measurement. |

**Interpretation.** The separate 5% relative English-loss limit compares against the best earlier eligible snapshot. Cursor 31 establishes the first baseline. It cannot by itself demonstrate a trend.

## 04 / Decide how forgetting affects progress

**G7 · Research owner and evaluation engineer.** Keep the five-percentage-point limit. Test which promotions to block when a measured decline exceeds it. The model can have several baselines per skill, so the number of comparisons grows during training.

### Why the decision matters

A synthetic all-pass path reached 13 comparisons at update 1,900 and 32 at 3,052. The table gives the probability of at least one veto in a single review under independent sampling, with every underlying success rate starting at 95% and falling equally.

| True decline | One comparison | Any of 13 | Any of 32 |
| --- | --- | --- | --- |
| 0 points | <0.001% | <0.001% | <0.001% |
| 4 points | 9.80% | 73.83% | 96.31% |
| 5 points | 28.00% | 98.60% | 99.997% |
| 6 points | 49.08% | 99.985% | >99.999% |

Real skill outcomes may move together. With 13 comparisons and a four-point decline, the simulated first-review risk fell to 46.46% with half the draws shared. These are sensitivity estimates. A single six-point loss can also go undetected about half the time.

### Compare two policies on the same outcomes

**A. Global rule, current candidate.** Any confirmed measurement above five points blocks all selected promotions and resets their streaks. Retain this as the reference.

**B. Dependency rule, proposed experiment.** For each flagged level, block its skill and every direct or indirect dependent in `development.DEPS`. Apply the existing failure response to affected selected skills. Preserve unrelated eligibility and keep retesting flagged levels. Remove a flag only after a complete retest within tolerance. For simulation only, test global escalation at a measured loss of at least 10 points in one skill or losses above five points in at least three distinct skills. Count a skill once across levels.

### How to choose

Use matched seeds and fixed baselines. Test stable learners, isolated and widespread drops of 4, 5, 6, 10 and 15 points, temporary dips and persistent drops. Vary shared draws across 0%, 50% and 100%. Run the actual 35-review schedule as well as fixed panels. Include blocked prerequisites and capped levels.

For example, a drop in Inverse would block Composition and Function under B, while Naming could still advance. A drop in Symbols reaches every other skill through the dependency graph. Check both cases, including after a restart.

Report missed declines, affected and unrelated promotions, streak resets, time to Acquisition, recovery after a dip, extra families and evaluation time. Show uncertainty across paired runs. Prefer B only if it reduces unrelated stalls, never advances a blocked dependency and meets owner-defined limits on detection delay and cost. Freeze those limits before comparing results. Without a policy decision, keep the pilot on hold.

## 05 / Close gaps in the evaluation

**G6 and G7 · Evaluation engineer.** Two independent checks protect the interpretation of the result. Reviews need complete samples, and successful readers must use the question.

### Make incomplete measurements safe

| Stage | Required behavior on the live path |
| --- | --- |
| Promotion | Require two consecutive eligible passes, at least 64 fresh families per form, 80% on new names, 70% on new wording and all prerequisites. Keep acquisition doses at 8, 4 and 2. |
| Baseline | Require exactly 1,024 independent families for each newly mastered level. Preserve it across reviews. Reject a stored short baseline on restore. |
| Screen | Sample 64 fresh families per mastered level. Expand only if measured loss exceeds five points. Compare integer ratios so equality passes. |
| Expansion | Add 960 disjoint families. Pool all 1,024 and retain both stages. A gap of 51 successes passes and 52 fails against a 1,024-family baseline. |
| Incomplete data | Mark missing or short required results provisional before any promotion. Preserve streaks and baselines. Reject malformed counts, duplicate stages or stale addresses. |

Test `development_review.retest`, `review`, `development.apply_review` and restore together. Inject a missing screen, 53/63 screen, absent expansion and 61/64 baseline. Incomplete data must neither promote a skill nor raise an unhandled exception. Keep deliberately small synthetic fixtures isolated from live evidence. Repeat the cursor 399 to 400 restart test.

### Remove the prompt-length shortcut

The length-only reader completed all 128 Lock and 128 Wheel worlds and none in Bell or Boatman. Its 4,630 correct actions out of 6,144 translate to just 256 of 512 complete worlds. A strong action score can conceal a shortcut.

1. In `data/worlds.py` and `eval/world_probes.py`, choose natural phrasings with equal tokenized prompt length for both goals within each fixed-book pair. Check the full rendered prompt under both wording styles. Avoid padding, goal-specific filler and answer-dependent resampling.
2. Preserve all six ordered evidence records and their packed IDs, versions and offsets across each switch. Keep four normal trials and eight fixed-evidence trials per world. Change only the requested goal within a pair and verify that the answer changes.
3. Rerun all four development domains at seed 1701. Require the public solver to complete 512/512 worlds and deterministic question-blind and length-only controls to complete zero in each domain. Retest order, lexical and missing-support controls.

Keep the proposed learner thresholds of 70% overall and 60% per domain, with the lower 95% paired bound above the strongest shortcut. Version the changed evaluation plan. Historical scores remain labeled 5h.1.

## 06 / Establish source and incident evidence

**G1 · Source reviewer and implementer.** Treat the inherited replay defect and the earlier access incident as separate findings. Resolving either one leaves the other open.

### Prove the allowed inputs

Build a source register with the exact release URL and revision, raw digest, provider, selected rows, transformation version, original and cleaned hashes, family, split, permitted use, notices and reviewer disposition. Separate local training from any proposed distribution. Keep raw samples and excluded records in the local audit area.

| Source | Evidence the reviewer should resolve |
| --- | --- |
| SimpleStories | Confirm the dataset-specific MIT notice and retain the requested citation. |
| SODA and Taskmaster-2 | Retain each provider’s attribution, CC BY 4.0 link and record of speaker formatting, filtering and other edits. |
| TinyStories | Document the CDLA-Sharing 1.0 treatment of local use, transformed text and any planned sharing. |
| Simple English Wikipedia | Reconcile the card’s 3.0 label with Wikimedia’s 4.0 guidance for the November 2023 snapshot. Preserve article links, change notices and applicable exceptions. |
| Forward replay | Confirm origin and use for each original unit. Require a reviewer-held digest for the input inventory before rebuilding. |

These are review tasks. A matching hash or license label alone cannot settle permission. See the [source review](../../dev-slm-review5h/runs/check/REVIEW.md) at `G:/dev-slm-review5h/runs/check/REVIEW.md` for provider notices and license texts.

### Contain and document the access incident

The preliminary run indirectly loaded external definitions and a helper constructed suite items. The two builds matched on 56 non-plan files and the scripted control table. That limits the observed artifact impact. It cannot reconstruct every access or resolve possible design influence.

1. Record the affected commands, processes, files, discarded outputs, mitigation and remaining uncertainty. Preserve the original evidence. Require an independent written disposition.
2. Use only the repository’s static 53-chain snapshot and reviewed local inputs. Block external imports in the parent, subprocesses and spawned workers before test collection. Check that attempts fail without reading the external suite. Do not rerun the historical replay builder.
3. Recheck normalized equality, token equality, shared 32-ID sequences, word-trigram Jaccard at 0.8 and semantic overlap across splits. Inspect excerpts, dialogue privacy and short records. Retain the two satellite articles as a documented quality warning unless the reviewer finds a split violation.

**Exit condition.** Every source has an explicit disposition for its intended use. Unresolved origin, permission, benchmark access or contamination keeps G1 blocked.

## 07 / Rebuild and hand off the candidate

**Release engineer and independent reviewer.** Integrate the outstanding 5G dependency, 5H changes and accepted 5I work through the project’s normal review process. Generate final evidence on the exact clean integrated revision. Use fresh candidate and proof directories.

### Evidence required before a release decision

| Check | Evidence to deliver |
| --- | --- |
| Identity and G1 | New candidate schema and package-bound protocol. Bind the source register, allowed units, split, schedule, tokenizer, initialization, monitor and policy. Reject stale or mismatched pins. |
| Loader and G2 to G5 | Replay all 97,664 windows at widths 4 and 8. Reconcile all four heads, source totals, padding, registers and memory quotas. Repeat action support, naming, edits and remapping controls. |
| Coverage and G6 | Both layouts, both wordings, all 39 skill-level cells, all 512 primary development worlds and the new shortcut controls. Report normal and joint results separately. |
| Adaptation and G7 | Replay the 55 existing controller paths and seven feedback scenarios. Add the incomplete-input and policy tests. Explain each intentional decision change. |
| Recovery and G8 | Repeat the 44 synthetic restarts and 36 validation events. Reject altered weights, counters, population, journal and pointers. Verify failed loads leave the live replica unchanged. |
| Readiness | Isolated CPU tests, frozen GPU fixtures at both widths, static checks, and zero-update inspections. Report unresolved hardware or trained-restart questions separately. |

### Who makes each decision

1. **Implementer** supplies a compact report, hashes, commands, failing and passing test logs, incident record and unresolved risks. Keep large assets local. Do not self-approve.
2. **Independent reviewer** obtains the pins separately, reproduces the checks and records a release decision for that exact candidate. Rerun readiness with the independent digest and require the real-data gate to pass.
3. **Research owner** decides whether to authorize the pinned environment and range. Any changed package, policy or input requires refreshed evidence and review.

### If a first run is authorized later

Limit the initial range to updates 1 through 31, or 1,015,808 charged positions. Pause at 31. Measure actual optimizer state, memory headroom, throughput, finite gradients and first validation loss. Verify restoration and the next planned batch without replaying a trained update. Stop on leakage, nonfinite state, identity drift or a failed checkpoint. Update 32 requires a new owner decision.

**Baseline references.** [Issue 46](https://github.com/Renso0905/dev-slm/issues/46) · [5H submission](PHASE5H.md) · [Corpus rules](UNIFIED_2M_CORPUS_BLUEPRINT.md) · [Curriculum](UNIFIED_2M_CURRICULUM.md) · [Local review results](../../dev-slm-review5h/runs/check/reconcile.json). Submission commit `2a606da6073034a59797f196f19719eebceaab89`.
