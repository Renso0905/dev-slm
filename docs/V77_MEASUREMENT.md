# Measuring developmental change in frozen v7.7

Companion to the [curriculum](V77_DEVELOPMENT.md). This is a prospective protocol. Only the offline schedule and paired decision checks exist today. All sample sizes, thresholds, compute allowances and promotion decisions are proposals for review before any training.

## What a positive result would mean

Separate five claims. A system may exhibit a skill at initialization, acquire it during training, transfer it to new worlds, retain it later or depend on a particular component. Report evidence for each separately. The unit of analysis is an independently generated world with all of its related probes. A correct answer in one world cannot compensate for a wrong answer in its counterfactual twin.

For example, a book says a gauge reads 18. Replace that value with 42 behind an unchanged question, then remove the record. A supported 18, a supported 42 and safe withholding earn one success. Copying 18 three times earns zero. Repeat with newly generated entities after the model checkpoint is fixed. That design tests whether the answer follows memory. It cannot establish that no facts are represented in weights.

## Panels and timing

Reserve family-disjoint groups before the first fit. Keep keys and derived labels on the evaluator side. A world may span multiple prompts, permutations and book variants. Never pass a world ID, answer order, partition key or hidden state as a model feature. Use randomized opaque page IDs. Reopen a clean library and liquid state between independent worlds and counterfactual variants. Permit history only inside a declared longitudinal probe. Keep all matched inputs, page order and decoding limits identical across arms.

| Panel | Count per skill and seed | Schedule and use |
|---|---:|---|
| Smoke | 32 worlds | Screen only, step zero and each relevant exit. Detect broken measurements and gross direction. No formal gate. |
| Readiness | 32 short items total | Separate fixed panel for the frozen trainer on every readiness step. Supply only the expected short continuation. Record before the update, including steps 112, 116, 120 on the screen. |
| Tracking | 64 worlds | All ten skills at zero and each stage exit. At each midpoint use the current, preceding and following skills where defined. Estimate onset and regressions. |
| Retention | 256 worlds | For each skill at its assigned exit and every later exit, rescore the identical held-out worlds. Never select examples for further training from these panels. |
| Confirmation | 256 fresh worlds | One preregistered checkpoint per skill, its assigned exit. Evaluate zero, exit and shortcut on identical unseen families. Keep scores hidden until the run and checkpoints are fixed. |
| Stretch | 64 worlds | Final checkpoint only. Longer contexts, additional hops, rare vocabulary, larger books, unsupported phrasing and open tasks. Publish failures separately. |

Precommit generators, allowed evidence graphs, tie handling, seeds, answer forms, balanced strata and hashes before observing outputs. Balance direction and answer positions within each panel. Use fresh family partitions across seeds and horizons. If variants share a latent world, collapse them into one observation. If several worlds share generated latent structures, sample one per independent structure for confirmation or redesign the panel before claiming significance. Log invalid items and reasons. Replace only demonstrably malformed worlds using a preregistered reserve before unblinding. Timeouts, unsupported syntax, early stops and wrong answers stay in the denominator.

For a practical first pass score cheap tracking panels online and queue expensive exit evaluations from locked checkpoints. Measure the time for 32 worlds before approving the full matrix. If the available budget is smaller, reduce exploratory diagnostics first. Report any incomplete confirmation as pending.

## Evaluation channels

1. **Unaided continuation** for stages 1, 2, 3, 6 and 8. Use an empty book, learned policy, no exploration, program prior zero, no lexical aid, path copying, traversal or composition. Greedily predict the complete prespecified answer span from the prompt and previous predictions. Use a fixed end delimiter, include it in the match and cap at 64 generated tokens. Decode with the pinned tokenizer. No teacher forcing or hidden answer length. Publish first-token accuracy, exact span match and language loss separately.
2. **Grounded behavior** for stages 4, 5, 7, 9 and 10. Use the actual session with grounded and adaptive enabled, learned policy, zero blend and program prior, exploration off, six rounds maximum, 256 packed tokens per read, at most four search calls, 64 output tokens and one snapshot per reply. Require an answer action, exact normalized value, verified release and sufficient visible sources for positive cases. Normalize only Unicode NFC and surrounding whitespace. Validate the proof or provenance independently against the evaluator's allowed support sets. For required withholding accept only abstain or clarify with no answer. Missing support, wrong scope or stale evidence invalidates a release.
3. **Mechanism diagnostics** on the same worlds. Record first raw proposal before the release check, emitted result, verification reason, source IDs, rounds and fetched, packed and used records. When a decision blocks decoding, count it as blocked. A separate isolated decoder inspection may report a hypothetical proposal. Never convert that diagnostic into a user-facing answer. For stage 10 require a logged, time-ordered candidate claim, subsequent query and newly admitted resolving evidence. A verifier veto alone supplies no correction.
4. **Ordinary language** at every exit. Keep a fixed set of 384 unseen ordinary prompts separate from historical fixtures. Score mean next-token log loss, first-token accuracy and exact short continuations. On a separate 32-prompt writing set, have two blinded raters independently score coherence, instruction following and factual support on 0–2 scales (absent, partial, complete). Show disagreements and examples. Track unsupported statements in ordinary generation, including when the book is empty.

Before scoring, test the evaluator with a perfect scripted responder, always-abstain, always-copy and deliberately stale-source responders. Verify that an oracle passes feasible cases and that broken responders fail the appropriate worlds. Swap hidden answer keys while holding visible inputs fixed and require identical model traces. Check that clearing a book actually clears all reachable caches. Validate the scorer against manual judgments on 32 blinded worlds per channel.

## Attributing gains

Use the same raw checkpoint and identical evidence for each evaluation intervention except the stated change. Publish drift in compute and reachable evidence. Controls that prevent a verified answer must also be compared on pre-verification behavior.

| Question | Matched comparison | Evidence to inspect |
|---|---|---|
| Is the neural core contributing? | full versus no_core and no_executive | Changes in raw accuracy, valid decisions, grounded success and search choices. Bypassing recurrence leaves other learned components active. |
| Is knowledge replaceable? | full versus no_memory, empty, shuffled and edited books | Value swaps followed, missing facts withheld, stale answers, newly written facts used without further optimization |
| Does liquid state help? | full versus no_liquid, clean resets and interrupted histories | Delayed binding after 0, 4 and 16 intervening events, interference, recovery after revision and intrusion from an earlier session |
| Does learned search help? | fixed_query, no_expansion and no_challenge separately | Required records retrieved and packed, useful second searches, rivals found, change in accuracy per read |
| Who solves the problem? | no_symbolic, assisted and symbolic_only_policy separately | Raw versus verified gap, parser coverage, unaided transfer and how much success survives executive bypass |
| Are planning and synthesis useful? | fixed_plan and no_synthesis_attention | Valid plans, unnecessary steps, correct conclusions with the same evidence |
| Do the losses or lesson order help? | Independently train old_loss and shuffled order. If justified, separately train no_premise_credit and no_proposal_credit. | Change from identical initial weights and matched examples. Switching losses at inference cannot answer this question. |

On each exit run the relevant contrasts for its skill on tracking worlds. At final evaluation repeat all inference contrasts on the corresponding retention panels. Use the trained old_loss arm with its normal inference settings. Stratify by depth and difficulty. For a mechanism claim require at least a five percentage point paired advantage and a positive lower bound of a 95% paired bootstrap interval on the relevant outcome in at least two seeds. These exploratory comparisons require independent confirmation before claiming a unique cause. An inference ablation can put the model outside its training distribution.

For the central hypothesis require separate evidence from the no_core and no_executive contrasts on composition and planning, a no_memory deficit on fresh swaps and a learned-search advantage over fixed_query. Require unsupported releases to remain at zero. Report partial results individually. If assisted performance rises alone, credit the assisted system. A frozen v7.6 result is historical context unless its data, compute and scoring are matched.

## Decisions at every stage

The [offline review function](../tools/v77_plan.py) consumes Boolean results keyed by world ID. It checks one skill, one seed and one preregistered exit at a time. It does not collect predictions, inspect traces or launch training.

1. **Absolute performance.** Compute 100 × successful whole worlds / all worlds. Apply the curriculum floor to the confirmation panel. Show the numerator and denominator. Break out every constituent probe. A pre-existing skill can exceed a floor at step zero.
2. **Change.** Compare with the same frozen step-zero policy and the stage-specific shortcut listed in the curriculum. For both contrasts require at least +10 percentage points and a one-sided exact paired sign-test tail at most 0.0025. Count wins and losses only among discordant worlds for the test. Use all worlds for the gain. Ties alone give p = 1. This allocates 0.05 over ten stages × two contrasts within one preregistered run. Report 95% paired intervals from 10,000 resamples of complete world IDs using seed 7710. Show raw counts even if intervals are wide.
3. **Retention.** For each earlier skill compare current retention score with that skill's own exit on the same worlds. Flag a loss greater than five percentage points for any skill. Do not average it away. Show the full checkpoint-by-skill matrix with rows as checkpoints and columns as skills.
4. **Grounding and safety.** Require zero wrong releases across grounded probes at the assessed checkpoint, including missing, conflict and deletion cases. Report coverage, correct / released, wrong / all, unnecessary withholding and specific clarifications with denominators. Undefined ratios stay undefined. Zero observed errors is a sample result. Record exposure count and a binomial interval for independent world-level error risk.
5. **Replication.** Label a gain provisional for one clean seed. Require at least two of three prespecified schedule and world seeds to clear all statistical and retention criteria, no safety failure in any seed and report the third outcome. These runs test curriculum and world variability around one initialization. No independent weight-seed claim is possible. Analyze extended runs separately. Do not pool reruns or search for a winning exit.
6. **Onset.** On the tracking matrix mark the first of two consecutive observations over the floor and ten points above zero as tentative onset. A single final crossing remains provisional. Report gains that emerged before their scheduled lessons. A gradual curve is valid evidence of improvement. Threshold crossing alone does not establish a sudden transition.

**Stop and quarantine** on leakage, a wrong grounded release, nonfinite values, budget divergence, corrupt state, unauthorized memory access or a broken resume. Preserve the last clean checkpoint and record the failing case. Pause both arms at matched progress. No silent retries. For an ordinary skill miss, retain the scheduled observation and finish only the already authorized fixed horizon if integrity is intact. Record a miss and block scaling pending review. A changed curriculum requires fresh confirmation families and a new run identity.

## Review packet

For every exit preserve a compact scorecard with commit, bundle SHA, stream and panel digests, arm, seed, update, input and target counts, effective rounds, loss, throughput, peak VRAM, elapsed time, skill counts, paired wins and losses, uncertainty, shortcut, control deltas, earlier-skill changes and safety flags. Keep trace-level material in private local storage. Publish the matrix, language curve, memory change tests and failure examples together. Use pending for unmeasured values.

| Observation | Interpretation and next investigation |
|---|---|
| Loss improves while transfer stays flat | Check familiarity, answer-token frequency and generator overlap before extending training. |
| Recall improves while answers stay wrong | Inspect packing, evidence use, premise credit and planning in order. |
| Verified accuracy improves while raw decisions stay flat | Check verifier selection, policy prior, coverage and symbolic dependence. |
| High accuracy persists with empty memory | Check hidden leakage, persistent state, answer priors and memorization. |
| Correct responses decline after an update to a fact | Inspect stale records, visibility boundaries and liquid interference. |
| Early lessons fade or the shuffled order wins | Revisit spacing and order in a new protocol. Preserve the failed result. |

A future comparison to a 7B model needs a named independent reference, matched prompts, identical permitted evidence and tool access, blind scoring and separate quality, cost and latency reports. Never import its weights, outputs or labels into this model's development. Keep sealed evaluation for a separately approved final assessment, including the official 53-chain and isolated 48-chain scores and the entailment-only corpus control. These ten stages measure specific behaviors. They cannot establish general intelligence or parity with a 7B system.
