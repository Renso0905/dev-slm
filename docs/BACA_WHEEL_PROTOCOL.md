# Bi-Liquid BACA · Independent Core screen under 3M entries

Issue #60. Freeze this design before fitting. Keep the reader, vocabulary, prelude, coda, loop controls and every parameter outside the recurrent block fixed. Preserve all previous exports. Use only next-token prediction of developmental play observations. No external examples, questions, derived chains, inverse pairs, next-move labels supplied separately, hand-selected target positions or benchmark feedback.

For each of seeds 1701–1703, run two continuations from the same verified v4.9 parent. Each gets 512 batches of 64 plays with eight observations per play and 31 causal predictions. Use four passes, AdamW with peak LR 0.001, WSD and unit clipping. The shared game has a latent direction with independent slips at probability 1/16. In the control independently exchange observations between opposite plays at each beat, preserving the exact multiset of complete observations per batch. Training can mix adjacent wheels only.

Test transfer to opposite wheels. Both possible answers are absent from the entire input. Each counterfactual pair has the same word counts, cue and final starting word. Reverse the evidence to change the required answer. Use six clean moves, three moves followed by three holds and nine moves with one exception per starting position. The two evaluation splits have disjoint prompts with the same design. Require zero paired first-token successes for the frozen reader with prompt Core residuals disabled. Also measure the intact reader.

The primary measure is both first tokens correct by unrestricted greedy vocabulary output with no memory, pointer or cursor. Record strict pairs including free newline separately. Compare against the frozen parent, the matched independent control and suppressing all Core residuals. For evidence of learned transfer require at least ten percentage points pooled improvement over the strongest of those baselines on each split, gains on at least two seeds and no regression on any seed. Report each panel separately. Compare one, two, four and eight passes separately. Do not credit additional recursion without gains over one pass. Check for suffix shortcuts and quantify previously measured language and memory costs. This screen cannot establish broad reasoning or authorize scaling.

## Follow-up after the 512-step screen

The alternate Core uses a learned scalar prefix summary and shared refinement. Retain both 512-step results. Train a fresh pair for 1,536 steps from the same start on each seed, sharing the first 512 batches and appending two equal blocks of fresh observations. Move WSD cooldown to the end. Evaluate on the original two panels and a third disjoint set of counterfactual pairs called audit. Compare the longer shared run only against its own budget-matched control. Show the result with the prefix summary zeroed. Apply the same ten-point rule on the audit split and disclose its shared template family. No further model selection on the audit set.

## Matched original-block follow-up

After observing the pooled audit, repeat the original block at 1,536 updates with the identical streams, optimizer and cooldown as the longer pooled runs. Use the same three seeds, tests and thresholds. This is an exploratory comparison at matched token and pass budgets. No architecture choice or training recipe is adjusted using the audit.
