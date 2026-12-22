# Bi-Liquid BACA v6.9F — Diversity or repetition?

[Issue #60](https://github.com/Renso0905/dev-slm/issues/60) · [v6.9E](BI_LIQUID_V69E.md) · [Manifest](../reports/bi_liquid_v69f_plan.json)

Freeze before scoring. Balanced 6M remains the default regardless of the outcome. Use all 12 early-start 1703 trajectories from E at both 2,208 and 2,304 updates. No training, replacement, parameter changes, tuning or outcome-dependent exclusions. Hold depth at four and gain at 0.625.

## Physical presentations

Seed 695101 generates 300 matched eight-question groups using the 100 held cues. Preserve four queries with opposite plays, alternating adjacent destination wheels across blocks, 12 demonstrations, 63 tokens, six opposing one-cue competitors (three per slot) and six moves in each direction. Randomly name the three source starts A, B and C for each query pair. Show each start respectively three, two and one times in each direction, so twins have identical token counts and neither possible answer is visible. This allocation allows three real repeats. It differs from E's two of each, and D paired different wheels. Comparisons are within F.

| Condition | Exact-match starts | Neutral starts | Purpose |
| --- | --- | --- | --- |
| One | A | A A B C B | Single-example baseline |
| Repeat | A A A | B C B | Two more presentations of the same move |
| Two | A A B | A C B | Partial coverage |
| Three | A B C | A A B | Full coverage |
| Common | A A A B C | B | Fixed prompt for selective reads |

Within each matched family keep the query, label, distractors and first evidence row fixed. One to Repeat changes only two cue pairs. Repeat, Two and Three use identical evidence positions, cues and complete token histograms. Swap source moves with neutral fillers to vary diversity. Counterbalance every selected role across all 12 display slots (200 occurrences per slot per panel). A role's number does not indicate temporal order. Reject duplicate prompts, unbalanced directions, mismatched positions or invalid twins.

## Read interventions

Score native attention, full causal two-token lookup (primary), supplied-location final read with native prefix (corrected), and its sign reversal on each presentation. Use the established model scalar, length scaling and tanh. Require agreement between visible and supplied final locations and final-only logits. Check all fingerprints, provenance, input hashes, numeric finiteness and native replay.

On Common, hold the model state, prefix, query and all five visible matches fixed. Vary only the final read over the five preassigned evidence roles (A1, A2, A3, B, C). Use A1, mean(A1,A2,A3), mean(A1,A2,B), and mean(A1,B,C) to parallel the four presentations. A repeated example has three separately computed writes. Repeating one number inside an average would leave it unchanged. The five-match result is descriptive. No selective read enters the automatic routes.

## Decisions

Use greedy full-vocabulary decoding. Archive word, opposite-pair and complete-group counts and exact group masks. A complete group needs eight correct answers. For each trajectory and age, calculate differences of group counts out of 300. For each route separately define the total advantage as Three minus One, repetition as Repeat minus One, and diversity as Three minus Repeat. The last two sum to the total. Also report Two minus Repeat and Three minus Two as secondary increments.

- A positive component or total requires at least 10 additional groups. Count a negative shift of at least 10 separately. Apply every threshold to raw counts at **both** ages.
- Call diversity dominant only if total and diversity each reach +10 and diversity exceeds repetition by at least 10. Apply the symmetric rule to call repetition dominant. Count a shared contribution when both components reach +10. A larger contribution can still dominate.
- Report each vote for lookup, corrected and the fixed-prompt reads separately. For a mechanistic conclusion require at least **9 of the same 12 trajectories** meeting the applicable criteria at both ages across all three views. Require joint total support before attributing the advantage. If neither dominates but both contributions pass jointly, call it shared. Otherwise report unresolved. Native and reversed are descriptive controls. No pooling across questions, roles or ages to rescue a result.

Report effects and limitations even on failure. The design tests start diversity and its associated distinct outcomes in this grammar. It does not independently vary token identity versus transition diversity or demonstrate learned retrieval.
