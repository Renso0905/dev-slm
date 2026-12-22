# Bi-Liquid BACA · Format transfer at fixed capacity

Issue #60 continues #91. Fix the comparison before training. This is a synthetic development test. Keep the external harness sealed. Use no rule labels, entailment supervision, query examples or answer choices in training.

Start each arm at the agreement continuation from #91 on seeds 1701–1703. Keep the 2,883,067-entry budget including the reserved parent, frozen outer stack and four recurrent passes. Fit only the Core on 768 batches of 32 forward plays with 59 next-token predictions each. Use the #91 optimizer and schedule. Each triple contains one single-cue batch, one agreement batch and one old-game rehearsal batch. Exception rules stay out of coherent practice.

Write X for the starting word, A for up/down and B for day/night. Train four arrangements XAB, XBA, AXB and ABX. Reserve BXA and BAX. Allow high/low in place of A or light/dark in place of B. Never put both replacements on the same move during training. Use the same latent plays and held-fixed rehearsal for all fits.

- Fixed keeps XAB with the original words.
- Separate uses one format and vocabulary throughout a play.
- Mixed reassigns formats between moves in the same play. Match the separate arm's counts of each format at every move in every batch.
- Shuffled uses mixed presentation but exchanges outcomes independently between opposite twins on conditional moves.

On new demonstration orders, test exception tables on the opposite wheel. Score all four queries in both directions as a group, with newline measured separately. Require 10 percentage points over the prior, fixed, shuffled, reader with and without prompt updates, and disabled matching, with improvement on at least two seeds and no losses against each control. Assess mixed and separate independently. Also compare mixed directly with separate. Use 12 groups per seed and condition.

Report three questions separately. Can the learner recover reversed cues including changing just the query or just the records? Can it combine the two alternate vocabularies on one move, including across vocabulary changes between records and query? Can it use both reserved arrangements? Require each component to pass before claiming that category. Include original and practiced formats, joint performance across paired versions, a stress test on words absent from game practice, fixed depths, previous wheel retention and story loss. No promotion or selection.

## Exploratory follow-up after the primary results

Both held-out arrangements put B first, a position absent throughout primary training. Start again from the same #91 agreement blocks. Replace AXB with BXA in the mixed arm and its matched shuffled control, preserving all other draws. This exposes every role in every position. Hold out AXB and BAX. Test BAX against the original mixed arm on the identical prompts, and score AXB separately. BXA is now practiced. Do not count it as transfer here. Report this intervention separately without revising the original criteria. It changes both the presence of BXA and the absence of AXB.
