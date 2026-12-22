# Bi-Liquid BACA v7.6 at step zero

[Issue #148](https://github.com/Renso0905/dev-slm/issues/148) · [Previous version](BI_LIQUID_V75_ENGINEERING.md) · [Frozen audit](../reports/bi_liquid_v76_audit.json) · [Matched text panel](../reports/bi_liquid_v76_matched.json) · [Tests](../tests/test_v76.py)

**The seven decisions are connected. Learning remains untested.** The 100M scratch model returned four verified answers on 25 synthetic compositions. Disabling its new controller reduced that count to zero. An optional rule-assisted setting solved all 25 even with every linear output zeroed. Keep those scores separate. The assisted score measures the executor and its rules. A single random initialization cannot establish reasoning quality.

## Parameter allocation and inheritance

The export uses schema `baca-v7.6.0`, seed 7101 and exactly **100,000,000** trainable entries. Each of the two language refiners now has 628 feed-forward channels, down from 884. That releases 786,432 entries for eight bias-free pairs of 1,024-to-48 and 48-to-1,024 projections with a tanh between them. One updates a planning state and seven produce distinct decisions. The planning state starts fresh per prompt and evolves across passes. This trade may affect language quality and needs a matched training comparison.

The four recurrent blocks retain 43,524,608 parameters and the 16-slot workspace retains 13,586,816. The tied 8,192-token table, causal matcher, local dynamics, private episodic memory, depth selection, adapter, cooperative features, role and span mechanisms, persistent recall, feedback into search and relations, and scoped revision journal remain in the [forward path](../dev_slm_liquid/v76/model.py). Earlier source modules are shared where applicable. Constructing this version requires no previous checkpoint. The audit checks exact equality to a fresh initialization, and records and rechecks all seven v7 export digests. No pretrained weights, supervised entailment data, sealed benchmark or optimizer updates were used.

## Who makes each decision

The [neural heads](../dev_slm_liquid/v76/executive.py) both score discrete actions and return continuous signals to the recurrent reader. Hard choices such as candidate truncation and argmax do not transmit gradients. Gradients reach the heads through soft scores, state updates and the decoder. The [symbolic executor](../dev_slm_liquid/v76/program.py) restricts actions to the visible question and eligible evidence. The [session](../dev_slm_liquid/v76/session.py) checks the actual output before releasing a derived answer.

| Decision | Effect of changing the neural score in a controlled pair | Remaining constraint |
|---|---|---|
| Relationship | Changed the selected edge on a fork. Both cases requested clarification. | Bounded paths, direction and evidence uniqueness still apply. |
| Search query | Changed the candidate set on the same 50 records. | Selects up to three visible token IDs and modifies the dense query. Lexical coverage and retrieval limits remain. |
| Operation | Switching above to below changed execution and blocked the reply. | The parser enumerates typed operations. The verifier checks the requested operation. |
| Decomposition | Compared 21 with 19 or 12 with 10 for the same sum comparison. Both trees verified. | The head schedules premises and chooses from two equivalent arithmetic trees. Each pass can consume one edge. For ordinary lookups the same head focuses search on a pending token or an admitted intermediate entity. |
| Missing information | Switched the request between the limit and the temperature. | Chooses among unresolved premises. A fact present but still outside the budget leads to abstention. |
| Hypothesis | Changing the competing operation from above to below blocked the reply even with the operation choice fixed. | Ranks records and executable alternatives. An independent disagreement veto applies. |
| Synthesis | Changed the proposed answer from yes to no. The unsupported no was withheld. | The decoder mixes candidate conclusions with token, span and vocabulary distributions. An exact proof is required for derived answers. |

The intervention harness fixes the other final decisions to compatible choices where needed. These forced pairs demonstrate causal paths. They do not measure how often the unmodified model chooses correctly. Proposals and traces are diagnostics. Callers should display the released reply or clarification and check `verified`.

## Step-zero measurements

The [audit](../dev_slm_liquid/v76/audit.py) uses 15 numerical cases, six Boolean cases, two toy cooling-rule cases and two nested arithmetic comparisons. Exact verification and the expected answer are both required. The model only sees the prompt and scoped records. The evaluator holds the expected answer separately.

| Setting | Correct verified answers | Incorrect verified answers |
|---|---:|---:|
| v7.5 | 0/25 | 0 |
| v7.6 default | 4/25 | 0 |
| Default without path copying | 4/25 | 0 |
| Default with the new controller disabled | 0/25 | 0 |
| Default with all 146 linear outputs zeroed | 0/25 | 0 |
| Rule-assisted | 25/25 | 0 |
| Rule-assisted with controller disabled, path copying disabled, or all linear outputs zeroed, tested separately | 25/25 each | 0 |

Default `program_prior=0` requires decisive neural votes for derived operations and competing hypotheses. Tied choices abstain. The executor checks the chosen operator, computes the candidate answers and validates the emitted tokens. For example, 85 and 70 can support the new conclusion yes for a greater-than query. With `program_prior=1`, a +2 preference for the parsed operation and +2.5 for the computed conclusion give a strong symbolic comparison. `neural_control=False` disables the new executive. `disabled` ablates named heads. `composition=False` bypasses the new program. Zeroing linear outputs leaves embeddings, non-linear processing, symbolic logic and memory available.

In a separate 67-record two-hop lookup the correct second record first entered the evidence pack on pass two. Changing the cartridge from amber to silver switched blue to green. Both answers survived record reversal and zeroing all linear outputs. Neither was accepted after removing the supporting record, freezing the query or disabling path copying. This inherited retrieval route can still answer with silenced linear layers. It is useful for lookup and must be tracked separately from composition.

The matched text-only panel produced **0/384** correct first tokens and **0/12** strict groups at step zero. It shares the prompt hash and four passes with the v7.2 reference. The derived examples use a hand-written grammar and have no bearing on 7B parity. External memory can change the answers without changing weights. The architecture cannot guarantee that future training will never encode facts in parameters.

The RTX 3080 BF16 audit combined two backward-only examples. One used 1,024 live positions, 256 evidence tokens, 2,288 span actions and six rounds. The other used a two-record comparison with a next-token loss. Across the two examples all 202 parameter tensors received finite nonzero gradients. Each of the seven heads received a nonzero gradient from the comparison alone. Peak allocation was 1,531 MiB. This excludes optimizer state and does not establish sustained training performance. A separate check of the default optimizer groups found each of the 202 tensors exactly once with zero updates. The optional legacy protected-reader freeze policy also freezes the new executive. Leave it off to train the executive.

## Remaining limits before a pilot

- The grammar covers specific comparisons, sums, differences, Boolean combinations, nested arithmetic and one explicit toy condition. Use bounded decimals in common units. There is no general program induction, automatic unit conversion, arbitrary query generation or open-ended theorem proving.
- Ordinary generation retains the existing language and copy routes. Use `Options(grounded=True, adaptive=True)` when ordinary replies must also match evidence. A rule-assisted answer or a copied endpoint is insufficient evidence of learned reasoning.
- The journal unifies the location predicates “is in” and “is located in” and keeps unresolved revisions pending through unrelated events. These checks cover specific cases. They do not solve general paraphrase resolution. Building and checking the authorized catalog still scales with its size.
- The future development stream caps replay at 122 of 6,144 and 1,474 of 73,728 windows in the two schedules. The matched arms use 16,384 positions and 16,352 scored targets per update. This is schedule validation only. No v7.6 restart, corpus run, optimizer memory test or trained comparison has occurred.
- Before a full run, compare unaided, rule-assisted, controller-disabled and memory-disabled variants on held-out combinations, renamed relations, changed facts, distractors and missing premises. Separate correct answers, incorrect releases and abstentions. Keep token budgets equal, filter the training sources for leakage, and assess the effect of the smaller refiners on language quality.

## Reproduction

Supply the pinned local tokenizer and previous export paths in the PowerShell variables below. The export and report writers require unused destinations. Only run the export command for a fresh destination. No command below updates the model.

```powershell
python -m dev_slm_liquid.v76.export $tok checkpoints/v76/initial.pt
python -m dev_slm_liquid.v76.audit $tok $v70 $v71 $v72 $v73 $v74 $v75 checkpoints/v76/initial.pt runs/v76-audit.json
python -m dev_slm_liquid.v76.compare $tok checkpoints/v76/initial.pt reports/bi_liquid_v72_matched.json runs/v76-panel.json
python -m pytest -m "not gpu"
python -m pytest -m gpu tests/test_v76.py
```
