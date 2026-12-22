# Bi-Liquid BACA v7.7 at step zero

[Issue #150](https://github.com/Renso0905/dev-slm/issues/150) · [v7.6](BI_LIQUID_V76_ENGINEERING.md) · [Full model audit](../reports/bi_liquid_v77_audit.json) · [Interventions and derivatives](../reports/bi_liquid_v77_verify.json) · [Text-only comparison](../reports/bi_liquid_v77_matched.json) · [Tests](../tests/test_v77.py)

**Ready for pre-training review.** Both new loss terms were active on all 25 synthetic compositions, including 22 rejected by the four-pass forward check. On a separate adaptive inference run the untrained model released two correct answers and withheld 23. No optimizer steps were taken. The experiment establishes a path for learning. Its effect on trained behavior remains unknown.

## Matched starting point

The new schema is `baca-v7.7.0`. The export has exactly 100,000,000 trainable entries, seed 7101 and the original pinned 8,192-token vocabulary. Every initial tensor matched both a fresh v7.7 model and the v7.6 export. No weights were imported for initialization. The audit checks the eight export digests in order from v7.0 to v7.7 before and after execution. The checkpoint is stored locally at `checkpoints/v77/initial.pt`. The old worktrees and checkpoints are independent.

The four recurrent blocks, 16 working slots, seven executive heads, planning state, both refiners, role binding, depth features, matcher, journal, local and episodic liquid dynamics, private subject matrices, copy routes and verification machinery remain. The new operations reuse these parameters and the tied vocabulary. The [forward path](../dev_slm_liquid/v77/model.py) runs the executive on ordinary text even without a book. Ordinary generation can still use language weights. Set `grounded=True` when every released response must be supported.

## Eight changes

1. **Credit for premises.** [Credit.terms](../dev_slm_liquid/v77/credit.py) uses shifted continuation tokens after forward execution. If a computed alternative matches the observed prefix, each cited premise competes with the other fetched non-premises and a null score. Repeated sightings use mean selection probability across passes. The two required records do not compete against each other. This supplements the existing copyable endpoint likelihood. It cannot give direct credit for a path never retrieved, and matching a short prefix can reward several compatible explanations.
2. **Rejected proposals.** [Program.finish](../dev_slm_liquid/v77/program.py) retains the differentiable operation, hypothesis and synthesis scores before applying the veto. The loss marginalizes over all computed alternatives matching the continuation. If every Boolean operation agrees, the observation cannot identify the operation. A separate yes/no synthesis distribution still receives a signal. The two new terms each have coefficient 0.10. Training receives no gold operator, path or evidence locations. Incomplete and ambiguous premises supply no derived credit.
3. **Neural planning.** The [planner](../dev_slm_liquid/v77/planning.py) scores dependency order, inner and outer operations, and operand pairs. It merges nodes into new states and rescans the reduced set until one expression remains. It can build different trees for the same three-to-five-term sum or product. Subtraction is directional. A separate literal calculation, operation agreement and a direction check guard release. The original inverse comparison remains available. Hard selection is discrete. Soft scores and merged state updates carry gradients. This is bounded program construction over a typed grammar.
4. **Expanded queries.** The [query head](../dev_slm_liquid/v77/inquiry.py) scores the tied vocabulary, masks protocol and current search terms, adds up to three new token IDs to the index query and sends the continuous distribution back into dense retrieval. It retains visible-term selection. In the audit the extra IDs were absent from the prompt. Their relevance is untrained.
5. **Dependency-aware requests.** The part lookup is a prerequisite for the part-specific rule. An admitted installation opens the next address. Removing the installation now produces “Which part does machine a use?” Removing only the rule requests the installed part's threshold. Known links outside the budget still cause abstention. The request templates and supported dependencies are bounded.
6. **Counterevidence.** The hypothesis head chooses a claim to recheck and drops its value from the follow-up address. Competing reports for the same address can enter the next candidate pack, including a newly resolved address on the last pass. Address metadata comes from the authorized catalog. Unadmitted values cannot furnish a conclusion. The trace records the challenge, rivals, actual checks and contradictions. Both conflict fixtures admitted competing records and withheld the answer. Search remains limited to four fetches. A challenge can displace another record within the existing pack budget.
7. **Generative synthesis.** The [decoder](../dev_slm_liquid/v77/decoder.py) attends to operands, operation keys and candidate representations from each causal output state and predicts over the whole vocabulary. Normal replies blend this with the inherited routes. In `Options(explain=True)` the vocabulary route alone proposes proof text. The [session](../dev_slm_liquid/v77/session.py) releases only supported conclusions. It can verify equivalent numeric expressions, short paraphrases and Boolean equivalents. “9 + 12 = 21” passed and “8 + 13 = 21” failed for the same two records. These were supplied verifier inputs. Successful spontaneous explanations remain unproven.
8. **Controls.** [Sixteen policies](../dev_slm_liquid/v77/controls.py) and [controlled_streams](../dev_slm_liquid/v77/curriculum.py) hold the window order, seed, scored targets and position counts fixed. The audit matched all 192 layouts at 16,384 positions and 16,352 targets each, with at most 122 replay windows. The schedule promotes undersized depths to the maximum required by the batch. Use `Window.from_text` for supported forms or provide `min_rounds` when constructing windows directly. Readiness reports grounded exact replies, other releases, withheld answers and the earlier raw checks separately. The optional protected-reader policy leaves the executive trainable.

## What the controls actually measured

| Adaptive inference on 25 structured questions | Correct verified | Wrong verified | Raw first token correct |
|---|---:|---:|---:|
| v7.6 | 4 | 0 | 4 |
| v7.7 | 2 | 0 | 7 |
| Four recurrent blocks bypassed | 3 | 0 | 4 |
| Executive disabled | 0 | 0 | 7 |
| Liquid dynamics disabled | 1 | 0 | 7 |
| Symbolic composition, traversal, path copying and lexical boost disabled | 0 | 0 | 0 |
| No memory | 0 | 0 | 0 |
| Frozen query | 2 | 0 | 8 |
| Rule-assisted | 25 | 0 | 25 |
| Rule-assisted with executive disabled | 25 | 0 | 25 |

Raw first tokens were read directly from the decoder even when release was vetoed. They are diagnostic only. Removing the verifier's source of proof makes verified scores structurally difficult or impossible. The no-core intervention bypasses just the four recurrent blocks. The no-liquid condition disables local and episodic dynamics and liquid feedback while retaining scope and evidence checks. The assisted comparison retains other neural pathways. Learned core dependence has yet to be demonstrated.

The 101-record part swap still yielded abstentions under default settings. With assistance the answers changed from no to yes and survived record reversal. Both appropriate missing-premise requests worked. The separate four-pass text panel yielded 0/384 first tokens and 0/12 strict groups. This single scratch seed provides no estimate of eventual 7B parity.

In the separate rejected comparison the first-pass score derivatives of the new terms were approximately −0.0450 and −0.0408 for the required records and +0.0829 for the distractor. The derivatives favored the matching operation and hypothesis and reached the recurrent blocks and query head. These are local derivatives before an update. They do not guarantee improvement after optimizing shared parameters.

The RTX 3080 BF16 backward audit covered 1,024 positions, six rounds, 256 evidence tokens and 2,288 span actions in one probe and a two-record comparison in the other. All 202 parameter tensors had finite nonzero gradients across the two examples. Peak allocated memory was 1,626.1 MiB excluding optimizer state. No corpus fit, post-update restart test, sustained optimizer run, external pretrained weights or sealed evaluation were used.

## Reproduction

Use the local environment and existing paths for the pinned tokenizer and the seven earlier exports. The writers open new destinations exclusively. Skip the export command when reusing the existing checkpoint.

```powershell
python -B -m dev_slm_liquid.v77.export $tok checkpoints/v77/initial.pt
python -B -m dev_slm_liquid.v77.audit $tok $v70 $v71 $v72 $v73 $v74 $v75 $v76 checkpoints/v77/initial.pt runs/audit77.json
python -B -m dev_slm_liquid.v77.verify $tok checkpoints/v77/initial.pt runs/verify77.json
python -B -m dev_slm_liquid.v77.compare $tok checkpoints/v77/initial.pt reports/bi_liquid_v72_matched.json runs/matched77.json
python -m pytest -m "not gpu"
python -m pytest -m gpu tests/test_v77.py
```

For the later assessment, compare the current objective with `old_loss` at identical starting weights. Keep assistance separate. Test on unseen combinations, changes to the library, missing links, contradictory records and new phrasing. Use matched seeds and leakage-filtered data. The scripts above do not authorize or start that experiment.
