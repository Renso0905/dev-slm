# Bi-Liquid BACA v7.2 · pre-training assessment

[Issue #140](https://github.com/Renso0905/dev-slm/issues/140) · [Checkpoint diagnostics](../reports/bi_liquid_v72_engineering.json) · [Matched evaluation](../reports/bi_liquid_v72_matched.json) · [Tests](../tests/test_v72.py)

**Step zero, 100,000,000 unique parameters, seed 7101.** The export started from random weights. No optimizer updates, corpus fitting, sealed evaluation or external pretrained weights were used. The historical v6 models were loaded only for comparison. Both prior v7 checkpoint digests remained unchanged. The new schema is `baca-v7.2.0`.

The two language refiners each use 1,012 intermediate channels instead of 1,076. This frees 196,608 parameters. The [ledger](../dev_slm_liquid/v72/spec.py) spends 65,536 on role extraction and 131,072 on evidence scoring. The four shared blocks, 16 working slots, tied vocabulary, 256-channel local recurrence and 32 × 16 private matrices remain.

## Seven changes

1. **Decision learning.** At the response boundary the [decoder](../dev_slm_liquid/v72/decoder.py) mixes the normal answer distribution with separate vocabulary distributions for clarification and abstention. Both reuse the tied output table and their own controller rows. Clarification also conditions on the difference between the prompt and admitted evidence. The embeddings of “Which” and “No” provide initial directions. Neither token is forced. The two alternatives start with a −4 logit bias. Ordinary shifted tokens provide the prediction loss. No action labels or entailment targets are used. The continuation score influences pass weights. Adaptive inference can stop from round two onward. Changing the loss establishes distinguishability, leaving calibration and the learned meanings of these modes to be tested.
2. **Durable revision.** The [catalog](../dev_slm_liquid/v72/catalog.py) replays visible, scoped SQLite records before indexing or packing. Use a file-backed MemoryManager for persistence. Beliefs are derived from the journal on each request. An isolated reversal stays pending until a distinct record confirms the same context, subject, predicate and new value. Agreement with the old value cancels it. A newer explicit version resets the key. Independent conflicts cannot validate each other. Explicit contexts can be recalled by name. This replaces the v7.1 heuristic that promoted two unrelated surprises to a new active context. Different IDs can still share a common source. The caller controls trusted publication, versions, permissions and provenance.
3. **Subject and relation extraction.** The tokenizer normalizes case and field spacing. The parser recognizes delimited facts and a restricted set of short English clauses. Contextual token scores pool subject, relation and object roles. Unrecognized short clauses can propose a learned three-part segmentation. These guesses cannot revise the durable journal or certify an answer. Remaining prose can be retrieved and copied with separate fallback addresses. Supply the pinned tokenizer for prose. Alias resolution, negation, complex sentences, ambiguous concepts and paraphrases remain open problems.
4. **Ordered traversal.** The [cursor](../dev_slm_liquid/v72/reason.py) consumes predicates in visible order, including repeated cues. It follows one endpoint per round, carries bridge terms into the next fetch and records source IDs. The requested depth or completion of an explicit chain selects the matching hidden state, evidence pack and output controls. Set `target_hop=1` to inspect an earlier endpoint. The path is greedy. It can miss a valid alternative.
5. **Copying.** Every span of 2–12 tokens must stay contiguous inside one versioned record. No control ID or newline may occur inside it. Duplicate actions pool probability. The loss sums compatible segmentations and forbids crossing ignored targets. Full next-token probabilities marginalize first tokens. Greedy generation compares complete actions.
6. **Evidence and answer checks.** A learned query/key comparison affects the action probabilities. The [support check](../dev_slm_liquid/v72/support.py) separately tests path completeness, ambiguity, pending changes and exact agreement with the selected endpoint. Normal sessions report verification status. With `grounded=True`, incomplete paths and unsupported proposals withhold output, and ambiguous or pending evidence requests clarification. The verifier never inserts the expected answer. A verified match is local to the admitted evidence. It cannot establish real-world truth or certify free-form paraphrases. Use the [session API](../dev_slm_liquid/v72/session.py) for enforcement. Raw probability tensors remain available for diagnostics.
7. **Matched evaluation.** [The comparison](../dev_slm_liquid/v72/compare.py) uses the original four v6 development panels, common tokenizer, 384 prompts of length 63, four rounds, greedy word and newline, and the original pair and group criteria. Each of the 12 groups must pass all four layouts. Strict scoring also requires newline. No external book, supplied matches or adaptive stopping enter this comparison.

## Measurements

| Full checkpoint diagnostic | v7.1 | v7.2 |
|---|---:|---:|
| Largest final slot difference from adding one pending contradiction under a six-token budget | 0.080959 | 0 |
| Loss before exchanging answer and clarification | 2.455069 | 2.529258 |
| Loss after exchanging answer and clarification | 2.455069 | 2.581418 |
| Traversed hops with compact fields / spaced fields / prose | 2 / 0 / 0 | 2 / 2 / 2 |
| Private addresses for “The button” and “The lever” | 1 | 2 |

The two-hop prose case used “The button is blue.” and “Blue means open.” These probes test mechanics. They do not measure whether the untrained generator independently says “open”.

| Development model | Checkpoints | Complete groups |
|---|---:|---:|
| Trained v6.0 Balanced | 3 | 14/36 |
| Trained v6.3 3M control | 6 | 63/72 |
| Trained v6.3 6M Variable Depth, gain 0.625 | 6 | 58/72 |
| Random v7.0, v7.1 and v7.2 | 1 each | 0/12 each |

The historical totals reproduce the published development scores. Denominators count the same twelve groups across seeds. Training history, parameter count and compute differ. The v7 results are an initial reference. No performance ranking or claim of general reasoning follows from them.

On the local RTX 3080 a synthetic 1,024-token, six-round forward and backward pass with BF16 autocast and 256 packed evidence IDs yielded finite gradients in all 175 parameter tensors. It exercised 2,288 span actions and peaked at 1,024.9 MiB allocated. There was no optimizer state. A fresh CPU construction and the stored export gave exactly equal probabilities with and without a record.

## Inspect without training

Run from the v7.2 worktree with the development environment. The low-level forward defaults to four fixed rounds for comparisons. The session helper defaults to adaptive routing. Explicit options override that default.

```python
from pathlib import Path
import torch
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v72.export import restore
from dev_slm_liquid.v72.spec import Options

tok = load(Path("G:/dev-slm/shards/dev100m_v3_v8k_stage2/tokenizer.json"))
model = restore(Path("checkpoints/v72/initial.pt"))
pages = tuple(Passage(str(i), tuple(tok.encode(text)), "demo", i)
              for i, text in enumerate(["button | color | blue", "Blue means open."]))
x = torch.tensor(tok.encode("button color means", add_bos=True))
with torch.no_grad():
    result = model(x, len(x)-1, Book(pages), Options(grounded=True), tokenizer=tok)
    print(result.path, result.support, result.selection.tolist())
```

Use fresh output paths for reproducibility. The existing local files stay outside Git.

```powershell
$tok = 'G:/dev-slm/shards/dev100m_v3_v8k_stage2/tokenizer.json'
$v70 = 'G:/dev-slm-v7/checkpoints/v7/initial.pt'
$v71 = 'G:/dev-slm-v71/checkpoints/v71/initial.pt'
$v72 = 'checkpoints/v72/initial.pt'
python -B -m dev_slm_liquid.v72.export $tok checkpoints/v72/new-initial.pt
python -B -m dev_slm_liquid.v72.verify $tok $v70 $v71 $v72 runs/v72-check.json
python -B -m dev_slm_liquid.v72.compare $tok G:/dev-slm-v6-6m/checkpoints/v6-balanced G:/dev-slm-v49/checkpoints/v49 G:/dev-slm-v63-rescue/checkpoints/rescue G:/dev-slm-v63-expansion/checkpoints/expansion $v70 $v71 $v72 runs/v72-comparison.json
python -B -m pytest tests/test_v72.py -m "not gpu"
python -B -m pytest tests/test_v72.py -m gpu
```

Before training, assess which response openings and confidence controls to keep, whether to require grounded replies on every evidence question, and how to test fresh vocabulary, reordered records, false premises and withheld links. The catalog still scans the visible journal per request. Measure large-library latency separately.
