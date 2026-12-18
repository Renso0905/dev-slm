# Benchmark V2 · public rehearsal

17 December 2026 · Issue 46 · **Phase 6 remains on hold**

Can a frozen learner use a new fact, change its conclusion when that fact changes and ask for just the missing information when it runs out of evidence? This first [blueprint](PHASE5M_BLUEPRINT.md) implementation exercises those measurements on **16 public situations × 20 responses**. The [scorecard](../reports/unified_2m_phase5m.json) describes a software rehearsal and a zero-step baseline.

## What happened

| Measurement | Scripted reader | Unified 2M at initialization |
|---|---:|---:|
| Correct free responses | 320/320 | 0/320 |
| All six search answers correct with evidence, primary | 16/16 | 0/16 |
| All six with evidence supplied | 16/16 | 0/16 |
| Both sets of six | 16/16 | 0/16 |
| Correct withholding, including conflicts | 64/64 | 0/64 |
| Specific request followed by correct resolution | 16/16 | 0/16 |
| All 20 behaviors | 16/16 | 0/16 |
| Separate two-choice ranking after free generation | Inapplicable | 96/192 |

**The untrained model returned empty decoded text on every turn.** The reader removes special tokens and strips whitespace. The recording retains the returned string, so it cannot distinguish all the token sequences that can lead to an empty reply. The scorer counted 320 invalid responses and zero timeouts. No ground truth was substituted. The diagnostic selected the same name on all 12 paired turns within each of the 16 situations, scoring 48/96 with search and 48/96 with supply. With three answer reversals per six, a fixed choice gets half right. This gives no evidence of following a changed goal or premise.

The scripted reader knows the public grammar. It follows displayed statements without answer keys and establishes that the requested answers can be recovered. It is a software control. These results leave the performance of a trained learner open. The experiment uses fixed search software throughout. Autonomous navigation, explanations and human-rated communication remain unmeasured.

## How a situation works

In the first public example, Tom boards Star and Mia boards Sun. Star ends at North and Sun ends at South. A different publication gives the reverse destinations. The relevant publication and the requested traveler determine the answer.

| Change from the original | Expected behavior |
|---|---|
| Ask where Tom arrives | North |
| Ask for the end of Tom's journey | North |
| Ask about Mia | South |
| Swap the boarding assignments only | South |
| Swap the destinations only | South |
| Reverse display order only | North |

Each change starts from the original. Repeat the six questions with the evidence supplied. Add one local reading task, one direct lookup, four withholding cases (empty, decoy, conflicting and other-session evidence), and two repair turns. The repair pair alone preserves the prior request and actual reply. Every reader receives the same missing fact on the next turn, even if its first reply failed.

[Public forms](../benchmark_v2/forms.py) cross four operations with two or three necessary links and ordinary or invented terms. Transit tests composition. Contests transfer winning and losing through matching or opposing tables. Exchanges require matching teaching roles across different grammatical voices. Dispatches ask what someone would expect from a particular report. These are narrow template tasks, including a simplified perspective task. One setting per operation makes their effects inseparable. Each design cell occurs once. The eight order-only and eight distractor-only interventions balance across the panel, but their subtype coincides with the base answer branch. Cross both independently within every replicated cell before drawing comparisons. Retire all public situations, their variants and examples from training and independent testing.

## Checks and scoring

- The [access adapter](../benchmark_v2/access.py) rebuilds the real library per response, verifies session, version and packed token IDs, and enforces four searches, 96 shared source IDs and 1,004 prompt IDs. All 16 denied-session trials excluded foreign evidence. All 272 trials with a required observation or local input had it available. This includes the material for a targeted question or a conflicting pair. The other 48 trials deliberately had no applicable support. The supplied path includes an unmarked distractor. The model never sees trial IDs, keys or options in its prompt.
- The [audit](../benchmark_v2/audit.py) compares latent answers with a [text-only reader](../benchmark_v2/reference.py) and enumerates both orientations of every link. The enumeration shares the generator's renderer and solver. It is an internal consistency check, with a separate text interpretation. All 480 single-link omissions across 192 paired trials admitted two answers. All 32 goal pairs had identical prompt lengths and evidence. All 64 fact or rule edits changed exactly one visible record. The longest correct reply needed six IDs including the leading space and final newline.
- The [scorer](../benchmark_v2/score.py) accepts full replies only. It distinguishes a name, a request naming a section, uncertainty, disagreement and malformed output. Generic uncertainty fails when the task calls for a specific missing section or recognition of a conflict. Wrong, invalid and timed-out answers stay in the denominator. Raw guesses lack supported credit. Broken scope, absent mandatory trials, incompatible code or modified pinned logs invalidate the report. For this software rehearsal a reference access failure would also invalidate the fixture. A future independent run must score ordinary retrieval misses as failures and retain their raw answers.
- The [12 shortcut readers](../benchmark_v2/controls.py) each completed **0/16** search sets and **0/16** supplied sets. The stale reader uses an earlier public edition even after changes. It got 240/320 individual turns correct. Counting individual successes alone would overstate its ability to revise. Other controls use placement, frequency, nearby words, lexical overlap, question omission, prompt length and visible words, question alone, simple copying, a fixed branch or constant uncertainty. Some heuristics coincide on these templates. Matching goal lengths and evidence blocks a deterministic length-only reader from getting both opposed goals right. This finite challenge cannot exclude all shortcuts.
- The [5L comparison](../reports/unified_2m_phase5m_overlap.json) checked 173 distinct normalized questions and record texts against the pinned workshop's 40,000 training texts, 1,000 validation texts and 59,996 book records. No exact unit or contiguous five-word span matched. This lexical screen excludes prompt boilerplate and does not establish structural independence, coverage of other corpora or private custody.

The initial development draft changed the size of a distractor and let an extra record fit. Adding an obsolete edition also disturbed insertion order. The draft was retired. Its in-flight capture rejected the changed implementation at final verification. Its files remain separate under ignored `runs/public_v2`. The corrected `public-16-v2` matched term lengths, preserved live placement, and passed the paired checks before fresh capture in `runs/public_v2b`. No draft scores enter this report.

## Runtime and integrity

[Capture](../benchmark_v2/record.py) accepts the scripted control or the pinned original Unified 2M checkpoint only. It checks zero steps and zero tokens seen, uses inference mode with gradients disabled and eight loops, then checks the file and the in-memory parameter digest again. The RTX 3080 run took 362.01 seconds in the recording loop, including logging. Free responses took 331.84 seconds in total with a median of 1.052 seconds and a 95th percentile of 1.210 seconds. The ranking stage took 28.28 seconds. Peak PyTorch allocation was 24.81 MiB, excluding driver and other process memory. This is a single local timing sample. A portion overlapped the retired draft's final activity and CPU checks.

The model run used 692 library calls, 28,653 prompt IDs and 21,266 packed source positions. Distinct and repeated positions count final packed rows within a turn. The same word can occur at many positions. Search candidates and compute rereading for ranking are separate from the evidence budget. Mean router probabilities describe soft weights where traces were present. They do not measure successful copying.

| Reproduction input | SHA-256 |
|---|---|
| Public assignment | `92f40f41bbf1eb13fb04eed3e54fbf97c2e0eab2bea947e02c48f8ae28fa0880` |
| Reference response log | `58fa154229d5b9468f575637df1d873a334ab59e7179ae50d7b6faca1d2dfef9` |
| Initial response log | `d3a05c8829704e07177329f939ece3b02c880a1806b63de21ec8362274f968c6` |
| Verified aggregate | `3729dcd016eb0370ffeefe2f9a846bf5263aee2a7ad2b5c40b5a22ba6adb8980` |

The [report](../reports/unified_2m_phase5m.json) pins the tokenizer, checkpoint, source files and recording implementation at commit `b96a53e`. The generator uses its recorded Windows line endings. The log hash covers identity, ordered file names and response bytes including timings. The completion sidecar contains additional local device and memory attestations outside that hash. Local digests are reproducibility aids. They confer no independent authority.

A copy of the scripted log resumed from a pinned 237-response prefix immediately before a restored turn. All 320 records matched the uninterrupted run after excluding timings. A read-only replay from the indexed source tree reproduced the report and individual review byte for byte. The selected CPU regression ran 230 tests successfully with five deselections across GPU and out-of-scope paths. Ruff and the npm scaffold check passed. No legacy run, optimizer update, private generation, confirmation, launch, grant or controller feedback occurred.

## Reproduce locally

Run from the implementation worktree with the repository environment. For the existing logs the default scorer verifies without writing. Raw logs and the 320-row `review.md` remain local. Use the retained digests above independently of the response directory.

```powershell
$ErrorActionPreference='Stop'
$py='G:/dev-slm/.venv/Scripts/python.exe'
$p='runs/public_v2b'
$env:PYTHONPATH=(Get-Location).Path+'\tests\isolated5i;'+(Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -c "import sys; assert sys.modules['entailment_lab'] is None"
if($LASTEXITCODE){throw 'isolation'}
$tok='G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$ck='G:/dev-slm/checkpoints/unified_2m/initial.pt'

& $py -B -m benchmark_v2.audit $tok
& $py -B -m benchmark_v2.score $tok $p --reference-sha256 58fa154229d5b9468f575637df1d873a334ab59e7179ae50d7b6faca1d2dfef9 --initial-sha256 d3a05c8829704e07177329f939ece3b02c880a1806b63de21ec8362274f968c6
& $py -B -m pytest tests/test_benchmark_v2.py tests/test_phase5m_blueprint.py
```

For a fresh public rehearsal use a new directory under `runs` and preserve each new log digest when its recording finishes. Timing changes the response digests. Pass those two new digests to the scorer with `--write` once, then omit that switch for verification. An interrupted recording accepts `--resume` only with a previously retained matching prefix digest. Keep the original evidence unchanged.

```powershell
$p = 'runs/public_v2_reproduction'
& $py -B -m benchmark_v2.record $tok "$p/reference"
if ($LASTEXITCODE) { throw 'Reference failed' }
& $py -B -m benchmark_v2.record $tok "$p/initial" --initial $ck --device cuda
if ($LASTEXITCODE) { throw 'Frozen run failed' }
& $py -B -m benchmark_v2.overlap G:/dev-slm-5l/runs/workshop_5l "$p/overlap.json"
```

## Next decision

Commission the independent 5N challenge audit before expanding the panel. Ask the reviewer to challenge omitted-input and catalog cues, cross templates and operations independently, verify item lineage, and reproduce reset, failure, precision and timing checks. One public example per cell cannot support a meaningful within-cell bootstrap. No confidence claim, pass threshold, trained performance result or release decision follows. The larger private panel, navigation study and Phase 6 remain separate decisions.
