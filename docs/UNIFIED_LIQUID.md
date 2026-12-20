# Bi-Liquid BACA � Unified 2M with event memory

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [Local smoke measurements](../reports/unified_liquid_smoke.json) · [Tests](../tests/test_liquid.py)

The experimental package starts at step zero from seed 1701 and the existing V8K tokenizer. It leaves the original Unified and Readout implementations, hashes, data and launchers intact. The reference for a learning comparison is a freshly initialized U trained on the same trajectories.

## Architecture revision 2

New initializations use version 2. The [architecture review](BI_LIQUID_REVIEW.md) covers the changes, comparison flags and remaining uncertainty. The historical profiles below describe version 1. The strict loader dispatches by schema. Use `scratch(design=None)` to construct the original model from seed. Keep version 2 files in a separate directory such as `checkpoints/unified_liquid/v2`. Use identical settings for a matched comparison.

## How to read the action check

Free generation runs first. The scorer distinguishes a valid correct action, a valid wrong action and an invalid response. It then scores the options without committing an action. A separate prompt asks for an observed indicator state. A model that emits no recognizable action can still rank alternatives. A near-chance ranking cannot establish that the model has learned the rule.

Use a balanced, short pilot to check whether the invalid count falls on fresh machines. Compare valid answers against shuffled cues, switch the relevant mapping and check the unaffected control. Retain every invalid response in the denominator. If responses are usually invalid, focus first on direct demonstrations of the expected answer length and stopping behavior.

## First decision

Test the response format and output projection before paying for a full run. In one synthetic window the original tied head chose its current input ID at all 1,004 scored positions. The optional lower gain improved initial loss without changing any top choice. A fixed quarter-turn broke that symmetry at the same parameter count. All three had **zero correct next tokens** on that window. This measurement cannot diagnose a trained Readout checkpoint, which has an independent output projection.

| U at step zero, four loops | Current ID chosen | Next-token loss |
| --- | ---: | ---: |
| Original tied head | 1,004 / 1,004 | 25.398 |
| Gain 0.125 | 1,004 / 1,004 | 9.038 |
| Gain 0.125 and optional rotation | 0 / 1,004 | 9.032 |

The rotation maps the two halves of the final hidden vector from (a, b) to (−b, a) before the tied projection. It leaves input embeddings and explicit MTP heads unchanged. It is a separate control added after the startup measurement. Always match gain and rotation across arms. Keep the default for exact replication. Adding the 16,384-weight Readout projection to BACA would yield 2,008,968 inference weights.

## Variants

| Arm | Event update | Inference weights |
| --- | --- | ---: |
| U | Original Unified with the same copy boundaries | 1,968,936 |
| S | Stateless summary | 1,991,560 |
| G | GRU | 1,991,656 |
| A | Additive arms | 1,991,560 |
| F | Fixed rates | 1,990,504 |
| BLC | Ungated bilinear liquid control | 1,991,560 |
| BACA | Context gating, four time bands and scoped response control | 1,992,584 |

[Model](../dev_slm_liquid/model.py) and [scan](../dev_slm_liquid/scan.py) bind the event plan to one forward. The Prelude supplies raw observations. The first Core loop adds the residual after loop identity and before memory bias. Both checkpoint replay and generated continuations reuse the resulting state. Cached chunks carry unfinished observations. Complete prefix events pool together at closure. Crossing observations are skipped in prefix mode. Registers and control IDs never enter the pool. Spans may end at an intervention but cannot cross it.

[Training examples](../dev_slm_liquid/stream.py) show competent actions and witnessed consequences on separate lines, so the model sees the stopping format used in free generation. The renderer supplies visible event fields and positions. The original next-token, MTP, midpoint, JEPA and InfoNCE loss paths remain in place. `matched_update` consumes one frozen 32-window plan and the original document provider. Only local actions and conventions windows without retrieval are replaced. Feed identical deliveries and loop draws to all arms and compare stream digests at equal batch size. Existing benchmark answers, private decision labels and model drafts are excluded.

[Session](../dev_slm_liquid/session.py) accepts explicit development records. A fresh reader reuses one frozen state and one scoped pool across generation and alternative scoring. Revision and revocation rebuild the bank. [Context routing](../dev_slm_liquid/contexts.py) scores a visible consequence before counting it, freezes the active history during investigation, then reconciles a false alarm, split or return. The session journal is in memory. It is never serialized into training weights.

[Joint](../dev_slm_liquid/runtime.py) retains the WSD, hybrid optimizer and cooldown EMA schedule. Calibration uses the last completed training update. [MESU](../dev_slm_liquid/mesu.py) starts on an independent copy, freezes the backbone and owns only the 23,648 cell scalars. Use `learn` for eligible deliveries. It rejects unresolved probes and duplicate observations. A scheduled replay replaces an equal charge of new data. Keep the starting joint checkpoint with the posterior state for restart. The [spectral audit](../dev_slm_liquid/spectral.py) reconstructs signed candidate or rate preactivations, estimates local protection and supplies a leading-mode intervention.

## Local reproduction

Run from the experiment checkout. The initializer creates a new file exclusively. The profile discards its synthetic updates. The screen uses untrained models at gain 0.125.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
& $py -m dev_slm_liquid.runtime $tok checkpoints/liquid-example/BACA.pt --arm BACA
& $py -m dev_slm_liquid.profile $tok
& $py -m dev_slm_liquid.experiment $tok --device cuda --families 4
& $py -m pytest -m "not gpu"
& $py -m pytest -o addopts="" -q tests/test_liquid.py -m gpu
```

The local step-zero sets use `checkpoints/unified_liquid/{original,scaled,rotated}/{U,BLC,BACA}.pt`. Recreate the scaled set with `--gain 0.125` and the rotated set with `--gain 0.125 --rotate`. Use `runtime.load_initial` with matching settings. Checkpoints are excluded from Git.

## Evidence and open work

Both accumulation plans completed a disposable eight-loop BACA update at 32,768 positions on an RTX 3080. Peak allocated memory was 1.31 GB for batches of four and 1.44 GB for batches of eight. These synthetic windows have no external evidence pools. Timing excludes rendering. Four fresh development families yielded zero complete free-action sets in all three untrained arms. Ranking was 50% and outcome prediction was 43.75%. These are plumbing checks only.

1. Compare matched U initializations on short, independently reviewed streams. Require acquisition in free generation, separately measure ranking and outcome prediction, and check ordinary language loss. The four-action endpoint counts acquisition, reversal, preservation of the valve action and cue-only return together.
2. Before a full run, audit the replacement stream, long linked windows through lag 128, evidence costs and recovery with real inputs. The existing pilot authorization does not cover this variant. No release integration, persistent cross-process session store or full 100,007,936-position run is included.
3. Compare BLC with simple controls, then BACA. Run paired multi-seed development studies before interpreting changes. The current screen is a matched-history diagnostic. It does not establish interactive search quality, retention or transfer. Test retention on new identifiable examples with all transient state cleared, with ordinary continuation, replay and an importance penalty as controls. The isolated MESU and spectral tests establish arithmetic and restart behavior only.

## Fixed development gates

For new controller experiments use [Phase 1](FORK_A_HEALTH.md). The original commands below reproduce the historical goal-onset shortcut documented in the [state probe](BI_LIQUID_STATE_PROBE.md).

Run the [fixed curriculum](../dev_slm_liquid/curriculum.py) and [screens](../dev_slm_liquid/gates.py) from the experiment checkout with the V8K tokenizer. The defaults below are a short synthetic pilot. The command trains disposable models in memory, prints JSON, and writes no checkpoints. It has no release, external benchmark, or adaptive lesson path.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '3'
& $py -m dev_slm_liquid.gates $tok --device cuda --steps 320 --switch-steps 48 --count 48
```

1. **Visible choice.** Start U from seed 1701 with gain 0.125, once per rotation setting. Each of 320 updates contains 16 fresh trials. The same two buttons appear in both members of a pair with opposite outcomes. A plain success and failure precede the goal. Train causal next-token and multi-token prediction on the visible text, with four registers just before the demonstrated answer. The answer ends with the reader's newline. Evaluation generates freely before ranking. Invalid answers count against accuracy. Require strictly above 95% valid and 90% correct on 64 development trials. Choose the higher free accuracy among passing runs, keeping rotation off on a tie. Stop if both fail.
2. **Rule switching.** Copy the winning U weights to each arm, retaining each liquid cell's scratch initialization. Reset the optimizer for all three. Use four loops and 48 updates of six trials each. Compare stream hashes, unpadded language-model positions and scored next-token counts. Each update contains two examples each of isolated noise, reversal and renewal. The last six observations are visible to every reader. The liquid branches separately process the complete observation journal. At the default budget, each liquid arm processes 5,088 journal events containing 106,292 V8K tokens. This adds computation without adding prediction targets. A valve reversal establishes a distinct context independently of the queried device. After 7–10 B events, paired renewal prompts are identical but the correct A buttons differ. Deterministic ranking by U must average 50%. Invalid free answers can lower its accuracy. The report checks whether U is within five points of chance, both liquid arms exceed U on renewal and BACA exceeds BLC on noise and renewal. These directions are necessary evidence. A single seed and eight paired worlds per scene cannot establish reliable separation.
3. **State intervention.** For each reversal, start a fresh session twice with the same cue-only prompt, no journal and no evidence. Supply either A's or B's detached state as the sole intervention. BACA uses the actual two slots, whose IDs are randomized by world. BLC uses snapshots immediately before B and after B. A missing split, an invalid answer or an unchanged choice earns no flip. Report both valid flips and flips in the expected direction. Require over 80% flips and a maximum absolute difference of at most 0.0001 between the pooled Prelude features supplied to the cell by the fixed training window and by session ingestion. The diagnostic runs even if the arms fail to separate. If BACA's loss fell but flips are at most 80%, repeat the matched switch stage with only `condition_anchor=True`. No other alternative is searched.

The pilot uses separate causal Prelude rows per observation to reproduce session ingestion, including control filtering and isolated cue keys. The full journal state enters training only from the goal onwards to avoid leaking later readings into earlier targets. During free generation the session holds one state across the prompt and continuation. This parity check covers observation features in the fixed curriculum. The historical mixed-layout stream still uses contextual Prelude features and the original register boundary.

The older four-question screen now asks about the demonstrated A valve after 7–10 intervening B events. Its original measurements predate this change. Use the paired fixed screen for a chance control.

### RTX 3080 pilot, seed 1701

[Recorded curves and counts](../reports/bi_liquid_fixed_gates.json). Both U readouts answered 64/64 visible choices correctly without invalid responses. The unrotated model supplied the common backbone. Every switch run used the same 45,024 language-model positions and 43,584 next-token targets after the shared 372,472-position first stage.

| Arm | Noise | Reversal | Return to A | Valid state flips |
| --- | ---: | ---: | ---: | ---: |
| U | 16/16 | 14/16 | 8/16 | n/a |
| BLC | 16/16 | 11/16 | 8/16 | 0/16 |
| BACA v2 | 16/16 | 11/16 | 8/16 | 0/16 |
| BACA v2 with persistent depth conditioning | 16/16 | 11/16 | 8/16 | 0/16 |

Gate 1 passed. Gates 2 and 3 failed. Noise was at ceiling, so it could not distinguish the arms. All requested state pairs were available. The largest absolute difference in pooled features was below 0.000001. The intervention produced no valid change between buttons. The swap criterion alone cannot distinguish invalid output on a cue-only prompt from an unchanged valid button. Before changing architecture, measure cue-only validity and the change in the two buttons' log-probability margin under the same swaps.
