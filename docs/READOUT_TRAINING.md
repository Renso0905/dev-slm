# Continuing the local Unified 2M run

Use one explicit training request at a time. The user can give the limit in chat. For the reviewed model, curriculum and machine, the operator translates it to one command in the clean merged checkout. No branch, policy edit or release per duration is needed. Without a request the wrapper only reports status.

| Request | PowerShell command |
|---|---|
| Where are we? | `.\readout.ps1` |
| Run to update 100 | `.\readout.ps1 --to 100` |
| Train for 25 more updates | `.\readout.ps1 --updates 25` |
| Train for 30 minutes | `.\readout.ps1 --minutes 30` |
| Train for 2 hours | `.\readout.ps1 --hours 2` |
| Check the saved model and history | `.\readout.ps1 --verify` |

Time limits count startup and are checked before each new optimizer update. A started update finishes, including any required review, validation and save. Reviews can extend a timed run significantly. Use an update target for a precise curriculum stop. The reviewed schedule ends at 3,052 updates.

## Scope of the setup decision

The owner’s merge of this proposal accepts the pinned continuation driver for explicit local requests on the same trajectory. The first request ends at 100. Merging never starts the process. Each later request supplies its own limit. The launcher records the requested limit, current checkpoint, clean revision and run configuration locally. It splits requests at phase boundaries, saves there and continues within the explicit limit. The previous 31-update launcher and its restricted grant remain unchanged.

The model, data, deterministic GPU settings, ordinary monitor, optimizer, learning-rate schedule and assessment rules stay fixed. The runner authenticates the original deployment, the update-31 checkpoint and the continuation implementation. Changes to these inputs require separate review. No automatic retry, paid compute, private benchmark, export or publication is included.

## Recovery and assessment

The original pilot directory stays intact. The new journal under `runs/readout-training` starts with event 32 linked to the final pilot event. Keep both directories, the review records, the original input files and `runs/readout-receipt.json` together. The launcher replays the journals, checks the checkpoint against the separate receipt, and restores the model, optimizer, EMA, curriculum, workshop cursor and random states. It fails on mismatches and records failures for inspection. A STOP file prevents further updates. Inspect an interrupted run before recovery.

For runs that began on the initial continuation driver, keep the original contract, the checkpoint at update 100 and `contract-v2.json` together. The corrected driver verifies the exact earlier contract and replays its journal through the pinned update-100 checkpoint. It records the revised driver identity separately for subsequent updates. Each request stores the trajectory origin as `trajectory_first` and its actual next update as `first`. A request spanning a phase boundary uses the new saved checkpoint for the next segment.

Checkpoints are saved at most ten updates apart, before and after assessments, and on normal stops. The first review uses the existing development evaluator with the revised reader. It records complete families for symbols and discrimination under two wordings, plus counts of individual correct and invalid responses. The extra counts do not drive promotion. Only aggregate measures are saved. Later assessments follow the established rotation, retention and phase protocols. Validation loss is available at scheduled saves. Public and external benchmark results never enter the curriculum.

## Faster reviews after update 305

For the existing run, finish the old assessment and verify its checkpoint before switching revisions. Keep the 100 and 305 checkpoints, the receipt, the journals and prior contracts. The first explicit training request after the upgrade records the verified checkpoint hash in `contract-v3.json`. Replay uses the original implementation identity through 100, the second through 305 and the new one from 306. Read-only verification never creates this file. Merging leaves the run paused.

The schedule, 64 fresh families, two wordings, prerequisite checks, pass thresholds and retention tests stay unchanged. The evaluator still scores every family. One wrong answer settles a complete-set failure, but other questions can still affect narrower scores. A question is redundant only when every group it contributes to has already failed in that same family and wording. Each new family starts fresh. A perfect performance requires every question. The first review at 100 always uses exhaustive evaluation for individual response statistics.

Logs report evaluated and skipped response counts separately. The phase-end generalization test still generates every answer and scores all eligible alternatives. When ranking follows a free answer with the same prompt and evidence, the reader can reuse the initial prompt computation. It discards that temporary state at the end of each trial. This optimization does not use choices to produce the free answer.
