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

Checkpoints are saved at most ten updates apart, before and after assessments, and on normal stops. The original run recorded held-out language scores at 31, 100, 200, 300 and 305 and a generalization report at 305. Those records remain intact. Only developmental checks influence lesson selection. Training loss and gradient monitoring continue at every update.

## Review schedule after update 305

For the existing run, finish the old assessment and verify its checkpoint before switching revisions. Keep the 100 and 305 checkpoints, the receipt, the journals and prior contracts. The first explicit training request after the upgrade records the verified checkpoint hash in `contract-v3.json`. Replay uses the original implementation identity through 100, the second through 305 and the new one from 306. Read-only verification never creates this file. Merging leaves the run paused.

| When | Developmental review | Language validation and generalization |
|---|---|---|
| Every 100 updates through 3,000 | Rotating skills, 5 minutes total | Neither |
| 763, 1,526 and 2,289 | All 13 skills, 15 minutes total | Neither |
| 3,052 | Full review without a timer | Both |

Stopping a request at 763 or reaching a time limit does not trigger final evaluation. Each timed review uses one monotonic deadline including retention checks, expansions and baseline collection. Tasks take turns one response at a time. An in-flight response can finish after the deadline. Checkpoint writing and verification take additional time.

The intermediate checks only decide whether the existing criteria can be met. One wrong answer settles its family for that wording. To pass, a skill still needs at least 52 of 64 complete original sets and 45 of 64 reworded sets. Stop after 13 original misses or 20 reworded misses. These are conclusive failures even if every remaining set would pass. Only actually tested counts are recorded. Partial results do not estimate full accuracy or provide the final review's diagnostic breakdown.

An unfinished skill keeps its streak, difficulty and miss count. Missing retention evidence makes the review provisional. A promotion still requires two qualifying reviews, prerequisites, retention within five percentage points and a complete baseline when required. Longer tests may run out of time before a promotion can be established. Logs show elapsed time, response count and unfinished tasks. Look at these counts before interpreting a lack of promotions.

The final developmental review keeps exact subgroup scores. The final generalization test generates every answer and scores all eligible alternatives. When ranking follows a free answer with the same prompt and evidence, the reader can reuse the initial prompt computation. It discards that temporary state at the end of each trial. This optimization does not use choices to produce the free answer.
