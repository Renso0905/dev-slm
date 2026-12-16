# From-scratch 2M test of pairwise units

Issue #32 built the tooling. No results yet.

## Question

Do M11 pairwise units help when they are trained from the start, with every current system on? Until now they were tested only as late additions to a trained 10M model, or briefly at 2M.

## Arms

All arms are M3-2M-V8K with the full architecture:

- looped core with Loop-AttnRes
- value residual
- Canon layers
- gated attention
- relational KV head
- context-gated LoRA
- episodic memory with the M4–M7 reader
- MTP, deep supervision, JEPA and InfoNCE

M12 query steering is off in every arm.

| Arm | What changes | Inference parameters |
| --- | --- | --- |
| `baseline` | No branch | 1,969,412 |
| `pairwise50` | Pairwise branch over 50% of the feedforward units | 1,983,412 |
| `dense50` | Plain-MLP branch with the same parameter count (the control) | 1,983,412 |
| `pairwise100` | Pairwise branch over all feedforward units (optional) | 1,989,492 |
| `m0` | Dense transformer anchor, M0-2M-V8K, no memory | 1,952,641 |

`m0` is scored on validation loss only, because the memory curriculum and the Mode B reader need episodic memory.

## Recipe for each arm and seed

1. **Pretraining** on `shards/dev500m_v3_v8k`, phases A → B → C: 500M tokens over 15,259 steps of 16 × 2 × 1,024 tokens, with the `dev500m_v3_v8k` store.
2. **Stage 2** on `shards/dev100m_v3_v8k_stage2`: 100M tokens over 3,052 steps at learning rate 3e-4, initialized from step 1.
3. **Curriculum:** 512 steps of `cue_diverse_bound` continuation from Stage 2. The branch is inherited from step 2 and trained at the base learning rate.
4. **Decide evaluation:**
   - fixed-evidence diagnostics, with the branch on and off
   - Mode B on the decide chains

These settings mirror the 10M reference runs `runs/m3_10m_v8k_500m` and `runs/m3_10m_v8k_stage2_100m`. Seeds are 1701, 1702 and 1703.

## Measures and decision rule

These were fixed before any result:

- **Primary measures:**
  - fixed-evidence complete answers: cue pairs plus link groups, branch on
  - Stage 2 validation loss
- **Secondary measure:** Mode B answers on the decide chains.
- **Branch health:** at every log step the trainer records, on a fixed probe batch:
  - the residual RMS the branch adds on each core pass
  - output-weight RMS
  - mean gate, gate spread across tokens and across passes
  - the fraction of gates above 0.5

  The fixed-evidence probes are also run with the branch removed.
- **Rule:** `pairwise50` must beat both `baseline` and `dense50` on a primary measure by more than twice the pooled seed SD of the two arms.

## Decide/confirm split

`dev_slm/eval/chain_split_2m.json` divides the 53 held-out entailment chains:

- **Decide:** 27 chains, 744 trials. Used for development and the arm decision.
- **Confirm:** 26 chains, 708 trials. Scored once, after the decision.

Within each frame, chains are ordered by a salted hash and assigned alternately, so every rung appears in both halves. The filter runs on the dev-slm side. `entailment-lab` builds its suite unchanged, and the example shots come from the teaching episodes, so each kept trial is scored exactly as in a full run.

## Commands

Phase 1, the pilot at 100M tokens (one seed, three arms):

```powershell
.venv\Scripts\python.exe -m dev_slm.eval.pairwise_2m run --root runs/p2m_pilot --scale 0.2 --seed 1701
```

Phase 2, the main runs:

```powershell
.venv\Scripts\python.exe -m dev_slm.eval.pairwise_2m run --root runs/p2m
```

Phase 3, the anchor and the optional arm:

```powershell
.venv\Scripts\python.exe -m dev_slm.eval.pairwise_2m run --root runs/p2m --arm m0 --arm pairwise100
```

The scorecard, at any time:

```powershell
.venv\Scripts\python.exe -m dev_slm.eval.pairwise_2m collect --root runs/p2m --output reports/pairwise_2m.json
```

Phase 4, only after the decision is final:

```powershell
.venv\Scripts\python.exe -m dev_slm.eval.pairwise_2m confirm --root runs/p2m
```

`plan` prints the commands that `run` would execute. Steps whose output exists are skipped, and pretraining resumes from its latest checkpoint. A curriculum or evaluation folder left by a crash has to be removed by hand.

## Caveats

- At 2M the embedding is 27% of the parameters, and the feedforward is 320 wide. The 50% layout therefore has only 48 groups and adds 14,000 parameters.
- The pilot changes only the pretraining and Stage 2 lengths. The curriculum stays at 512 steps.
