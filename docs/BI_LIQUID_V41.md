# Bi-Liquid BACA v4.1 at 2M

[Issue 60](https://github.com/Renso0905/dev-slm/issues/60) · [v4](BI_LIQUID_V4.md) · [Earlier readout controls](BI_LIQUID_V4_READOUT.md) · [Measurements](../reports/bi_liquid_v41.json)

**Recommendation.** Keep v4.1 experimental. The learned path helps with direct lookup. The strongest action variant uses the action span alone, but it needs a test with the same button on two devices under conflicting rules. Prioritize learning to carry the intermediate item across passes. Exchanging the button state changes decisions reliably, while changing the relevant ownership record rarely gives two correct composed answers.

## Results

### Hidden action selection

The combined address made the fixed two-button task reliable under the training format. Its paired scores were 120, 120 and 118 out of 120 across the three seeds. The matched v4 scores were 120, 0 and 30. The number of correct individual v4.1 responses fell from 718/720 to 360/720 when the state was removed, and to 2/720 when the state was exchanged with its twin. This is evidence of causal control by the stored experience on fixed red/blue actions. It leaves arbitrary action vocabularies open.

| Measure | v4 | v4.1 |
| --- | ---: | ---: |
| Immediate pairs with goal wording | 150/360 | 358/360 |
| Immediate pairs with plain wording | 150/360 | 358/360 |
| Pairs without state | 0/360 | 0/360 |
| Pairs with 16 neutral sentences inside the reading | 0/360 | 108/360 |
| Pairs with press and feedback in adjacent records | 0/360 | 102/360 |
| Pairs with 16 waiting events between press and feedback | 0/360 | 0/360 |
| Pairs after 16 unrelated completed observations | 0/360 | 113/360 |
| Context A selected on return | 516/720 | 366/720 |
| Pairs correct on first return to A | 2/360 | 46/360 |
| Individual actions correct on first return to A | 288/720 | 257/720 |
| Same and opposite transformation both correct | 0/720 | 0/720 |

The 90% immediate paired target was met by v4.1. The gain does not extend reliably to delays or renewal. Its 113 retention successes all came from seed 1703. The stored A slot survived each switch, but v4.1 selected it less often. More pairs succeeded on return while fewer individual actions were correct. Neither model reached the 95% routing or 80% first-return action targets.

### Address controls

The v4 write keys for red and blue on the same device were identical. With v4.1 their mean cosine similarities by seed were −0.105, −0.231 and −0.825. Separation helps with immediate binding. Strongly negative cosine can still induce interference.

| Address variant | Immediate pairs /360 | Within-record delay /360 | Separate 16-event delay /360 | Retention /360 | Correct A routing /720 | Return pairs /360 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4 device | 150 | 0 | 0 | 0 | 516 | 2 |
| v4.1 combined | 358 | 108 | 0 | 113 | 366 | 46 |
| Action only | 360 | 336 | 57 | 187 | 456 | 120 |
| Combined with geometry penalty | 360 | 228 | 0 | 120 | 720 | 120 |

Action-only did best on within-record delays. Its 57 successful separate-event pairs all came from one seed, with only 354/720 individual responses correct overall. Its 120 successful returns all came from another seed. The penalty control routed every return to A, but still got only 480/720 actions correct. Context selection and usable retention are separate failure modes. No arm correctly followed both same and opposite on any of the 720 histories.

### Fact lookup and composition

Three paired CUDA runs, 120 worlds per seed. “Both” requires a correct response before and after the relevant edit. The guided condition uses two calls. Each checkpoint is evaluated on its own generated intermediate item.

| Measure | v4 | v4.1 |
| --- | ---: | ---: |
| Both person → item answers | 57/360 | 236/360 |
| Both item → color answers | 316/360 | 316/360 |
| Both person → color answers, one request | 0/360 | 1/360 |
| Both person → color answers, guided | 45/360 | 201/360 |
| Both answers on additional ownership swaps | 0/360 | 2/360 |
| Both answers with competing predicates | 0/360 | 0/360 |
| Changed answer after unrelated edit, lower is better | 99/360 | 139/360 |
| Direct ownership with renamed intermediate nouns | 41/360 | 29/360 |
| Correct abstention on missing owner or missing color | 0/720 | 0/720 |

The gate made the first lookup more reliable on familiar nouns, with large seed effects. The paired ownership scores for seeds 1701, 1702 and 1703 were 34, 14 and 9 for v4 and 120, 19 and 97 for v4.1. Removing the gate from each frozen v4.1 reduced those scores to 81, 3 and 16. The learned link therefore contributes at inference. The matched training comparison also includes how it changes optimization.

More sensitivity can be harmful. On seed 1703 the combined answer changed in 109/120 ownership swaps, yet the reader got zero originals and zero edits right. The learned gate alone did not teach composition, selection between competing predicates or transfer to unfamiliar intermediate nouns. Neither model met the 80% paired composition target.

### Joint pilot

One matched pair of end-to-end checkpoints, seed 1701. This is a separate pilot and cannot establish an average effect. Training used 400 updates, 3,200 examples and 6,400 scored next tokens per arm. Both arms learned the fixed red/blue rule on immediate hidden trials. Without memory neither solved a pair. Exchanging the two hidden states made every response wrong against its original target.

| Measure | v4 | v4.1 |
| --- | ---: | ---: |
| Immediate correct pairs | 120/120 | 120/120 |
| Correct pairs after 16 unrelated completed observations | 105/120 | 120/120 |
| Correct pairs after 16 events between press and feedback | 0/120 | 0/120 |
| Original slot unchanged on return | 240/240 | 240/240 |
| Original context selected on return | 60/240 | 56/240 |
| Both actions correct on first return | 24/120 | 28/120 |
| Individual actions correct on first return | 105/240 | 105/240 |
| Both actions correct when forcing the stored A slot | 105/120 | 120/120 |
| Direct ownership, both assignments | 84/120 | 120/120 |
| Two guided calls, both assignments | 84/120 | 120/120 |
| Single-request composition, both assignments | 0/120 | 0/120 |
| Competing predicates, both assignments | 0/120 | 0/120 |

The joint v4.1 retained the original mapping but often read the wrong slot. The forced selection is a diagnostic intervention. During deployment the selector has to find that slot itself. In the same/opposite transfer task both joint models produced zero valid red/blue responses. This leaves a possible generation-versus-copy problem alongside the unseen relation wording. No derived consequence transfer was demonstrated.

## What changed

The default v4.1 has **1,998,334 registered and inference parameters**, up 257 from v4. The new design is opt-in. It keeps the existing 32 × 16 slot, observation clock, eight-slot context bank, evidence reader, vocabulary and four passes used for these screens. A separate schema distinguishes v4.1 checkpoints. Earlier designs keep their original defaults.

**Action addresses.** The structured reading renderer and text parser mark the device and action spans in visible, control-filtered tokens. With a causal Prelude the second span ends before the outcome. For a completed reading, project the sum of the mean device and action features through the existing 256 → 16 key projection and normalize the result. The delta write still uses the full observation as payload. The action-only control drops the explicit device term, though the contextualized action token can still reflect the device. Unstructured input and merged bidirectional prompts use the v4 fallback. No gold outcome, count table or answer index enters the address.

**Learned copy gate.** For each decoder position the final Core pass produces a soft path distribution over visible evidence positions. A learned scalar gate uses the final 256-channel decoder state. The pointer adds `sigmoid(w·h+b) × log(path + 1e-6)` to the single-token copy log probabilities and renormalizes over eligible positions. The gate weights and bias start at zero, so it starts at half strength. The controller uses the same per-position distribution for training, free generation and candidate likelihood. No path is published to a bank. The path travels with the current forward result through chunking or caching. Generation, span scoring and the route mixture use the original hidden channels. If calling the pointer directly, request `pointer_features=True` in `forward_hidden`. Ordinary hidden states keep width 256.

The gate can transmit a weak or incorrect path. It cannot invent a relation. The fixed CopyPath heuristic is disabled throughout.

## Design

Every comparison starts from scratch. Shared tensors are checked before training. Each matched arm receives the same stream, optimizer schedule, tokenizer, evidence tokens, prompt positions, scored tokens and loop count. Seeds 1701, 1702 and 1703 vary initialization while retaining the development examples. These are three paired runs on repeated synthetic templates. A world is not an independent training replicate.

- **Facts.** Each arm trains on 200 batches of eight direct record completions with the original v4 screen. Owner and color lookups alternate. Only the visible word and newline are scored. There are no composed answers, inverse labels, missing-link targets or relation traces in training. Each world contains six supplied records. One prompt event uses no structured action span, isolating the gate.
- **Buttons.** Each arm trains for 200 batches of eight next-word demonstrations. Each pair reverses outcomes while keeping order, device, prompt and slot assignment fixed. Starting from independent empty banks, each sibling observes two completed readings with exactly one success. The demonstrated action and newline follow a hidden-history prompt. Plain and goal wording alternate. Prompts omit the button names. Training devices are kite, lamp, drum and wagon. Development devices are lock, bell, wheel and boatman. Only red and blue are candidate actions in the generator, and decoding uses the full vocabulary. No Fork B pool is present, so the pointer gate is inactive. The additional action-only and combined-plus-penalty arms use the same data. Only the penalty control adds 0.05 times squared cosine between the two observed keys to next-token loss. It uses no outcome label.
- **Joint pilot.** Seed 1701 alternates button and fact batches from scratch for 400 updates per arm. It uses the same 200 batches from each screen with one continuous optimizer schedule. Each checkpoint learns both tasks. No example teaches how to combine them. Compare arms within this pilot, as it has twice as many scored tokens as either separate screen.
- **Evaluation.** All scoring freezes the weights and checks fingerprints. Correct free production requires the word followed by newline, with invalid answers counted as misses. Paired correctness requires both counterfactuals to be correct. The same held-out worlds are used in each arm. No external corpus, pretrained weights, sealed benchmark data or task-specific entailment supervision are used. These are development checks only.

### How to read the controls

Fact worlds 0–119 reproduce the v4 protocol. Worlds 600–719 use the same generator with additional indices. The competing-predicate control on 360–479 swaps “has” and “saw” while preserving co-occurrence, word counts and order. The competing verb is unseen during training. A guided call inserts the model's own predicted item into the next question. Invalid bridges fail. The frozen no-gate control removes only the learned pointer bias from a trained v4.1, retaining every shared weight. Its results measure inference dependence.

Each button set has 120 pairs and 240 histories. Immediate, plain, state-off and opposite-state prompts use the same two opening observations. Swapping states keeps the original target. Delay inserts 16 neutral sentences inside each opening record, retaining the original action spans. Split feedback separates action and outcome into unstructured observations with either zero or 16 independent waiting events between them. This also changes parsing, so compare both gaps. Retention adds 16 completed unrelated valve observations after learning. For A → B → A, three conflicting valve readings induce a split and two inverted button readings establish B. The first A read occurs without relearning. Forced A bypasses selection, while active B reads the other slot against the A target. Saved A measures bitwise preservation across the switch.

The transfer test places one new same or opposite device relation in Fork B and asks about that other device with only the original outcomes in Fork A. Neither button is named in the record. “Both relations” requires correct free responses to both versions for the same history. Copying the original action can solve the same case alone. This is a stringent zero-shot test of unfamiliar relation language, task structure and function transfer together.

## Verification

The initial integration touched the frozen backbone and failed six local source-integrity checks. The final implementation keeps the new behavior in the opt-in liquid package. A replay matched development predictions, training loss and all 129 gradient tensors exactly on a seed-1701 CPU sample. The three v4.1 CUDA fact scorecards matched in full. The CPU suite passed 817 tests with 21 GPU tests deselected. A targeted run including CUDA passed 26 tests. The package provides an npm scaffold test, with no typecheck or build scripts.

## Reproduction

Use an empty output directory per experiment. Training refuses to replace existing runs and scoring refuses to overwrite scorecards. The two default runs use three seeds. The joint pilot uses only seed 1701. CUDA training can vary slightly on replay.

```powershell
$py = 'G:/dev-slm/.venv/Scripts/python.exe'
$tok = 'G:/dev-slm/shards/dev500m_v3_v8k/tokenizer.json'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '2'
$out = 'checkpoints/v41-repeat'
& $py -m dev_slm_liquid.runtime $tok "$out/initial.pt" --v41 --gain 0.125
& $py -m dev_slm_liquid.compare_v41 $tok $out facts
& $py -m dev_slm_liquid.compare_v41 $tok $out buttons
& $py -m dev_slm_liquid.compare_v41 $tok $out joint --steps 400 --seeds 1701
& $py -m dev_slm_liquid.score_v41 $tok $out facts --device cuda
& $py -m dev_slm_liquid.path_probe_v41 $tok $out
& $py -m dev_slm_liquid.score_v41 $tok $out buttons --device cpu
& $py -m dev_slm_liquid.score_v41 $tok $out joint --device cpu --seeds 1701
& $py -m pytest -o addopts="" -q tests/test_liquid_v41.py
```

For a frozen joint snapshot use `dev_slm_liquid.compare_v41.restore(Path("checkpoints/v41-repeat/joint/1701/v41.pt"), "v41", 1701)`. The function returns the model and experiment metadata. The evaluation snapshots omit optimizer state.
