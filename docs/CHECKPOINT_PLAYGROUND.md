# Unified 2M checkpoint comparison

Start the local Workbench in PowerShell with `./playground.ps1` and open [the Playground](http://127.0.0.1:7864/). This profile serves Unified 2M Readout snapshots and the existing 10M models. The original training and evaluation commands stay unchanged.

The launcher expects sibling folders named `dev-slm` for the environment and legacy data and `dev-slm-readout/runs` for the training run. For a different layout, use `./playground.ps1 -Workspace <project-folder> -ReadoutRuns <training-runs-folder>`. The workspace needs its Python environment in `.venv`, the original tokenizer in `shards/dev500m_v3_v8k` and the matching store in `stores/dev500m_v3_v8k_store` for optional retrieval. Choose a different local port with `-Port` if needed.

## Compare updates

1. Leave **Follow latest** checked to track the most recently saved checkpoint. With a later save present, the Workbench pins 305 for comparison by default.
2. Toggle a milestone button or use **Pin a saved checkpoint** to add any earlier save. Uncheck **Follow latest** to keep every selection fixed. Selecting the same update twice produces one response.
3. Enter a prompt and use **Compare**. Each result shows the exact update used, even if a newer checkpoint arrives during generation. Change the prompt or controls and run again for fresh outputs.

CPU, zero temperature and memory off are the defaults for a repeatable comparison while the GPU trains. Turn on episodic memory to test retrieval from the local store. With multiple models, each uses its own configured store. The first memory query may take longer while the store loads.

The index refreshes with the Workbench. It waits for the checkpoint pointer and receipt to agree and checks the file and model hashes on load. The server loads a separate inference model and leaves optimizer state, saved files and curriculum progress untouched.
