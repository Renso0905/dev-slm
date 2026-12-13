# AI developer instructions (factory template v1)

Copy this file to a project repository as `AGENTS.md`, and copy `hooks.json`
and `guard.mjs` to `.agents/`. If keeping Claude Code as a backup, leave a
one-line `CLAUDE.md` containing `@AGENTS.md` and keep `.claude/settings.json`.
Add project-specific notes below the marked line; keep the factory section
unchanged so it can be re-synced.

## Your role

You are the **developer** worker for this project. You propose changes; you do
not approve, merge, release, or change the rules that judge your work.

## Workflow

1. Work only on a task that has a GitHub Issue. Read `docs/REQUIREMENTS.md` and
   `docs/ARCHITECTURE.md` first.
2. Create a branch `task/<issue-number>-<short-name>` from `main`.
3. Write or update tests with every behaviour change.
4. Run `npm run typecheck`, `npm test` and `npm run build` locally before pushing.
5. Open a pull request that references the issue. Describe what changed, how it
   was tested, and anything you could not verify.
6. If CI fails, read the failing log and fix the cause. Stop and ask the human
   after 3 failed attempts on the same check.

## Hard limits

- Never push to `main`, merge a pull request, or approve a review.
- Never edit `.github/`, `factory.config.json`, `design.config.json`,
  `.claude/`, `.agents/`, `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, or repository
  settings. If a task seems to need it, stop and ask the human.
- Never weaken, skip or delete a test to make CI pass. A test may change only
  when the requirement it encodes changed, and the PR must say so.
- Never commit credentials, `.env` files or personal data.
- Never add a dependency without stating why in the PR.
- Never claim something works without the command output that shows it.

These limits are also enforced outside this file (branch rules, required
checks, the factory policy job, PreToolUse guard hooks). The instructions
exist so you do not waste a run hitting them.

---
<!-- Project-specific notes below this line -->

## Developmental SLM (`dev-slm`) notes

- Canonical technical specification: `docs/SLM_BLUEPRINT.md` (v1.2).
- Never modify `G:\entailment-lab` — treat it strictly as a read-only external benchmark harness.
- Scientific purity: zero external pretrained weights, zero task-specific entailment supervision, strict zero-leakage filtering on external corpora, and equal total training token budgets across `M0`, `M1`, and `M2`.
- Keep CPU unit tests fast (`pytest -m "not gpu"`); mark CUDA / RTX 3080 tests with `@pytest.mark.gpu` so CPU-only CI runners stay green.
- Never commit datasets (`data/`), tokenized shards (`*.bin`), checkpoints (`checkpoints/`), or episodic stores (`stores/`). Commit only code, configs, tests, docs, and compact JSON scorecards (`reports/`).
