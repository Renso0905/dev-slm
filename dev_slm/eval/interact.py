"""Command-line access to the local M6 reader and optional M7 sessions."""

from __future__ import annotations

import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path

import torch

from dev_slm.architecture import build_reader
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="m3_10m_v8k_stage2_100m", help="8K Stage 2 or continued run under runs/")
    parser.add_argument("--session", help="Local name under runs/sessions. Only --observe writes history.")
    parser.add_argument("--observe", help="Record one user-provided observation")
    parser.add_argument("--slot", help="Replace any earlier observation with this slot name")
    parser.add_argument("--explore", action="store_true", help="Also load the frozen store and enable M6")
    parser.add_argument("--calls", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--prompt")
    parser.add_argument("--choice", action="append", help="Repeat for full continuation scoring instead of generation")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.run):
        parser.error("Expected a run directory name")
    if args.session is not None and not re.fullmatch("[a-zA-Z0-9_-]{1,64}", args.session):
        parser.error("Use a simple session name with letters, numbers, underscores or hyphens")
    if (args.observe and not args.session) or (args.slot and not args.observe):
        parser.error("--slot requires --observe, which requires --session")
    if not (args.observe or args.prompt) or (args.choice and not args.prompt):
        parser.error("Supply an observation or a prompt. Choices require a prompt.")
    if not 1 <= args.tokens <= 256:
        parser.error("--tokens must be in 1..256")
    root = Path(__file__).resolve().parents[2]
    run = root / "runs" / args.run
    model, _ = load_checkpoint_model(run / "checkpoint_final.pt", device=args.device)
    tok = DevelopmentalTokenizer.load(root / "shards/dev100m_v3_v8k_stage2/tokenizer.json")
    store = None
    integrated = model.cfg.memory_policy == "m4_m7"
    if args.explore or integrated:
        store = TokenIdEpisodicStore.load(
            root / "stores/dev100m_v3_v8k_stage2_store", keys_path=run / "episodic_keys.npz"
        )
    if model.cfg.vocab_size != tok.vocab_size:
        parser.error("This CLI requires a Stage 2 tokenizer-compatible run")
    options = dict(eval_loops=8, device=args.device, episodic_store=store)
    if args.explore or integrated or args.session:
        options.update(policy="m4_m7", max_calls=args.calls)
    result = {}
    with ExitStack() as stack:
        if args.session:
            path = root / "runs/sessions" / f"{args.session}.sqlite"
            reader = stack.enter_context(build_reader(model, tok, session_path=path, **options))
            if args.observe:
                result["turn"] = reader.observe(args.observe, slot=args.slot)
            result.update(session=args.session, observed_tokens=reader.field.tokens, positions=reader.field.positions)
        else:
            reader = build_reader(model, tok, **options)
        if args.prompt:
            if args.choice:
                scores = reader.score_continuations(args.prompt, format_choice_continuations(args.choice))
                result.update(answer=args.choice[max(range(len(scores)), key=scores.__getitem__)], log_probs=scores)
            else:
                result["answer"] = reader.generate(args.prompt, max_new_tokens=args.tokens)
            result.update(trace=getattr(reader, "trace", []), recalled=getattr(reader, "last_recalled", []))
            result["session_channel"] = getattr(reader, "last_channel", None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
