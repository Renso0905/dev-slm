"""Scoped generation with explicit writes, frozen per-turn search and source attribution."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from dev_slm.memory.library import MemoryManager, Record, Scope, tokenizer_id
from dev_slm_liquid.supplied import load

from .model import V7, Options
from .search import Book

# Digest of the pinned tokenizer's normalized backend serialization. The file
# digest in spec.PIN is checked separately by supplied.load at the CLI boundary.
BACKEND = "798e734ba7a3730964323625cb9a726dde1164a0d055fce0f803a9b676f6ccfc"


def commit(library: MemoryManager, scope: Scope, records):
    """Trusted ingestion only. Caller provides completed observations and monotonic versions."""
    records = tuple(records)
    if not records or any(
        r.access not in scope.grants or not 0 < len(library.tok.encode(r.text)) <= 256 for r in records
    ):
        raise ValueError("Unauthorized or oversized record")
    library.publish(scope, records)


@dataclass
class Reply:
    ids: list[int]
    # Source support indicates available matching tokens, not factual verification.
    sources: list[tuple[str, ...]]
    trace: tuple
    version: str


@torch.no_grad()
def generate(model, library, scope, prompt, *, steps=8, options=Options(), expected_version=None):
    if model.training or steps < 1 or options.final_only:
        raise ValueError("Generation requires eval mode and a non-diagnostic policy")
    if model.spec.vocab != library.tok.vocab_size or (
        model.spec.vocab == 8192 and tokenizer_id(library.tok) != BACKEND
    ):
        raise ValueError("Model and library tokenizer mismatch")
    book = Book.visible(library, scope)
    if expected_version is not None and expected_version != book.version:
        raise ValueError("Library snapshot changed")
    ids = library.tok.encode(prompt, add_bos=True)
    if len(ids) + steps - 1 > 1024:
        raise ValueError("Prompt and decode budget exceed live context")
    boundary = len(ids) - 1
    cache = None
    sources = []
    out = []
    for _ in range(steps):
        if library.revision != book.revision:
            raise ValueError("Library changed before decode")
        x = torch.tensor(ids, device=model.initial.device)
        cache = model(x, boundary, book, options, cache=cache)
        token = int(model.probabilities(cache)[-1].argmax())
        sources.append(tuple(p.uid for p in book.pages if p.uid in cache.origins and token in p.ids))
        ids.append(token)
        out.append(token)
        if token == library.tok.eos_id:
            break
    if library.revision != book.revision:
        raise ValueError("Library changed during decode")
    return Reply(out, sources, cache.trace, book.version)


def main():
    parser = argparse.ArgumentParser(description="Compare a random v7 model with and without one observation")
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    tok = load(args.tokenizer)
    from .export import restore

    model = restore(args.initial, args.device) if args.initial else V7.scratch().to(args.device).eval()
    scope = Scope("fixture", session="demo")
    with MemoryManager(tok) as lib:
        for mode in ("empty", "book", "correction"):
            if mode != "empty":
                color = "blue" if mode == "book" else "green"
                commit(
                    lib,
                    scope,
                    [
                        Record(
                            "demo",
                            "button",
                            "episodic",
                            f"The button is {color}.",
                            "fixture",
                            version=1 if mode == "book" else 2,
                        )
                    ],
                )
            res = generate(model, lib, scope, "The button is", steps=2)
            print(mode, "untrained", res.ids, "retrieved", [c["retained"] for c in res.trace])


if __name__ == "__main__":
    main()
