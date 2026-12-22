"""Exclusive step-zero export and strict restore for the v7.2 architecture."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.spec import PIN

from .model import V72
from .spec import SCHEMA, Spec


def save_initial(path, spec=Spec()):
    model = V72.scratch(spec).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(
            dict(
                schema=SCHEMA,
                spec=asdict(spec),
                tokenizer=PIN,
                step=0,
                ledger=spec.ledger(),
                weights=model.state_dict(),
            ),
            f,
        )
    return model


def restore(path, device="cpu"):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if (blob["schema"], blob["tokenizer"], blob["step"]) != (SCHEMA, PIN, 0):
        raise ValueError("Expected a v7.2 step-zero bundle")
    s = Spec(**blob["spec"])
    if s.ledger() != blob["ledger"]:
        raise ValueError("Parameter ledger drift")
    model = V72.scratch(s)
    model.load_state_dict(blob["weights"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tok = load(args.tokenizer)
    torch.set_num_threads(2)
    first = save_initial(args.output)
    again = restore(args.output)
    if (tok.encode("Which"), tok.encode("No")) != ([5032], [5861]):
        raise ValueError("Action vocabulary drift")
    x = torch.tensor(tok.encode("button", add_bos=True))
    records = tuple(
        Passage(str(i), tuple(tok.encode(t)), "fixture", 0)
        for i, t in enumerate(["button|color|blue", "blue|means|open"])
    )
    results = []
    for book in (Book(), Book(records)):
        a, b = [m.probabilities(m(x, len(x) - 1, book, tokenizer=tok)) for m in (first, again)]
        if not torch.equal(a, b):
            raise RuntimeError("Export mismatch")
        results.append(a)
    if torch.equal(*results):
        raise RuntimeError("Book had no effect")
    print(first.spec.count(), "unique parameters. Exact reload with and without evidence.")
    with args.output.open("rb") as f:
        print("SHA256", hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
