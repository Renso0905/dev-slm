"""Create a reproducible step-zero bundle. The library and session never enter this file."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load

from .model import V7
from .search import Book, Passage
from .spec import PIN, SCHEMA, Spec


def save_initial(path, spec=Spec()):
    path.parent.mkdir(exist_ok=True, parents=True)
    model = V7.scratch(spec).eval()
    with path.open("xb") as f:
        torch.save(
            dict(
                schema=SCHEMA,
                spec=asdict(spec),
                tokenizer=PIN,
                weights=model.state_dict(),
                step=0,
                ledger=spec.ledger(),
            ),
            f,
        )
    return model


def restore(path, device="cpu"):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["schema"] != SCHEMA or data["tokenizer"] != PIN or data["step"] != 0:
        raise ValueError("Expected v7.0 step-zero export")
    spec = Spec(**data["spec"])
    if spec.ledger() != data["ledger"]:
        raise ValueError("Wrong ledger")
    model = V7.scratch(spec)
    model.load_state_dict(data["weights"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tok = load(args.tokenizer)
    torch.set_num_threads(2)
    original = save_initial(args.output)
    model = restore(args.output)
    x = torch.tensor(tok.encode("The button is", add_bos=True))
    record = Passage("example", tuple(tok.encode("The button is blue.")), "fixture")
    results = []
    for book in (Book(), Book((record,))):
        first = original.probabilities(original(x, len(x) - 1, book))
        again = model.probabilities(model(x, len(x) - 1, book))
        if not torch.equal(first, again):
            raise RuntimeError("Export round-trip mismatch")
        results.append(again[-1])
    if torch.equal(*results):
        raise RuntimeError("Book had no effect on output distribution")
    print(model.spec.count(), "unique parameters. Both reloads exact. Book changed the distribution.")
    with args.output.open("rb") as f:
        print("SHA256", hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
