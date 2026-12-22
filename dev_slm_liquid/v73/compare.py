"""Repeat the v7.2 text-only development control on the new export."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v72.compare import NEW, battery_rows, evaluate

from .export import restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "checkpoint", "reference", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    tok = load(args.tokenizer)
    model = restore(args.checkpoint)
    rows = battery_rows(tok)
    prepared = [(rows[n], torch.tensor([tok.encode(r.prompt) for r in rows[n]], device="cuda")) for n in NEW]
    ids = torch.cat([x for _, x in prepared])
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    key = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    if ids.shape != (384, 63) or ref["prompt_sha256"] != key or list(NEW) != ref["panels"] or ref["passes"] != 4:
        raise RuntimeError("Unmatched reference")
    report = dict(
        panels=NEW,
        prompt_sha256=key,
        prompts=384,
        groups=12,
        pairs=192,
        passes=4,
        device="cuda",
        optimizer_updates=0,
        setting="FP32 text only, greedy word then newline. Step zero.",
        results={"v7.3": {model.spec.seed: evaluate(tok, prepared, model, False, "cuda")}},
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
