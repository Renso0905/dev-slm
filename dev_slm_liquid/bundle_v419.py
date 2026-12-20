"""Export the v4.1.9 lexical extension with each immutable v4.1.8 backbone (#60)."""

import argparse
import hashlib
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from . import bundle_v418
from .language_v418 import PREFIX
from .relations_v419 import PredicateReader, fit
from .study_v412 import SEEDS
from .supplied import TOKENIZER, load

SCHEMA = "baca-v419-inference-1"


def install(model, tensors):
    if model.training or hasattr(model.cell.binding.walk, "predicates"):
        raise ValueError("Expected a frozen v4.1.8 reader")
    table = PredicateReader(**tensors)
    walk = model.cell.binding.walk
    entries = model.counts()["inference_total"] + sum(t.numel() for mod in (walk.stories, table) for t in mod.buffers())
    if entries >= 2_500_000:
        raise ValueError("Exceeded v4.1.9 budget")
    walk.predicates = table.eval()
    return entries


def load_bundle(path, *, device="cpu", control=False):
    data = torch.load(path, map_location="cpu", weights_only=True)
    base = data["baseline"]
    if (
        data["schema"] != SCHEMA
        or data["mode"] != ("shuffled" if control else "stories")
        or base["schema"] != bundle_v418.SCHEMA
        or base["tokenizer"] != TOKENIZER
        or base["seed"] not in SEEDS
        or (not control and data["source"] != base["language"]["stats"]["fingerprint"])
    ):
        raise ValueError("Wrong v4.1.9 bundle")
    model = bundle_v418.restore_bundle(base)
    entries = install(model, data["predicates"])
    if entries != data["entries"] or _fingerprint(model) != data["fingerprint"]:
        raise ValueError("Changed v4.1.9 inference state")
    return model.to(device).eval()


def export(root, out, tok, mode):
    if mode not in ("stories", "shuffled"):
        raise ValueError("Unknown source")
    language = torch.load(root / f"{mode}.pt", map_location="cpu", weights_only=True)
    stats = language["stats"]
    digest = hashlib.sha256(language["keys"].numpy().tobytes() + language["vectors"].numpy().tobytes()).hexdigest()
    if stats["prefix"] != PREFIX or stats["mode"] != mode or digest != stats["fingerprint"]:
        raise ValueError("Changed story exposure")
    predicates = fit(tok, language)
    arm = "v419" if mode == "stories" else "shuffled"
    for seed in SEEDS:
        base = torch.load(root / str(seed) / "v418.pt", map_location="cpu", weights_only=True)
        if (
            base["seed"] != seed
            or not torch.equal(base["language"]["keys"], language["keys"])
            or (mode == "stories" and base["language"]["stats"] != stats)
        ):
            raise ValueError("Unmatched source or seed")
        model = bundle_v418.restore_bundle(base)
        entries = install(model, predicates)
        data = dict(
            schema=SCHEMA,
            mode=mode,
            baseline=base,
            predicates=predicates,
            source=stats["fingerprint"],
            entries=entries,
            fingerprint=_fingerprint(model),
        )
        dest = out / str(seed) / f"{arm}.pt"
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("xb") as f:
            torch.save(data, f)
        restored = load_bundle(dest, control=mode == "shuffled")
        if _fingerprint(restored) != data["fingerprint"]:
            raise ValueError("Cannot reproduce export")
        print(dest, seed, entries, data["fingerprint"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tokenizer = load(args.tokenizer)
    for language_mode in ("stories", "shuffled"):
        export(args.root, args.out, tokenizer, language_mode)
