"""Reproduce a fresh public 5S evidence folder. Never alter tracked files or run an optimizer."""

import argparse
import json
from pathlib import Path

import torch

from benchmark_v2.access import tokenizer
from benchmark_v2.record import INITIAL, sha
from challenge5n.probes import require

from . import analysis, capture, challenge, crowd, exposure, final, limits, pressure, report


def write(path, record):
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, allow_nan=False, sort_keys=True)


def reproduce(tok_path, ck, index, workshop, out):
    analysis.design()
    require(sha(ck) == INITIAL and torch.cuda.is_available(), "Pinned initialization and CUDA required")
    tok = tokenizer(tok_path)
    out.mkdir(parents=True, exist_ok=False)
    pins = []
    for name, checkpoint in (("reference", None), ("initial", ck)):
        capture.run(tok_path, out / name, checkpoint)
        pins.append(report.read(out / name / "complete.json")["log"])
    write(out / "challenge.json", challenge.challenge(out, tok_path, pins[0]))
    for phase in (0, 1):
        for label, call in (
            (("pressure", "repeat")[phase], pressure.exercise),
            (("crowd", "crowd2")[phase], crowd.compare),
            (("final", "final2")[phase], final.stress),
            (("limits", "limits2")[phase], limits.run),
            (("exposure", "second")[phase], lambda t: exposure.scan(t, index, workshop)),
        ):
            write(out / (label + ".json"), call(tok))
    output = report.report(out, tok_path, ck, *pins)
    write(out / "scorecard.json", output)
    print(sha(out / "scorecard.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tok_path", "ck", "index", "workshop", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    reproduce(**vars(args))
