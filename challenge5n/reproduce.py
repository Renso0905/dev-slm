"""Reproduce 5M in separate processes and retain independent wall-clock measurements."""

import argparse
import json
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

SCORE = "3729dcd016eb0370ffeefe2f9a846bf5263aee2a7ad2b5c40b5a22ba6adb8980"
ROOT = Path(__file__).resolve().parents[1]


def pinned():
    data = (ROOT / "reports/unified_2m_phase5m.json").read_bytes()
    if sha256(data).hexdigest() != SCORE:
        raise ValueError("5M scorecard drift")
    result = json.loads(data)
    for name, digest in result["source_sha256"].items():
        if sha256((ROOT / "benchmark_v2" / name).read_bytes()).hexdigest() != digest:
            raise ValueError("5M source drift")
    return result


def timed(out, name, *args):
    with (out / (name + ".log")).open("xb") as log:
        start = time.perf_counter()
        subprocess.run(
            [sys.executable, "-B", "-u", "-m", "benchmark_v2." + args[0], *args[1:]],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
        return round(time.perf_counter() - start, 4)


def reproduce(out, old, tok, ck):
    if sys.modules.get("entailment_lab", True) is not None:
        raise ValueError("Use the isolation guard")
    report = pinned()
    out.mkdir(parents=True)
    elapsed = {}
    elapsed["old_replay"] = timed(
        out,
        "old_replay",
        "score",
        tok,
        old,
        "--reference-sha256",
        report["reference"]["completion"]["log"],
        "--initial-sha256",
        report["initial"]["completion"]["log"],
    )
    elapsed["preflight"] = timed(out, "preflight", "audit", tok)
    pins = []
    for mode, extra in (("reference", ()), ("initial", ("--initial", ck, "--device", "cuda"))):
        elapsed[mode] = timed(out, mode, "record", tok, out / mode, *extra)
        done = json.loads((out / mode / "complete.json").read_bytes())
        pins.extend(["--" + mode + "-sha256", done["log"]])
        print(mode, elapsed[mode], done, flush=True)
    elapsed["aggregate"] = timed(out, "aggregate", "score", tok, out, *pins, "--write")
    elapsed["noop"] = timed(out, "noop", "score", tok, out, *pins)
    if pinned() != report:
        raise ValueError("5M changed")
    with (out / "seconds.json").open("x") as f:
        json.dump(elapsed, f, sort_keys=True)
    print(elapsed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "old", "tok", "ck"):
        p.add_argument(key, type=Path)
    reproduce(**vars(p.parse_args()))
