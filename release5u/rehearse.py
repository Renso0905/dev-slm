"""Frozen execution of the production batching, forward, validation, journal and restore path."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from curriculum5q.allocation import check
from dev_slm.train.development import digest
from readiness5t.boundary import attempt, frozen, restore_model
from readiness5t.contract import isolated, read
from readiness5t.report import REPORT

from .driver import dispatch, stage
from .image import Image
from .journal import Position, append
from .policy import configure, policy, scope
from .storage import resume, save


def exercise(root, corpus, ck, contract, expected):
    denied = {
        action: attempt(lambda action=action: dispatch(SimpleNamespace(action=action)), PermissionError)
        for action in ("start", "resume", "finalize")
    }
    (root / "journal.jsonl").touch()
    machine = restore_model(ck)

    def guard():
        check(policy()["phase6"] == "hold" and contract["mode"] == "frozen", "Frozen review only")

    pos = Position()
    first = save(root, machine, pos, contract, None)
    records = []
    for u in range(1, 32):
        event = stage(corpus, machine, pos, contract, guard)
        check(event["delivery"] == expected[u - 1], "Different delivery")
        pos = append(root, pos, event, corpus.allocation, contract)
        records.append(event["health"])
        print(u, event["health"]["loss"], flush=True)
    check(event["validation"] == read(REPORT)["frozen"]["monitor"], "Ordinary monitor drift")
    pin = save(root, machine, pos, contract, first)
    test = stage(corpus, machine, pos, contract, guard)
    check(test["delivery"] == expected[31], "Next delivery drift")
    del machine
    machine = restore_model(ck)

    def load(c=contract, address=pin):
        return resume(root, machine, corpus.allocation, c, address)

    denied["old_pin"] = attempt(lambda: load(address=first), ValueError)
    for key, bad in (("mode", "production"), ("image", "other"), ("width", 4), ("plan", "other"), ("monitor", {})):
        denied[key] = attempt(lambda key=key, bad=bad: load(dict(contract, **{key: bad})), ValueError)
    path = root / "journal.jsonl"
    original = path.read_bytes()
    corrupt = original.replace(b'"physical":32768', b'"physical":32767', 1)
    check(original != corrupt, "No mutation")
    path.write_bytes(corrupt)
    denied["journal"] = attempt(load, ValueError)
    check(path.read_bytes() == corrupt, "Mutated after rejection")
    path.write_bytes(original + b'{"torn":')
    recovered = load()
    check(path.read_bytes() == original and recovered.record() == pos.record(), "Restore drift")
    again = stage(corpus, machine, recovered, contract, guard)
    check(again == test, "Next forward changed")
    frozen(machine)
    return dict(
        contract=digest(contract),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        committed=pos.cursor.update,
        totals=pos.totals,
        validation=event["validation"],
        weights=pos.weights,
        journal=pos.chain,
        health=digest(records),
        next=digest(test),
        preview=32,
        identical=True,
        denied=denied,
        optimizer_steps=0,
        training_authorized=False,
    )


if __name__ == "__main__":
    isolated()
    parser = argparse.ArgumentParser()
    for name in ("image", "tok", "ck", "stream", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    c = dict(scope(), mode="frozen")
    configure(c)
    corpus = Image(args.image, args.tok, c["image"])
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        result = exercise(Path(tmp), corpus, args.ck, c, read(args.stream))
    check(dict(scope(), mode="frozen") == c, "Stack changed during rehearsal")
    print(result["denied"], result["validation"])
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True)
