"""Cross entering history, coherent observations, review and follow-up at fixed ages."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_play import extended_stream
from .interaction_eval import audit_rules
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_matcher import optimizer
from .v63_rescue import EVERY, PIN, snapshot
from .v68b_train import LAST, segment
from .v68d_train import TARGETS
from .v68f_train import JOIN, SOURCE, moments, reconstruct
from .v68g_train import frozen, prepare
from .v68i_train import check_stream, design

PLAN = Path("reports/bi_liquid_v68j_plan.json")
LOCK = "a93f2e2cbee13c97220c78a9e75910b22c0de5600dac4d22c7890aac1a0ee163"
PRIOR = Path("reports/bi_liquid_v68i.json")
PAIRS = ("early", "late")


def plan():
    data = read(PLAN)
    require(sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == LOCK, "Frozen plan drift")
    return data


def codes(width):
    return tuple("".join(v) for v in product("01", repeat=width))


def sources(pair):
    return (pair["transient"], pair["sustained"])


def trajectory(prefix, xs, pair, key):
    start, end = pair["start"], pair["end"]
    require(
        key in codes(4) and len(prefix) == JOIN and end - start == 2 * EVERY and start % EVERY == 0, "Invalid replay"
    )
    p, n, r, f = map(int, key)
    x = torch.cat((prefix, xs[p][JOIN:start], xs[n][start:end], xs[f][end:]))
    x[start + 2 : end : 3] = xs[r][start + 2 : end : 3]
    return x


def hashes(x, pair):
    a, b = pair["start"], pair["end"]
    return dict(full=digest(x), entry=digest(x[JOIN:a]), window=digest(x[a:b]), follow=digest(x[b:]))


def preflight(tokenizer, spec, pin):
    prefixes, _, archive = prepare(tokenizer, pin, frozen())
    tok = load(tokenizer)
    old = design()
    data = {}
    for name, pair in spec["pairs"].items():
        xs = []
        for seed in sources(pair):
            x = extended_stream(tok, seed, review=True, shuffle=False)
            check_stream(x, seed, old, prefixes)
            xs.append(x)
        for key in codes(4):
            path = trajectory(prefixes["672"], xs, pair, key)
            audit_rules(tok, {"single": path})
            require(hashes(path, pair) == pair["paths"][key] and path[:, :, 1:].numel() == TARGETS, "Replay path drift")
        data[name] = xs
    return prefixes["672"], archive["672"][SOURCE], data


def fork(model, state):
    return dict(
        model=_fingerprint(model),
        moments=moments(state),
        cpu=digest(torch.get_rng_state()),
        cuda=digest(torch.cuda.get_rng_state()),
    )


def clock(state, step, n):
    require(
        len(state["state"]) == n and all(int(v["step"]) == step for v in state["state"].values()), "AdamW clock drift"
    )


def branch(folder, source, rows, offset, prior):
    start, state, rng, parent = source
    model = deepcopy(start)
    opt = optimizer(model.core, "control")
    opt.load_state_dict(deepcopy(state))
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state(rng[1])
    n = len(list(model.core.parameters()))
    clock(opt.state_dict(), offset, n)
    require(fork(model, opt.state_dict()) == parent, "Fork restore drift")
    folder.mkdir()
    fps, losses = {}, {}

    def capture(step, loss):
        if loss is None:
            return
        k = str(step)
        fps[k] = snapshot(model, folder / f"{step}.pt")
        losses[k] = loss
        if prior is not None:
            require(fps[k] == prior["hashes"][k] and loss == prior["losses"][k], "Intact replay drift")

    segment(model, opt, rows.cuda(), offset, capture)
    stop = offset + len(rows)
    clock(opt.state_dict(), stop, n)
    require(tuple(map(int, fps)) == tuple(range(offset + EVERY, stop + 1, EVERY)), "Missing snapshot")
    require(moments(state) == parent["moments"] and _fingerprint(start) == parent["model"], "Shared state changed")
    new = opt.state_dict()
    child = fork(model, new)
    info = dict(start=offset, end=stop, batches=digest(rows), parent=parent, child=child, hashes=fps, losses=losses)
    save(folder / "verified.json", info)
    return (model, new, (torch.get_rng_state(), torch.cuda.get_rng_state()), child), info


def validate(pair, nodes, origin, prior):
    stages = {
        1: ("entry", JOIN, pair["start"]),
        3: ("window", pair["start"], pair["end"]),
        4: ("follow", pair["end"], LAST),
    }
    require(set(nodes) == {k for n in stages for k in codes(n)}, "Incomplete tree")
    for key, row in nodes.items():
        kind, a, b = stages[len(key)]
        previous = key[:1] if len(key) == 3 else key[:-1]
        expected = origin if not previous else nodes[previous]["child"]
        require(
            row["parent"] == expected
            and (row["start"], row["end"]) == (a, b)
            and row["child"]["model"] == row["hashes"][str(b)]
            and tuple(map(int, row["hashes"])) == tuple(range(a + EVERY, b + 1, EVERY))
            and row["hashes"].keys() == row["losses"].keys(),
            "Unmatched fork",
        )
        if len(set(key)) == 1:
            ref = prior[str(sources(pair)[int(key[0])])]["672"]
            require(
                all(v == ref[field][t] for field in ("hashes", "losses") for t, v in row[field].items()),
                "Intact control drift",
            )
    for key in codes(4):
        for width, (kind, _, _) in stages.items():
            require(nodes[key[:width]]["batches"] == pair["paths"][key][kind], "Branch batch drift")


def run(a):
    spec = plan()
    pin = read(PIN)["parents"]["1701"]
    prior = read(PRIOR)["records"]
    prefix, source, data = preflight(a.tokenizer, spec, pin)
    print("All 32 training paths matched", flush=True)
    a.out.mkdir(parents=True)
    save(a.out / "plan.json", spec)
    model, state, parent = reconstruct(a, pin, prefix, source)
    torch.manual_seed(spec["seed"])
    origin = fork(model, state)
    require(
        origin == dict(**spec["fork"], model=design()["histories"]["672"]["archived_model_fingerprint"]),
        "Common fork drift",
    )
    root = (model, state, (torch.get_rng_state(), torch.cuda.get_rng_state()), origin)
    trees = {}
    for name, pair in spec["pairs"].items():
        folder = a.out / name
        folder.mkdir()
        nodes = {}
        a0, b = pair["start"], pair["end"]
        for p in codes(1):
            index = int(p)
            ref = prior[str(sources(pair)[index])]["672"]
            xs = data[name]
            entry, nodes[p] = branch(folder / p, root, xs[index][JOIN:a0], JOIN, ref)
            print(name, p, "verified entry", a0, flush=True)
            for nr in codes(2):
                k = p + nr
                window = trajectory(prefix, xs, pair, k + "0")[a0:b]
                mid, nodes[k] = branch(folder / k, entry, window, a0, ref if nr == p * 2 else None)
                for f in codes(1):
                    key = k + f
                    _, nodes[key] = branch(folder / key, mid, xs[int(f)][b:], b, ref if key == p * 4 else None)
                    require(_fingerprint(parent) == pin["parent"], "Reader drift")
                    print(name, key, "verified through", LAST, flush=True)
        validate(pair, nodes, origin, prior)
        trees[name] = nodes
    save(a.out / "verified.json", dict(plan_sha256=LOCK, origin=origin, trees=trees))
    print("Verified 32 paths including four intact controls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "rescue", "replay", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
