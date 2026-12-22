"""Exchange four signed retrieval weights between 6302 and each original remapped peer."""

from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_audit import HISTORY, evaluate, panels
from .v63_expand import PLAN
from .v63_expand_eval import scores
from .v64_eval import DEPTH
from .v65_align import adapt, base_digest, parser
from .v65_align_eval import restore
from .v65_gate import originals
from .v65_gate_eval import experiment, paired, probe
from .v65_seed import FOCUS

GATE = Path("reports/bi_liquid_v65_gate.json")
SEEDS = tuple(sorted(seed for _, seed in PLAN))


def donors(receiver):
    require(receiver in SEEDS, "Unknown receiver")
    peers = tuple(seed for seed in SEEDS if seed != FOCUS) if receiver == FOCUS else (FOCUS,)
    return (receiver, *peers)


def variants(receiver, vectors, partial):
    for donor in donors(receiver):
        if donor == receiver or not partial:
            yield donor, "all", vectors[donor]
            if partial:
                pair_only = torch.zeros_like(vectors[receiver])
                pair_only[1] = vectors[receiver][1]
                yield donor, "pair_only", pair_only
                yield donor, "without_pair", vectors[receiver] - pair_only
            continue
        own, other = vectors[receiver], vectors[donor]
        pair, rest = own.clone(), other.clone()
        pair[1], rest[1] = other[1], own[1]
        yield donor, "pair", pair
        yield donor, "rest", rest


@torch.no_grad()
def transplant(base, signed):
    require(signed.shape == (4,) and signed.dtype == torch.float32 and bool(signed.isfinite().all()), "Invalid weights")
    model = adapt(base, "gated").requires_grad_(False)
    model.core.adapter.signed.copy_(signed)
    return model


def sources(a, archived, previous):
    bases, vectors, refs = {}, {}, {}
    for key, ref, base in originals(a, archived):
        seed = ref["seed"]
        row = previous["records"][key]
        model, info = restore(base, ref["fingerprint"], a.dest, key, "gated")
        signed = model.core.adapter.signed.detach().clone()
        require(
            row["seed"] == seed
            and row["source"] == ref["fingerprint"]
            and info == row["gated"]["info"]
            and info["signed"] == signed.tolist()
            and info["parameters"] == 4,
            "Gated checkpoint drift",
        )
        bases[seed], vectors[seed], refs[seed] = base, signed, row
    require(tuple(sorted(bases)) == SEEDS, "Missing original model")
    return bases, vectors, refs


def run(a):
    require(not a.report.exists(), "Existing scorecard")
    header, archived, inputs, labels, tok, stories_held, _ = experiment(a)
    previous = read(GATE)
    require(all(previous[k] == v for k, v in header.items()), "Changed experiment")
    bases, vectors, refs = sources(a, archived, previous)
    primary, orders = panels(tok, stories_held, read(HISTORY))
    records = {}
    for receiver in SEEDS:
        base = bases[receiver]
        expected = _fingerprint(base)
        own = refs[receiver]["gated"]
        baseline = {}
        for donor, part, signed in variants(receiver, vectors, a.partial):
            model = transplant(base, signed)
            fingerprint = _fingerprint(model.core.adapter)
            require(torch.equal(model.core.adapter.signed, signed) and base_digest(model) == expected, "Swap drift")
            if part == "all":
                require(fingerprint == refs[donor]["gated"]["info"]["fingerprint"], "Donor drift")
            result = dict(receiver=receiver, donor=donor)
            if not a.partial or part == "pair_only":
                result["standard"] = scores(evaluate(model, tok, stories_held, primary, orders, DEPTH)[0])
                if receiver == donor and part == "all":
                    require(result["standard"] == own["standard"], "Standard replay drift")
            model.cuda()
            for panel, x in inputs.items():
                r, solved = probe(model, x, labels)
                require(
                    all(r[k] == own[panel][k] for k in ("mean_gate", "closed", "full", "match")), "Receiver gate drift"
                )
                if receiver == donor and part == "all":
                    require(all(v == own[panel][k] for k, v in r.items()), "Control replay drift")
                    baseline[panel] = solved
                metrics = ("words", "pairs", "groups") if a.partial else ("words", "pairs", "groups", "by_alphabet")
                result[panel] = {k: r[k] for k in metrics}
                result[panel].update(paired(baseline[panel], solved))
            require(
                base_digest(model.cpu()) == expected == _fingerprint(base)
                and _fingerprint(model.core.adapter) == fingerprint
                and model.core.gate.enabled,
                "Frozen weights or gate changed",
            )
            name = f"r{receiver}.d{donor}"
            if a.partial:
                name += f".{part}"
                result.update(part=part, signed=signed.tolist())
            records[name] = result
            print(name, *[result[k]["groups"] for k in inputs], result.get("standard", ""), flush=True)
    provenance = {
        str(s): dict(
            reader=r["reader"],
            source=r["source"],
            adapter=r["gated"]["info"]["fingerprint"],
            signed=vectors[s].tolist(),
        )
        for s, r in refs.items()
    }
    save(a.report, dict(**header, focus=FOCUS, sources=provenance, records=records))


if __name__ == "__main__":
    p = parser()
    p.add_argument("report", type=Path)
    p.add_argument(
        "--partial", action="store_true", help="Swap the two-token weight and its complement separately on cue panels"
    )
    run(p.parse_args())
