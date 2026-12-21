"""Compare corrected evidence to causal retrieval and localize the rehearsal transition."""

from itertools import product
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v6_train import UPDATES
from .v62 import Context6
from .v63_expand import PLAN, controls, restore
from .v63_gain import path
from .v63_rescue import EVERY
from .v64_train import label
from .v65 import encode, intervene, readout
from .v65_align_eval import natural
from .v65_cross import HISTORY
from .v65_evidence import arguments, counts, development_panels, measure
from .v65_panels import routes
from .v65_seed import ARCHIVE, FOCUS
from .v65_transplant import transplant


def retrieval(a, root, inputs, labels, direction):
    folder = root / "remap"
    hashes = read(folder / "verified.json")["hashes"]
    system = Context6.load(a.trials / f"{label(FOCUS, 'remap')}.pt")
    final = read(HISTORY)["records"]["remap"][str(FOCUS)]["fingerprint"]
    require(system.metadata()["fingerprint"] == final == hashes[str(UPDATES)], "Remap endpoint drift")
    result = {}
    for step in range(UPDATES, -1, -EVERY):
        if step != UPDATES:
            state = torch.load(folder / f"{step}.pt", map_location="cpu", weights_only=True)
            system.neural.adapted().load_state_dict(state, strict=True)
        require(_fingerprint(system.neural) == hashes[str(step)], "Remap snapshot drift")
        model = path(system, 5).eval()
        row = {}
        for setting, gain in (("native", 0.0), ("gated", 0.25)):
            m = transplant(model, torch.tensor([0.0, gain, 0.0, 0.0])).cuda()
            observed = natural(m, inputs["held"], labels)
            row[setting] = {k: observed[k] for k in ("words", "pairs", "groups")}
            row["mass"] = observed["match"]
            if setting == "gated":
                for panel in ("new", "familiar"):
                    row[f"gated_{panel}"] = natural(m, inputs[panel], labels)["groups"]
        row["new"] = measure(model.cuda(), inputs["new"], labels, direction)
        model.cpu()
        print(step, row["gated"]["groups"], row["gated_new"], row["new"]["corrected"]["groups"], flush=True)
        result[str(step)] = row
    return result


@torch.inference_mode()
def cross(models, inputs, labels):
    """Change the final evidence features, write projection and recipient independently."""
    cases = list(product(models, repeat=3))
    hits = {case: [] for case in cases}
    for i in range(0, len(labels), 96):
        x = inputs[i : i + 96]
        mask = torch.zeros_like(x, dtype=torch.float32)
        mask[:, 3:60:5] = routes(x)[0] / 3
        features, states = {}, {}
        for k, m in models.items():

            def capture(module, args, key=k):
                features[key] = args[0]

            handle = m.core.base.write.register_forward_pre_hook(capture)
            try:
                out, query, values, _, _ = encode(m, x, False)
            finally:
                handle.remove()
            states[k] = out, query
            require(torch.equal(m.core.base.write(features[k]).squeeze(-1), values), "Feature capture drift")
        for f, w, r in cases:
            values = models[w].core.base.write(features[f]).squeeze(-1)
            logits = intervene(models[r], *states[r], readout(values, mask))
            hits[f, w, r].append(logits.argmax(1) == labels[i : i + 96])
    return {".".join(case): counts(torch.cat(v)) for case, v in hits.items()}


def run(a):
    require(not a.report.exists(), "Existing report")
    root = a.replay / str(FOCUS)
    archive = read(ARCHIVE)
    inputs, labels, direction = development_panels(a, archive)
    remap = read(root / "remap.json")
    for step, row in retrieval(a, root, inputs, labels, direction).items():
        remap[step].update(row)
    records = {}
    for reader, seed in PLAN:
        record = read(a.replay / str(seed) / "evidence.json")
        require((record["seed"], record["reader"]) == (seed, reader), "Unpaired trace")
        records[seed] = record
    ref = records[FOCUS]["stages"]["remap"]
    last = remap[str(UPDATES)]
    require(
        all(ref["new"][k] == v for k, v in last["new"].items())
        and last["gated_new"] == ref["positive"]["new"]["groups"],
        "Disjoint replay drift",
    )
    require(
        remap[str(UPDATES)]["native"] == ref["natural"] and remap[str(UPDATES)]["gated"] == ref["positive"]["held"],
        "Retrieval replay drift",
    )
    fine = read(root / "fine.json")
    source = next(r for r in controls(a.rescue) if r["seed"] == FOCUS)
    small = restore(a.root, a.rescue, source)
    hashes = read(root / "verified.json")["hashes"]
    models = {}
    for k, step in (("early", "1344"), ("late", "1440")):
        small.neural.core.load_state_dict(
            torch.load(root / f"{step}.pt", map_location="cpu", weights_only=True), strict=True
        )
        require(small.metadata()["fingerprint"] == hashes[step], "Wrong boundary checkpoint")
        models[k] = path(Context6.expand(small, "depth"), 5).eval()
    for model in models.values():
        model.cuda()
    swaps = cross(models, inputs["held"], labels)
    for k, step in (("early", "1344"), ("late", "1440")):
        require(swaps[".".join([k] * 3)] == fine[step]["corrected"], "Boundary score drift")
    save(
        a.report,
        dict(
            prompts=archive["prompts"], labels=archive["labels"], records=records, fine=fine, remap=remap, swaps=swaps
        ),
    )
    print("Boundary swaps", swaps, flush=True)


if __name__ == "__main__":
    p = arguments()
    p.add_argument("report", type=Path)
    run(p.parse_args())
