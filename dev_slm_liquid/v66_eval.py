"""Score the four short Bi-Liquid BACA remapping checkpoints against their full continuations."""

from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import UPDATES, stories
from .v62 import Context6
from .v63_audit import HISTORY, evaluate, panels
from .v63_expand import PLAN
from .v63_expand_eval import scores
from .v63_gain import path
from .v64_curriculum import cues, ranked_words
from .v64_eval import DEPTH
from .v64_train import PIN_64, label
from .v65 import intervene
from .v65_align import adapt, base_digest
from .v65_evidence import counts, development_panels, measure
from .v65_gate_eval import paired, probe
from .v65_seed import ARCHIVE, FOCUS, capture, directions, rearrange
from .v65_suffix_check import reserve
from .v65_transplant import transplant
from .v66_train import GAIN, PRIMARY, SHORT, parser
from .wheels import symbols

EVIDENCE = Path("reports/bi_liquid_v65_evidence.json")
FRESH_SEED = 6601


def unseen(ranked, train, held, new):
    used = torch.cat((train, held, new))
    pool = torch.tensor(ranked[len(used) : len(used) + 100])
    require(len(pool.unique()) == 100 and not torch.isin(pool, used).any(), "Overlapping or incomplete fresh pool")
    return pool


def prepare(a):
    tok = load(a.tokenizer)
    text, stories_held = stories(tok, a.cache, confirmation=True)
    reference = read(HISTORY)
    require(digest(stories_held["fresh"]) == reference["held"]["fresh"], "Story panel drift")
    standard = (tok, stories_held, *panels(tok, stories_held, reference), DEPTH)
    inputs, labels, direction = development_panels(a, read(ARCHIVE))
    pool = unseen(ranked_words(tok, text), *reserve(tok, text))
    _, fresh = rearrange(inputs["familiar"].cpu(), cues(tok)[:4], pool, seed=FRESH_SEED)
    require(
        torch.equal(directions(fresh, symbols(tok)[0]), direction.cpu()) and not (fresh == labels.cpu()[:, None]).any(),
        "Unpaired questions",
    )
    inputs["fresh"] = fresh.cuda()
    require(
        len(torch.unique(torch.cat([v.cpu() for v in inputs.values()]), dim=0)) == len(inputs) * len(labels),
        "Repeated question",
    )
    return standard, inputs, labels, direction, pool


def checkpoints(a, reader, seed, plan):
    folder = a.out / str(seed)
    run = read(folder / "verified.json")
    system = Context6.load(a.trials / f"{label(seed, 'remap')}.pt")
    ref = read(ARCHIVE)["records"]["remap"]
    old = next(row for row in ref if row["seed"] == seed)
    require(
        run["reader"] == reader == old["reader"] == system.metadata()["seed"]
        and run["seed"] == seed == plan["training_seed"]
        and all(v == plan[k] for k, v in run["plan"].items())
        and old["fingerprint"] == run["hashes"][str(UPDATES)],
        "Checkpoint provenance drift",
    )
    for step in (UPDATES, PRIMARY, *(s for s in SHORT if s != PRIMARY)):
        if step != UPDATES:
            system.neural.adapted().load_state_dict(
                torch.load(folder / f"{step}.pt", map_location="cpu", weights_only=True), strict=True
            )
        fp = system.metadata()["fingerprint"]
        require(fp == run["hashes"][str(step)], "Wrong snapshot")
        yield step, path(system, 5).eval(), fp


@torch.inference_mode()
def corrected(model, ids, labels):
    hits = []
    for i in range(0, len(labels), 96):
        sl = slice(i, i + 96)
        out, f, _, c = capture(model, ids[sl])
        hits.append(intervene(model, out, f, c).argmax(1) == labels[sl])
    return counts(torch.cat(hits))


def verify(row, seed, step, history):
    if step == UPDATES:
        ref = history["records"][str(seed)]["stages"]["remap"]
        require(
            row["corrected"]["held"] == ref["corrected"] and row["corrected"]["new"] == ref["new"]["corrected"],
            "Corrected score drift",
        )
        for panel in ("familiar", "held", "new"):
            old = ref if panel == "held" else ref[panel]
            for key, prior in (("native", old["natural"]), ("gated", ref["positive"][panel])):
                require(all(row[key][panel][k] == v for k, v in prior.items()), "Endpoint score drift")
    if seed == FOCUS:
        ref = history["remap"][str(step)]
        require(
            row["corrected"]["held"] == ref["corrected"]
            and row["corrected"]["new"] == ref["new"]["corrected"]
            and row["gated"]["familiar"]["groups"] == ref["gated_familiar"]
            and row["gated"]["new"]["groups"] == ref["gated_new"]
            and all(row[k]["held"][name] == v for k in ("native", "gated") for name, v in ref[k].items()),
            "6302 trajectory drift",
        )


def score_checkpoint(base, fp, standard, inputs, labels, direction, baseline=None):
    """Score both paths and keep per-group outcomes for paired duration or curriculum comparisons."""
    expected = _fingerprint(base)
    row = dict(fingerprint=fp)
    base.cuda()
    diag = measure(base, inputs["held"], labels, direction)
    row["aligned"] = diag["aligned"]
    row["corrected"] = dict(held=diag["corrected"], **{k: corrected(base, inputs[k], labels) for k in ("new", "fresh")})
    base.cpu()
    masks = {}
    for arm in ("native", "gated"):
        model = (
            adapt(base, "joint").requires_grad_(False)
            if arm == "native"
            else transplant(base, torch.tensor([0.0, GAIN, 0.0, 0.0]))
        )
        before = _fingerprint(model)
        arm_scores = dict(standard=scores(evaluate(model, *standard)[0]))
        model.cuda()
        for key, x in inputs.items():
            r, solved = probe(model, x, labels)
            masks[arm, key] = solved
            arm_scores[key] = {k: r[k] for k in ("words", "pairs", "groups")}
            arm_scores[key].update(paired(solved if baseline is None else baseline[arm, key], solved))
            if key == "held":
                row["mass"] = r["match"]
        require(
            _fingerprint(model.cpu()) == before and base_digest(model) == expected == _fingerprint(base),
            "Weights changed",
        )
        row[arm] = arm_scores
    return row, masks


def score_seed(a, reader, seed, plan, standard, inputs, labels, direction):
    baseline, results = None, {}
    history = read(EVIDENCE)
    for step, base, fp in checkpoints(a, reader, seed, plan):
        print("Scoring", seed, step, flush=True)
        row, solved = score_checkpoint(base, fp, standard, inputs, labels, direction, baseline)
        if step == UPDATES:
            baseline = solved
        verify(row, seed, step, history)
        results[step] = row
        print(
            seed,
            step,
            "gated",
            *[row["gated"][k]["groups"] for k in inputs],
            "corrected",
            row["corrected"]["held"]["groups"],
            row["gated"]["standard"],
            flush=True,
        )
    return dict(reader=reader, seed=seed, steps=results)


def run(a):
    require(not a.report.exists(), "Existing report")
    manifest = read(a.out / "plan.json")
    require(
        manifest == dict(steps=[*SHORT, UPDATES], primary=PRIMARY, gain=GAIN, seeds=[list(p) for p in PLAN]),
        "Plan drift",
    )
    standard, inputs, labels, direction, pool = prepare(a)
    records = {}
    for (reader, seed), pin in zip(PLAN, read(PIN_64)["seeds"], strict=True):
        dest = a.out / str(seed) / "scores.json"
        plan = pin["arms"]["remap"]
        row = score_seed(a, reader, seed, plan, standard, inputs, labels, direction)
        save(dest, row)
        records[seed] = row
    save(
        a.report,
        dict(
            plan=manifest,
            depth=DEPTH,
            input_gain=0.625,
            fresh_seed=FRESH_SEED,
            fresh_pool=digest(pool),
            prompts={k: digest(v.cpu()) for k, v in inputs.items()},
            labels=digest(labels.cpu()),
            records=records,
        ),
    )


if __name__ == "__main__":
    p = parser()
    p.add_argument("report", type=Path)
    run(p.parse_args())
