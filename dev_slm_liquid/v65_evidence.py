"""Trace scalar evidence writing and the response to its sign across Bi-Liquid BACA stages."""

from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6 import BACA6
from .v6_train import stories
from .v62 import Context6
from .v63_expand import PLAN, controls
from .v63_gain import path
from .v63_matcher import LENGTHS
from .v63_rescue import EVERY, PIN
from .v63_trace import scalar
from .v64_eval import prompts
from .v65 import decode, encode, intervene, readout, score
from .v65_cross import HISTORY
from .v65_gate_eval import probe
from .v65_panels import routes, twin
from .v65_rehearsal import parser
from .v65_seed import ARCHIVE, FOCUS, endpoint, prepare
from .v65_suffix_check import reserve
from .v65_transplant import transplant


def evidence(values, same):
    """Keep the three unweighted individual writes and a within-prompt normalization."""
    outcomes = values[:, 3:60:5]
    require(same.shape == outcomes.shape and bool((same.sum(1) == 3).all()), "Expected three demonstrations")
    selected = outcomes[same].view(-1, 3)
    sd, mean = torch.std_mean(outcomes, dim=1, correction=0)
    normalized = (selected.mean(1) - mean) / sd.clamp_min(1e-6)
    return selected, (normalized * values.size(1) ** 0.5).tanh()


def coding(writes, direction, preference):
    """Forward is +1 in the game. Report a fixed negative-forward convention without fitting signs."""
    raw = writes.mean(1)
    require(torch.equal(direction, -twin(direction)), "Unpaired direction")
    return dict(
        individual=scalar(writes * direction[:, None] < 0),
        negative=scalar(raw * direction < 0),
        forward=scalar(raw[direction > 0]),
        backward=scalar(raw[direction < 0]),
        ordered=scalar((raw - twin(raw)) * direction < 0),
        flips=scalar(raw * twin(raw) < 0),
        prefers_negative=scalar(preference * direction < 0),
        aligned=scalar(raw * preference > 0),
    )


def counts(hit):
    return dict(words=int(hit.sum()), pairs=int(hit.view(-1, 2).all(1).sum()), groups=int(hit.view(-1, 8).all(1).sum()))


@torch.inference_mode()
def measure(model, ids, labels, direction, detail=False):
    writes, preference, answers = [], [], {}
    for i in range(0, len(labels), 96):
        sl = slice(i, i + 96)
        x, target = ids[sl], labels[sl]
        out, f, values, p, _ = encode(model, x, False)
        same = routes(x)[0]
        selected, normalized = evidence(values, same)
        writes.append(selected)
        mask = torch.zeros_like(p)
        mask[:, 3:60:5] = same / 3
        c = readout(values, mask)
        unit = torch.ones_like(c)
        plus, minus = (score(intervene(model, out, f, t), target) for t in (unit, -unit))
        preference.append(plus[:, 2] - minus[:, 2])
        logits = {"corrected": intervene(model, out, f, c)}
        if detail:
            logits.update(
                natural=decode(model, out),
                reversed=intervene(model, out, f, -c),
                normalized=intervene(model, out, f, normalized),
                unit_sign=intervene(model, out, f, c.sign()),
            )
        for key, y in logits.items():
            answers.setdefault(key, []).append(y.argmax(1) == target)
    return dict(
        **coding(torch.cat(writes), direction, torch.cat(preference)),
        **{k: counts(torch.cat(v)) for k, v in answers.items()},
    )


def restored(memory, folder, seed, reader, final, *, fine=False):
    pin = read(PIN)["parents"][str(reader)]["paired"][str(seed)]
    manifest = read(folder / "verified.json")
    hashes = manifest["hashes"]
    last = LENGTHS["rehearsal"]
    steps = set(range(0, last + 1, EVERY))
    if fine:
        steps.update(range(1344, 1441, 4))
    require(
        manifest["reader"] == reader
        and manifest["seed"] == seed
        and manifest["stream"] == pin["streams"]["rehearsal"]
        and hashes["0"] == pin["start"]
        and hashes[str(last)] == final
        and list(map(int, hashes)) == sorted(steps),
        "Rehearsal provenance drift",
    )
    for step, fp in hashes.items():
        if fine and not 1344 <= int(step) <= 1440:
            continue
        small = BACA6.build(memory, "3M")
        small.neural.core.load_state_dict(
            torch.load(folder / f"{step}.pt", map_location="cpu", weights_only=True), strict=True
        )
        require(small.metadata()["fingerprint"] == fp, "Replay checkpoint drift")
        yield step, Context6.expand(small, "depth")


def check(row, old):
    require(all(v == old["scores"]["oracle"][k] for k, v in row["corrected"].items()), "Corrected replay drift")


def trace_one(a, ref, archive, history, reader, seed, index, inputs, labels, direction):
    def load_stage(stage):
        old = ref["records"]["control" if stage in LENGTHS else stage][index]
        require((old["reader"], old["seed"]) == (reader, seed), "Stage order drift")
        system, fp = endpoint(a, stage, seed, reader, old, history)
        require(fp == archive[stage][str(seed)]["fingerprint"], "Wrong stage")
        return system

    small = load_stage("rehearsal")
    final = archive["rehearsal"][str(seed)]["fingerprint"]
    early, stages = {}, {}
    for step, system in restored(small.memory, a.replay / str(seed), seed, reader, final):
        row = measure(path(system, 5).eval().cuda(), inputs["held"], labels, direction)
        early[step] = row
        if int(step) % 384 == 0:
            print(seed, step, row["negative"], row["aligned"], row["corrected"]["groups"], flush=True)
    check(early[str(LENGTHS["rehearsal"])], archive["rehearsal"][str(seed)]["archive"])
    for stage in (*LENGTHS, "control", "copy", "both", "remap"):
        system = small if stage == "rehearsal" else load_stage(stage)
        model = path(system, 5).eval()
        before = _fingerprint(model)
        model.cuda()
        row = measure(model, inputs["held"], labels, direction, True)
        check(row, archive[stage][str(seed)]["archive"])
        if stage == "rehearsal":
            require(all(row[k] == v for k, v in early[str(LENGTHS[stage])].items()), "Rehearsal probe drift")
        if stage == "remap":
            for panel in ("familiar", "new"):
                row[panel] = measure(model, inputs[panel], labels, direction, True)
        require(_fingerprint(model.cpu()) == before, "Changed during probe")
        if stage == "remap":
            # Identical intervention at every position with a visible pair. No evaluator masks.
            for key, weight in (("positive", 0.25), ("negative_gain", -0.25)):
                m = transplant(model, torch.tensor([0.0, weight, 0.0, 0.0])).cuda()
                row[key] = {}
                for panel, x in inputs.items():
                    result, _ = probe(m, x, labels)
                    row[key][panel] = {k: result[k] for k in ("words", "pairs", "groups")}
        stages[stage] = row
        print(seed, stage, row["negative"], row["aligned"], row["corrected"]["groups"], flush=True)
    return dict(seed=seed, reader=reader, early=early, stages=stages)


def development_panels(a, ref):
    panels, labels, direction = prepare(a, ref)
    tok = load(a.tokenizer)
    train, _, new = reserve(tok, stories(tok, a.cache, confirmation=True)[0])
    extra, other = prompts(tok, train, new)
    require(
        torch.equal(labels.cpu(), other)
        and digest(extra["held"]) == read(Path("reports/bi_liquid_v65_suffix.json"))["prompts"],
        "Panel drift",
    )
    inputs = dict(familiar=panels["archive"][0].cuda(), held=panels["archive"][1].cuda(), new=extra["held"].cuda())
    return inputs, labels, direction


def run(a):
    ref = read(ARCHIVE)
    archive = read(HISTORY)["records"]
    inputs, labels, direction = development_panels(a, ref)
    history = controls(a.rescue)
    for i in sorted(range(len(PLAN)), key=lambda i: (PLAN[i][1] != FOCUS, PLAN[i][1])):
        reader, seed = PLAN[i]
        dest = a.replay / str(seed) / "evidence.json"
        if a.seed and seed not in a.seed:
            continue
        require(not dest.exists(), "Existing trace")
        result = trace_one(a, ref, archive, history[i], reader, seed, i, inputs, labels, direction)
        save(dest, result)


def arguments():
    p = parser()
    for key in ("cache", "control", "trials"):
        p.add_argument(key, type=Path)
    return p


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--seed", nargs="+", type=int, choices=[s for _, s in PLAN])
    run(p.parse_args())
