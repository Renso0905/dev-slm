"""Evaluate the matcher-by-stream cross with the frozen v6.5 probes."""

from collections import defaultdict
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .balance_report import LIVE
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .study_efficiency import parent
from .v5_report import read
from .v6 import BACA6
from .v6_train import POSITIONS
from .v62 import Context6
from .v63_gain import path
from .v63_matcher import LENGTHS, TARGETS
from .v63_rescue import EVERY, PIN
from .v64_train import PIN_64, label
from .v65 import decode, encode, intervene, readout, score, summarize
from .v65_cross import HISTORY, READER, SEEDS, cells, parser, stage_model, tag
from .v65_panels import routes
from .v65_routing import coding
from .v65_seed import ARCHIVE, prepare


@torch.inference_mode()
def probe(model, views, labels, sign):
    batches = defaultdict(list)
    reads, plus, minus = [], [], []
    for i in range(0, len(labels), 96):
        sl = slice(i, i + 96)
        x, y = (v[sl].to(labels.device) for v in views)
        targets = labels[sl]
        out, q, writes, p, _ = encode(model, y, False)
        same, _ = routes(y)
        oracle = torch.zeros_like(p)
        oracle[:, 3:60:5] = same / 3
        c = readout(writes, oracle)
        reads.append(c)
        batches["mass"].append((p[:, 3:60:5] * same).sum(1))
        original, local, values, attention, _ = encode(model, x, False)
        batches["familiar"].append(score(decode(model, original), targets))
        batches["natural"].append(score(decode(model, out), targets))
        batches["oracle"].append(score(intervene(model, out, q, c), targets))
        # Follow-up after observing an apparent sign reversal. Keep the prefix and query fixed.
        batches["invert_oracle"].append(score(intervene(model, out, q, -c), targets))
        batches["invert_natural"].append(score(intervene(model, out, q, -readout(writes, p)), targets))
        batches["invert_familiar"].append(
            score(intervene(model, original, local, -readout(values, attention)), targets)
        )
        unit = torch.ones_like(c)
        plus.append(score(intervene(model, out, q, unit), targets))
        minus.append(score(intervene(model, out, q, -unit), targets))
    keys = torch.arange(4, device=labels.device).repeat_interleave(2).repeat(len(labels) // 8)
    result = summarize(batches, 8)
    result["code"] = coding(torch.cat(reads), sign, torch.cat(plus), torch.cat(minus), keys)
    return result


def contrasts(table):
    """Conditional differences and interaction, with seed 6301 as the reference."""
    a, b = SEEDS
    aa, ab = table[tag(a, a)], table[tag(a, b)]
    ba, bb = table[tag(b, a)], table[tag(b, b)]
    return dict(matcher={a: ba - aa, b: bb - ab}, stream={a: ab - aa, b: bb - ba}, interaction=(bb - ab) - (ba - aa))


def stage_hashes(a, init, stream, history):
    group = read(PIN)["parents"][str(READER)]
    if init == stream:
        return {k: history[k][str(init)]["fingerprint"] for k in LENGTHS}
    folder = a.out / tag(init, stream)
    first = read(folder / "initial.json")
    complete = read(folder / "complete.json")
    require(
        (first["init"], first["stream"]) == (init, stream)
        and first["hashes"] == group["paired"][str(stream)]["streams"],
        "Wrong cross",
    )
    require(complete["targets"] == TARGETS and complete["protected"] == LIVE, "Incomplete 3M training")
    require(abs(first["first"]["match"] - group["cross"][str(init)]["match"]) < 1e-6, "Matcher replay drift")
    return complete["stages"]


def monitor(a, init, stream, stage, fp):
    folder = a.rescue / f"{init}.control" if init == stream else a.out / tag(init, stream)
    log = read(folder / f"{stage}.json")
    require(log["fingerprint"] == fp and len(log["traces"]) * EVERY == LENGTHS[stage], "Trace drift")
    end = log["traces"][-1]
    return {key: end[key] for key in ("match", "groups", "correct")}


def check_replay(a, frozen, seed, fp):
    folder = a.out / tag(seed, seed)
    log = read(folder / "rehearsal.json")
    require(log["fingerprint"] == fp, "Rehearsal replay drift")
    small = BACA6.build(frozen, "3M")
    small.neural.core.load_state_dict(torch.load(folder / "rehearsal.pt", map_location="cpu", weights_only=True))
    require(small.metadata()["fingerprint"] == fp, "Replay reload drift")
    return fp


def load_remap(a, init, stream, tail, source):
    original = init == stream == tail
    folder = a.trials if original else a.out
    prefix = label(init, "remap") if original else f"{tag(init, stream)}.r{tail}"
    fit = read(folder / f"{prefix}.json")
    system = Context6.load(folder / f"{prefix}.pt")
    meta = system.metadata()
    require(
        all(fit[k] == v for k, v in meta.items()) and meta["seed"] == READER and meta["variant"] == "depth",
        "Bundle drift",
    )
    require(fit["before"] == fit["after"] == LIVE and fit["source"] == source, "Wrong 3M parent")
    if not original:
        require((fit["matcher_seed"], fit["upstream_stream"]) == (init, stream), "Wrong training pair")
    plan = next(x for x in read(PIN_64)["seeds"] if x["seed"] == tail)["arms"]["remap"]
    require(
        all(fit[k] == plan[k] for k in ("training_seed", "positions", "stream", "depth_digest", "curriculum")),
        "Remapping stream drift",
    )
    return system, meta["fingerprint"]


def evaluate(system, fp, panels, labels, sign, old=None):
    before = system.metadata()
    model = path(system, 5).eval()
    saved = _fingerprint(model)
    model.cuda()
    record = dict(fingerprint=fp)
    for key, views in panels.items():
        stats = probe(model, views, labels, sign)
        if old:
            require(old["fingerprint"] == fp, "Historical checkpoint drift")
            for mode in ("familiar", "natural", "oracle"):
                ref = old[key]["scores"][mode]
                require(all(stats[mode][k] == ref[k] for k in ("words", "pairs", "groups")), "Historical score drift")
        record[key] = stats
    require(_fingerprint(model.cpu()) == saved and system.metadata() == before, "Evaluation changed weights")
    return record


def run(a):
    require(not a.dest.exists(), "Existing report")
    ref = read(HISTORY)
    require(ref["depth"] == 4 and ref["gain"] == 0.625, "Wrong reference settings")
    panels, labels, sign = prepare(a, read(ARCHIVE))
    require({k: [digest(x) for x in views] for k, views in panels.items()} == ref["prompts"], "Panel drift")
    frozen, _ = parent(a.root, READER)
    require(_fingerprint(frozen) == read(PIN)["parents"][str(READER)]["parent"], "Reader drift")
    history = ref["records"]
    replay = {i: check_replay(a, frozen, i, history["rehearsal"][str(i)]["fingerprint"]) for i in SEEDS}
    records = {}
    for init, stream in cells():
        name = tag(init, stream)
        stages = stage_hashes(a, init, stream, history)
        records[name] = {}
        for stage in (*LENGTHS, "remap"):
            if stage == "remap":
                system, fp = load_remap(a, init, stream, stream, stages["balanced"])
                views = panels
            else:
                fp = stages[stage]
                small = stage_model(a, frozen, init, stream, stage, fp)
                system = Context6.expand(small, "depth")
                views = {"archive": panels["archive"]}
            old = history[stage][str(init)] if init == stream else None
            result = evaluate(system, fp, views, labels, sign, old)
            if stage in LENGTHS:
                result["monitor"] = monitor(a, init, stream, stage, fp)
            records[name][stage] = result
            row = result["archive"]
            print(
                name,
                stage,
                [row[k]["groups"] for k in ("natural", "oracle", "familiar")],
                row["code"]["reverses"],
                row["code"]["aligned"],
                flush=True,
            )
    effects = {
        stage: contrasts({name: row[stage]["archive"]["oracle"]["groups"] for name, row in records.items()})
        for stage in (*LENGTHS, "remap")
    }
    save(
        a.dest,
        dict(
            reader=READER,
            depth=ref["depth"],
            gain=ref["gain"],
            prompts=ref["prompts"],
            labels=ref["labels"],
            targets_per_fit=TARGETS + POSITIONS,
            rehearsal_replays=replay,
            records=records,
            corrected_group_contrasts=effects,
        ),
    )
    print("All four cells verified", effects["remap"], flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("dest", type=Path)
    run(p.parse_args())
