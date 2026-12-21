"""Greedy transfer and retention checks for the signed-read follow-up. No oracle routing."""

from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories
from .v63_audit import HISTORY, evaluate, panels
from .v63_expand_eval import scores
from .v63_trace import scalar
from .v64_curriculum import pools
from .v64_eval import DEPTH, probe_score
from .v65_align import ARMS, CROSS, FOLLOWUP, SEED, STEPS, adapt, base_digest, parser, practice, source
from .v65_cross import cells, tag
from .v65_panels import routes
from .v65_seed import ARCHIVE, prepare


@torch.inference_mode()
def natural(model, ids, targets, *, return_groups=False):
    # Capture the unrestricted final row. Exact cue positions are used only after prediction.
    observed = []

    def capture(module, args, output):
        logits, gain = output
        observed.append((logits[:, -1].softmax(-1), gain[:, -1, 0]))

    hook = model.core.adapter.register_forward_hook(capture)
    guesses = []
    try:
        for x in ids.split(96):
            h = model.forward_hidden(x, num_loops=DEPTH)[0]
            guesses.append(model.embedder.project_logits(h[:, -1]).argmax(-1))
    finally:
        hook.remove()
    p = torch.cat([w for w, _ in observed])
    gains = torch.cat([g for _, g in observed])
    mass = (p[:, 3:60:5] * routes(ids)[0]).sum(1)
    correct = torch.cat(guesses) == targets
    result = dict(probe_score(correct, mass), mean_gain=scalar(gains), negative=scalar(gains < 0))
    if return_groups:
        return result, correct.view(-1, 8).all(-1)
    return result


def restore(base, fp, folder, key, arm):
    if arm == "base":
        return adapt(base, "joint"), dict(parameters=0)
    model = adapt(base, arm)
    info = read(folder / f"{key}.{arm}.json")
    data = torch.load(folder / f"{key}.{arm}.pt", map_location="cpu", weights_only=True)
    model.core.adapter.load_state_dict(data, strict=True)
    require(
        info["fingerprint"] == _fingerprint(model.core.adapter) and info["source"] == fp and info["arm"] == arm,
        "Wrong adapter",
    )
    return model, info


def validate(result, row):
    for name, view, condition in (
        ("familiar", "archive", "familiar"),
        ("held", "archive", "natural"),
        ("reordered", "reordered", "natural"),
    ):
        require(all(result[name][k] == row[view][condition][k] for k in ("words", "pairs", "groups")), "Replay drift")
    require(abs(row["archive"]["mass"] - result["held"]["match"]) < 1e-6, "Mass drift")


def run(a):
    require(not a.report.exists(), "Existing scorecard")
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache, confirmation=True)
    rows, stats = practice(tok, text, *pools(tok, text))
    manifest = dict(stream=digest(rows), stats=stats, steps=STEPS, seed=SEED)
    require(read(a.dest / "practice.json") == manifest, "Practice drift")
    views, labels, _ = prepare(a, read(ARCHIVE))
    old = read(CROSS)
    require(old["prompts"] == {k: [digest(x) for x in pair] for k, pair in views.items()}, "Panel drift")
    inputs = dict(
        familiar=views["archive"][0].cuda(), held=views["archive"][1].cuda(), reordered=views["reordered"][1].cuda()
    )
    primary, orders = panels(tok, held, read(HISTORY))
    results = {}
    for init, stream in cells():
        key = tag(init, stream)
        base, fp = source(a, init, stream)
        results[key] = {}
        for arm in ("base", *ARMS, FOLLOWUP):
            m, info = restore(base, fp, a.dest, key, arm)
            before = _fingerprint(m)
            standard = scores(evaluate(m, tok, held, primary, orders, DEPTH)[0])
            m.cuda()
            result = {k: natural(m, x, labels) for k, x in inputs.items()}
            require(_fingerprint(m.cpu()) == before and base_digest(m) == _fingerprint(base), "Scoring drift")
            if arm == "base":
                validate(result, old["records"][key]["remap"])
            results[key][arm] = dict(info=info, standard=standard, **result)
            print(
                key,
                arm,
                standard,
                "familiar, held, rearranged",
                *[v["groups"] for v in result.values()],
                "mass",
                result["held"]["match"],
                "negative",
                result["held"]["negative"],
                flush=True,
            )
    # v6.4 also constructs copy variants. Only the remapped rule stream was used here.
    manifest["stats"] = {k: v for k, v in stats.items() if k not in ("copy_pairs", "both_pairs")}
    save(
        a.report,
        dict(practice=manifest, depth=DEPTH, gain=0.625, prompts=old["prompts"], labels=old["labels"], records=results),
    )


if __name__ == "__main__":
    p = parser()
    p.add_argument("report", type=Path)
    run(p.parse_args())
