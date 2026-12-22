"""Evaluate v6.4 on cue substitutions and separate copying from conditional transfer."""

from pathlib import Path
from random import Random
from statistics import mean

import torch

from .balance_probe import fresh
from .context_probe import ALL_SPLITS
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_probe import battery_rows
from .v6_train import stories
from .v62 import Context6
from .v63_audit import HISTORY, evaluate, panels
from .v63_expand import PLAN, controls, parser
from .v63_expand_eval import gates, scores, totals, verify
from .v63_gain import path
from .v63_matcher import monitor
from .v63_rescue import PIN
from .v63_trace import masses, observe, scalar, transfer_panel
from .v64_curriculum import ARMS, cues, pools
from .v64_train import PIN_64, REFERENCE_63, label, verify_control

DEPTH = 4
CONDITIONS = ("control", *ARMS)


def prompts(tok, train, held):
    """Use the same latent questions on 25 disjoint sets of four tokens per pool."""
    rng = Random(640100)
    vocab = {"train_pool": rng.sample(train.tolist(), 100), "held": rng.sample(held.tolist(), 100)}
    source = cues(tok)[:4]
    batches = {k: [] for k in ("original", *vocab)}
    labels = []
    for i in range(25):
        rows = fresh("original", seed=640100 + i, split=ALL_SPLITS[i % len(ALL_SPLITS)])
        ids = torch.tensor([tok.encode(r.prompt) for r in rows])
        require(ids.shape == (96, 63), "Invalid question size")
        target = torch.tensor([tok.encode(" " + r.answer)[0] for r in rows])
        require(not (ids == target[:, None]).any(), "Answer in prompt")
        labels.append(target)
        batches["original"].append(ids)
        for key, words in vocab.items():
            mapped = ids.clone()
            for old, new in zip(source, words[4 * i : 4 * i + 4], strict=True):
                mapped[ids == old] = new
            require(bool(((ids != mapped).sum(1) == 26).all()), "Incomplete substitution")
            batches[key].append(mapped)
    prompts_by_pool = {k: torch.cat(v) for k, v in batches.items()}
    for batch in prompts_by_pool.values():
        require(len(torch.unique(batch, dim=0)) == 2400, "Duplicate question")
    return prompts_by_pool, torch.cat(labels)


def copy_probe(ids):
    """Require the first observed response to the same cue pair, even after a change of wheel."""
    moves = ids[:, :60].reshape(-1, 12, 5)
    keys = torch.cat((moves[:, :, 1:3], ids[:, None, -2:]), 1)
    mask = (keys[:, :, None] == keys[:, None, :12]).all(-1)
    require(bool((mask.sum(-1) == 3).all()), "Incorrect cue multiplicity")
    values = moves[:, :, 3].gather(1, mask.long().argmax(-1))
    copy = ids.clone()
    copy[:, 3:60:5] = values[:, :-1]
    return copy, values[:, -1], mask[:, -1]


def probe_score(correct, mass):
    require(len(correct) == 2400 and mass.shape == correct.shape, "Incomplete probe")
    groups = correct.view(25, 12, 8).all(-1)
    return dict(
        words=int(correct.sum()),
        pairs=int(correct.view(-1, 2).all(-1).sum()),
        groups=int(groups.sum()),
        by_alphabet=groups.sum(1).tolist(),
        match=scalar(mass),
    )


@torch.inference_mode()
def probes(model, batches, labels):
    results = {}
    for key, ids in batches.items():
        copy, targets, mask = copy_probe(ids)
        for task, x, y in (("rule", ids, labels), ("copy", copy, targets)):
            predicted, mass = [], []
            for batch, same in zip(x.split(96), mask.split(96), strict=True):
                logits, p = observe(model, batch.cuda(), DEPTH)
                predicted.append(logits.argmax(-1).cpu())
                mass.append(masses(p, same.cuda())["match"].cpu())
            results[f"{key}_{task}"] = probe_score(torch.cat(predicted) == y, torch.cat(mass))
    return results


def setup(a, tok, plan):
    text, held = stories(tok, a.cache, confirmation=True)
    train, withheld = pools(tok, text)
    require(digest(train) == plan["train_pool"] and digest(withheld) == plan["held_pool"], "Vocabulary drift")
    history = read(HISTORY)
    require(digest(held["fresh"]) == history["held"]["fresh"], "Story drift")
    primary, orders = panels(tok, held, history)
    ids, mask = monitor(tok)
    require(digest(ids) == read(PIN)["monitor"], "Monitor drift")
    return held, primary, orders, ids.cuda(), mask.cuda(), prompts(tok, train, withheld), battery_rows(tok)


def score_one(a, tok, prepared, source, ref, item, arm):
    seed = source["seed"]
    require(seed == ref["seed"] == item["seed"], "Seed mismatch")
    if arm == "control":
        system = verify_control(a.control, source, ref)
    else:
        tag = label(seed, arm)
        fit = read(a.out / f"{tag}.json")
        system = Context6.load(a.out / f"{tag}.pt")
        info = item["arms"][arm]
        verify(system.metadata(), fit, info, source)
        require(info["curriculum"] == arm and info["baseline"] == ref["fingerprint"], "Wrong arm")
        for key in ("start", "depth_digest", "positions", "source"):
            require(info[key] == ref["plan"][key], "Unpaired training")
    meta = system.metadata()
    require(meta["parent"] == read(PIN)["parents"][str(source["parent"])]["parent"], "Reader drift")
    held, primary, orders, ids, mask, questions, surfaces = prepared
    model = path(system, 5)
    result, _ = evaluate(model, tok, held, primary, orders, DEPTH)
    standard = scores(result)
    model.cuda()
    standard["match"] = scalar(masses(observe(model, ids, DEPTH)[1], mask)["match"])
    if arm == "control":
        old = ref["settings"]["four_0625"]
        require(all(old[k] == v for k, v in standard.items()), "v6.3 replay drift")
    transfer = transfer_panel(model, tok, surfaces, DEPTH)
    outcome = probes(model, *questions)
    model.cpu()
    require(system.metadata() == meta, "Scoring changed weights")
    print(seed, arm, standard, "held rule /300", outcome["held_rule"]["groups"], flush=True)
    return dict(
        seed=seed,
        reader=source["parent"],
        arm=arm,
        fingerprint=meta["fingerprint"],
        standard=standard,
        transfer=transfer,
        probes=outcome,
    )


def aggregate(rows):
    require([(r["reader"], r["seed"]) for r in rows] == list(PLAN), "Incomplete seed set")
    require(len({r["arm"] for r in rows}) == 1, "Mixed conditions")
    standard = totals([r["standard"] for r in rows])
    by_task = {}
    for key in rows[0]["probes"]:
        parts = [r["probes"][key] for r in rows]
        by_task[key] = dict(
            groups=sum(r["groups"] for r in parts),
            pairs=sum(r["pairs"] for r in parts),
            words=sum(r["words"] for r in parts),
            match=mean(r["match"] for r in parts),
        )
    transfer = {k: sum(len(r["transfer"][k]["groups"]) for r in rows) for k in rows[0]["transfer"]}
    return dict(standard=standard, gates=gates(standard), transfer=transfer, probes=by_task)


def run(a):
    require(not a.dest.exists(), "Existing report")
    tok = load(a.tokenizer)
    plan = read(a.out / "plan.json")
    require(plan == read(PIN_64), "Different evaluation plan")
    prepared = setup(a, tok, plan)
    records = {k: [] for k in CONDITIONS}
    for source, ref, item in zip(controls(a.rescue), read(REFERENCE_63)["records"], plan["seeds"], strict=True):
        for arm in CONDITIONS:
            records[arm].append(score_one(a, tok, prepared, source, ref, item, arm))
    result = {k: aggregate(rows) for k, rows in records.items()}
    paired = {}
    for arm in ARMS:
        delta = [
            row["probes"]["held_rule"]["groups"] - base["probes"]["held_rule"]["groups"]
            for row, base in zip(records[arm], records["control"], strict=True)
        ]
        paired[arm] = dict(delta=delta, wins=sum(x > 0 for x in delta), losses=sum(x < 0 for x in delta))
        print(arm, paired[arm], result[arm]["gates"], flush=True)
    questions, labels = prepared[5]
    hashes = {k: digest(x) for k, x in questions.items()}
    save(
        a.dest,
        dict(
            depth=DEPTH,
            gain=0.625,
            prompts=hashes,
            labels=digest(labels),
            plan=plan,
            totals=result,
            held_rule_vs_control=paired,
            records=records,
        ),
    )
    print("ALL 24 EVALUATIONS COMPLETE", flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("control", type=Path)
    p.add_argument("dest", type=Path)
    run(p.parse_args())
