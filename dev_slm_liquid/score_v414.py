"""Compare protected subject writes against frozen and freshly trained controls (#60)."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint

from .buttons_v41 import question, twins
from .contexts import Bank
from .fork_a_health import PANELS, greedy
from .probe_buttons_v41 import score
from .scan import cue_key, evidence
from .score_v412 import facts_eval
from .score_v413 import START, N, generalization, proper_name, score_columns
from .stream import Reading, observations
from .study_v412 import PROTECTED_ARMS, SEEDS, fresh, restore
from .supplied import load
from .verify_actions import evaluate
from .verify_paths import direct_pairs

FROZEN = {"protected413": "v413", "protected_mixed413": "mixed413"}
ARMS = ("mixed16", "v413", "mixed413", *FROZEN, *PROTECTED_ARMS)
SCREENS = ("memory", "devices", "facts", "capacity")
DISTRACTORS = ("hammer", "tray", "rope", "chair", "gate", "switch", "radio", "lever")


def validate(stats, arm, seed, archive):
    source = FROZEN.get(arm, arm)
    stream = PROTECTED_ARMS.get(source, source)
    if (
        (stats["arm"], stats["seed"]) != (source, seed)
        or stats["parameters"] != (1999359 if source == "mixed16" else 2004481)
        or stats["stream"] != archive["streams"][stream]
        or any(stats[k] != archive["schedule"][k] for k in ("size", "loops", "steps", "counts", "tokenizer"))
    ):
        raise ValueError("Unmatched checkpoint, stream or token budget")
    if arm not in PROTECTED_ARMS and stats["fingerprint"] != archive["runs"][f"{seed}_{source}"]["fingerprint"]:
        raise ValueError("Changed reference weights")


def protected(model):
    """Same trained v4.1.3 parameters, new state allocation only."""
    result = fresh("v414", model.seed)
    result.load_state_dict(model.state_dict(), strict=True)
    return result.eval()


@torch.inference_mode()
def memory(model, tok, n=N):
    """CPU FP32, free generation, no choices, answers scored only after each read."""
    if model.training or model.cell.P.weight.device.type != "cpu":
        raise ValueError("Expected a frozen CPU checkpoint")
    trials = [row for i in range(n) for row in twins(i, "development")]
    states, questions = defaultdict(list), defaultdict(list)
    preserved = 0
    routed = 0

    @lru_cache(None)
    def encode(reading):
        ids, event = reading.encode(tok, "event")
        cue = tuple(i for i in ids[: event.cue_end] if i >= 16)
        x = torch.tensor(ids)
        features = model.forward_prelude_hidden(x[None])[0].float()
        return evidence(model.cell, event, features[x >= 16], cue, cue_key(model, cue))

    def write(bank, reading):
        item = encode(reading)
        bank.observe(model.cell, replace(item, event=replace(item.event, uid=str(bank.cursor))))

    @lru_cache(None)
    def panel_key(panel):
        cue = tuple(i for i in tok.encode(panel) if i >= 16)
        return cue, cue_key(model, cue)

    def read(name, bank, row, shared=False):
        cue, key = panel_key(row.panel)
        if shared:
            selected, h = bank.read(key, soft=True)
        else:
            selected, h = bank.read_prompt(key, cue, question(row, True), soft=True)
        states[name].append(h)
        questions[name].append(row)
        return selected

    for i, row in enumerate(trials):
        bank = Bank(row.scope)
        for reading in row.history:
            write(bank, reading)
        read("immediate", bank, row)
        a = bank.active
        varied = bank.fork()
        inverse = tuple(replace(r, lit=not r.lit) for r in row.history)
        opposite = replace(row, correct=next(r.button for r in inverse if r.lit))
        for name in DISTRACTORS:
            for r in inverse:
                write(varied, replace(r, device=name))
        read("varied", varied, row)
        read("latest", varied, replace(opposite, device=DISTRACTORS[-1]))
        for r in inverse:
            write(varied, r)
        read("revised", varied, opposite)
        read("neighbor", varied, replace(opposite, device=DISTRACTORS[-1]))

        for _ in range(16):
            write(bank, Reading(row.panel, "valve", "green", True))
        read("retention", bank, row)
        read("shared", bank, row, shared=True)
        preserved += int(torch.equal(states["immediate"][-1], states["retention"][-1]))
        b = observations(i // 2, "development")[1]
        for _ in range(3):
            write(bank, Reading(b, "valve", "green", False))
        for r in inverse:
            write(bank, replace(r, panel=b))
        if bank.active == a or bank.probe or len(bank.slots) != 2:
            raise ValueError("Panel switch did not settle")
        routed += int(read("return_a", bank, row) == a)
        read("stay_b", bank, replace(opposite, panel=b))
    paired = {}
    for name, group in states.items():
        answers = []
        for start in range(0, len(group), 32):
            part = slice(start, start + 32)
            texts = [question(row, True) for row in questions[name][part]]
            answers.append(greedy(model, tok, texts, torch.stack(group[part])))
        _, hits = score(tok, questions[name], torch.cat(answers))
        paired[name] = hits[::2] & hits[1::2]
    return dict(
        n=n,
        identical=preserved,
        routed=routed,
        both={k: int(v.sum()) for k, v in paired.items()},
        old_and_new=int((paired["varied"] & paired["latest"]).sum()),
        revise_and_keep=int((paired["revised"] & paired["neighbor"]).sum()),
        both_panels=int((paired["return_a"] & paired["stay_b"]).sum()),
    )


CAPACITY_NAMES = (
    "lock",
    "bell",
    "wheel",
    "boatman",
    "chair",
    "rope",
    "tray",
    "trumpet",
    "hammer",
    "gate",
    "switch",
    "radio",
    "lever",
    "pencil",
    "drill",
    "bucket",
)


@torch.inference_mode()
def capacity(model, tok):
    """Balanced rule assignments for 16 subjects, then an insertion beyond capacity."""
    questions, states = defaultdict(list), defaultdict(list)
    for i in range(16):
        template = next(twins(i, "development"))
        panel = PANELS[i % len(PANELS)]
        random = Random(6100 + i)
        devices = random.sample(CAPACITY_NAMES, 16)
        winners = random.sample(["red", "blue"] * 8, 16)
        cue = tuple(tok.encode(panel))
        key = cue_key(model, cue)
        order = ("red", "blue") if i % 8 < 4 else ("blue", "red")

        def write(bank, name, winner):
            for button in order:
                reading = Reading(panel, name, button, button == winner)
                ids, event = reading.encode(tok, str(bank.cursor))
                x = torch.tensor(ids)
                features = model.forward_prelude_hidden(x[None])[0].float()
                bank.observe(model.cell, evidence(model.cell, event, features[x >= 16], cue, key))

        def read(bank, task, name, winner):
            row = replace(template, panel=panel, device=name, correct=winner, history=())
            questions[task].append(row)
            states[task].append(bank.read_prompt(key, cue, question(row, True), soft=True)[1])

        for flip in (False, True):
            bank = Bank(template.scope)
            choices = [("red" if w == "blue" else "blue") if flip else w for w in winners]
            for name, winner in zip(devices, choices, strict=True):
                write(bank, name, winner)
            for name, winner in zip(devices, choices, strict=True):
                read(bank, "full", name, winner)
            last = "red" if choices[0] == "blue" else "blue"
            write(bank, "shovel", last)
            read(bank, "evicted", devices[0], choices[0])
            read(bank, "survivor", devices[1], choices[1])
            read(bank, "new", "shovel", last)
    counts = {}
    for name, group in states.items():
        preds = []
        for start in range(0, len(group), 32):
            part = slice(start, start + 32)
            prompts = [question(r, True) for r in questions[name][part]]
            preds.append(greedy(model, tok, prompts, torch.stack(group[part])))
        _, hit = score(tok, questions[name], torch.cat(preds))
        pairs = hit.reshape(16, 2, -1).all(1)
        counts[name] = int(pairs.sum())
        if name == "full":
            counts["all_sixteen"] = int(pairs.all(1).sum())
    return counts


@torch.inference_mode()
def run(path, tok, arm, seed, archive, screen, device):
    model, stats = restore(path)
    validate(stats, arm, seed, archive)
    if arm in FROZEN:
        model = protected(model)
    result = evaluate_model(model, tok, screen, device)
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Evaluation changed weights")
    return dict(arm=arm, stats=stats, screen=screen, device=device, result=result)


@torch.inference_mode()
def evaluate_model(model, tok, screen, device):
    if screen == "memory":
        result = memory(model, tok)
    elif screen == "capacity":
        result = capacity(model, tok)
    elif screen == "devices":
        model.to(device)
        result = {}
        for split in ("train", "development", "extra"):
            decisions = evaluate(model, tok, device_split=split)["decisions"]
            result[split] = {k: decisions[k] for k in ("both_conflicting", "both_matching", "same_response")}
    elif screen == "facts":
        model.to(device)
        facts = facts_eval(model, tok)
        general = generalization(model, tok)
        columns = zip(*(direct_pairs(i) for i in range(START, START + N)), strict=True)
        proper = score_columns(model.cpu(), tok, [[proper_name(r) for r in col] for col in columns])
        result = dict(
            strict=facts["all_four"],
            pairs={k: v["both"] for k, v in facts["pairs"].items()},
            direct={k: v["strict"] for k, v in general["direct"].items()},
            composed={k: v["strict"] for k, v in general["composition"].items()},
            proper=proper["strict"],
        )
    else:
        raise ValueError("Unknown screen")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--screen", choices=SCREENS, required=True)
    args = parser.parse_args()
    archive = json.loads(Path("reports/bi_liquid_v413.json").read_text())
    tok = load(args.tokenizer)
    args.root.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for arm in args.arms:
            dest = args.root / f"{seed}_{arm}.{args.screen}"
            if dest.exists():
                continue
            src = FROZEN.get(arm, arm)
            folder = args.root if arm in PROTECTED_ARMS else args.mixed if arm == "mixed16" else args.reference
            path = folder / str(seed) / f"{src}.pt"
            row = run(path, tok, arm, seed, archive, args.screen, args.device)
            with dest.open("x", encoding="utf8") as out:
                json.dump(row, out, allow_nan=False)
            print(seed, arm, args.screen, row["result"], flush=True)
