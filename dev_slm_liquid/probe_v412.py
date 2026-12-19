"""Verification of v4.1.2 on the joint curriculum. Only development data are scored."""

import argparse
import json
import time
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .restore_probe import investigate
from .study_v412 import PROBES, SEEDS, restore
from .supplied import load

ARMS = ("v412", *PROBES)
SCREENS = ("context", "decisions", "paths", "detail")
LARGE = ("wide", "mixed16", "mul16", "add16")


@torch.inference_mode()
def evaluate(path, dest, tok, screen):
    model, stats = restore(path)
    if stats["seed"] != int(path.parent.name) or stats["arm"] != path.stem:
        raise ValueError("Snapshot identity mismatch")
    if screen == "pairs":
        from .pair_probe import pairs

        result = pairs(model, tok)
        log = result
    elif screen == "detail":
        result = investigate(model, tok, detail=True)
        log = [x["both"] for x in result["answers"].values()]
    elif screen == "context":
        result = investigate(model, tok)
        log = [result["answers"][k]["both"] for k in ("retention", "native", "nearest")]
    elif screen == "decisions":
        from .score_v412 import facts_eval
        from .verify_actions import evaluate as decisions

        model.cuda()
        held = decisions(model, tok)
        familiar = decisions(model, tok, device_split="train")
        novel = decisions(model, tok, device_split="extra")
        facts = facts_eval(model, tok)
        result = dict(held=held, familiar=familiar, novel=novel, facts=facts)
        log = [held["decisions"]["both_conflicting"], facts["pairs"]["owner"]["both"], facts["all_four"]]
    elif screen == "paths":
        from .progression import progression

        result = progression(model.cuda(), tok)
        log = result["native"]["pairs"]
    else:
        raise ValueError("Unknown screen")
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Evaluation changed weights")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf8") as stream:
        json.dump(dict(stats=stats, result=result), stream, allow_nan=False)
    print(screen, stats["arm"], stats["seed"], log, flush=True)


def run(root, baseline, tok, screen, watch, seeds):
    arms = LARGE if screen == "pairs" else ARMS
    pending = [(s, a) for a in arms for s in seeds]
    deadline = time.monotonic() + watch
    while pending:
        for s, a in pending.copy():
            name = Path(str(s)) / a
            src = ((baseline if a == "v412" else root) / name).with_suffix(".pt")
            dest = (root / name).with_suffix("." + screen)
            if not dest.exists():
                if not src.exists() or time.time() - src.stat().st_mtime < 2:
                    continue
                evaluate(src, dest, tok, screen)
            pending.remove((s, a))
        if pending:
            if time.monotonic() >= deadline:
                raise ValueError(f"Missing snapshots {pending}")
            time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("screen", choices=(*SCREENS, "pairs"))
    p.add_argument("--watch", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    run(args.root, args.baseline, load(args.tokenizer), args.screen, args.watch, args.seeds)
