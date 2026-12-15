"""M8 transfer checks. Keep both endpoints visible and swap links using names absent from M8 scenes."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.curriculum import STAGES, Curriculum
from dev_slm.data.procedural_relations import ProceduralRelationalWorldGenerator
from dev_slm.eval.binding_probe import FixedEvidence, worlds
from dev_slm.eval.continuation import M8_RUNS
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import BUDGET, PREFIX, SHARDS, TARGET, WINDOW, next_loss, supervised_window


@torch.no_grad()
def scene_loss(model, tok, device):
    """Independent draws from the same language templates. This is not a reasoning score."""
    curriculum = Curriculum([8] * 64, 9817, "ordered")
    scores = {stage: [] for stage in STAGES}
    for step, uid in curriculum.plan.items():
        windows = np.zeros((8, WINDOW), dtype=np.int64)
        mb = curriculum.batch(step, windows, tok, prefix=PREFIX, target=TARGET, budget=BUDGET)
        batch = torch.as_tensor(windows, device=device)
        with torch.autocast(
            torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"
        ):
            loss = next_loss(
                model, *supervised_window(batch, tok.reg_ids), loops=8, memory=mb.to(device) if mb is not None else None
            )
        scores[STAGES[uid // 4]].append(loss.item())
    return dict(
        seed=9817,
        rows_per_stage=32,
        sha256=curriculum.audit()["exposure_sha256"],
        nats_per_token={s: float(np.mean(v)) for s, v in scores.items()},
        mean=float(np.mean(list(scores.values()))),
    )


def cases(names, seed=817, sets=32):
    rng = random.Random(seed)
    for _ in range(sets):
        words = rng.sample(names, 6)
        a, d, b, e, _, _ = words
        # Reverse from a later event to the earlier event, using a second pair as a foil.
        pair = [(a, b), (d, e)]
        rng.shuffle(pair)
        mutual = []
        for swap in (False, True):
            facts = [f"{(d if x == a else a) if swap else x} comes before {y}." for x, y in pair]
            mutual.append((facts, int(swap)))
        yield "inverse", b, "before", [a, d], mutual
        order = rng.sample(range(4), 4)
        for direction in ("before", "after"):
            yield "two_link", a, direction, words[-2:], list(worlds(words, order, direction))


def probe(model, tok, device, names):
    reader = FixedEvidence(model, tok, device=device, eval_loops=8, bind_evidence=True)
    result = {}
    for kind, anchor, direction, options, variants in cases(names):
        counts = result.setdefault(kind, dict(trials=0, correct=0, groups=0, all_correct=0))
        hits = 0
        for facts, target in variants:
            store = TokenIdEpisodicStore(max_episodes=4, key_dim=model.cfg.mem_key_dim)
            for s in facts:
                store.add_episode(s, tok.encode(s))
            reader.episodic_store = store
            prompt = f"Question: Which comes {direction} {anchor}?\nAnswer:"
            scores = reader.score_continuations(prompt, format_choice_continuations(options))
            if len(reader.last_retrieved_episodes) != len(facts):
                raise RuntimeError("Missing evidence")
            hits += int(np.argmax(scores) == target)
        counts["correct"] += hits
        counts["trials"] += len(variants)
        counts["groups"] += 1
        counts["all_correct"] += int(hits == len(variants))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("runs/m8_comparison/transfer.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    sys.dont_write_bytecode = True
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    vocab = ProceduralRelationalWorldGenerator()
    names = [w for w in vocab.adjectives if len(tok.encode(w)) == 1 and w not in vocab.entities + vocab.code_labels]
    report = dict(seed=817, sets=32, names=names, device=args.device, loops=8, results={}, scene_loss={})
    for key, run in M8_RUNS.items():
        model, _ = load_checkpoint_model(run / "checkpoint_final.pt", device=args.device)
        report["scene_loss"][key] = scene_loss(model, tok, args.device)
        report["results"][key] = probe(model, tok, args.device, names)
        print(key, report["results"][key], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
