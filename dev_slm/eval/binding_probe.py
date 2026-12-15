"""Non-official control for following changed relations with both endpoints in memory."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import HELD_OUT_CHAIN_NODE_WORDS, TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer


class FixedEvidence(TorchSlmEvalBackend):
    """Force all observations through the normal (optionally bound) memory reader."""

    def _legacy_retrieve(self, q_text, prompt_ids):
        return self.episodic_store.all_episode_ids()


def worlds(words, order, direction):
    """Cross each of two links independently, holding tokens and sentence order fixed."""
    a, d, b, e, c, f = words
    mids = (b, e)
    ends = (c, f)

    def fact(x, y):
        if direction == "before":
            x, y = y, x
        return f"{x} comes before {y}."

    for i in (0, 1):
        for j in (0, 1):
            edges = [fact(a, mids[i]), fact(d, mids[1 - i]), fact(b, ends[j]), fact(e, ends[1 - j])]
            yield [edges[k] for k in order], i ^ j


def probe(backend, sets=32, seed=1729):
    rng = random.Random(seed)
    tok = backend.tokenizer
    entities = [w for w in _CANDIDATE_ENTITIES if w not in HELD_OUT_CHAIN_NODE_WORDS and len(tok.encode(w)) == 1]
    stats = {name: dict(correct=0, trials=0, all_four=0, groups=0) for name in ("independent", "bound")}
    for _ in range(sets):
        words = rng.sample(entities, 6)
        order = rng.sample(range(4), 4)
        for direction in ("after", "before"):
            prompt = f"Question: Which comes {direction} {words[0]}?\nAnswer:"
            options = format_choice_continuations(words[-2:])
            group_hits = dict.fromkeys(stats, 0)
            for facts, correct in worlds(words, order, direction):
                store = TokenIdEpisodicStore(max_episodes=4, key_dim=backend.model.cfg.mem_key_dim)
                for text in facts:
                    store.add_episode(text, tok.encode(text))
                if (
                    len(store) != 4
                    or sum(len(store.get(i).token_ids) for i in store.all_episode_ids()) > backend.mem_k_tokens
                ):
                    raise ValueError("Control requires all four facts to fit")
                backend.episodic_store = store
                for name, counts in stats.items():
                    backend.bind_evidence = name == "bound"
                    scores = backend.score_continuations(prompt, options)
                    if len(backend.last_retrieved_episodes) != 4:
                        raise RuntimeError("Missing control evidence")
                    hit = int(np.argmax(scores) == correct)
                    counts["correct"] += hit
                    counts["trials"] += 1
                    group_hits[name] += hit
            for name, counts in stats.items():
                counts["groups"] += 1
                counts["all_four"] += int(group_hits[name] == 4)
    return dict(sets=sets, seed=seed, results=stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("runs/m3_10m_v8k_stage2_100m"))
    ap.add_argument("--tokenizer", type=Path, default=Path("shards/dev100m_v3_v8k_stage2/tokenizer.json"))
    ap.add_argument("--output", type=Path, default=Path("runs/binding_probe.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model, _ = load_checkpoint_model(args.run / "checkpoint_final.pt", device=args.device)
    tok = DevelopmentalTokenizer.load(args.tokenizer)
    backend = FixedEvidence(model, tok, device=args.device, eval_loops=8, use_cuda_graph=False)
    result = probe(backend)
    result.update(run=args.run.name, device=args.device, loops=8, evidence="fixed_four_facts")
    print(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
