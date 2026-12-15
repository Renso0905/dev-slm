"""M9. Measure response to individual edge swaps with fixed evidence and unseen labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dev_slm.data.binding import Binding
from dev_slm.data.procedural_relations import ProceduralRelationalWorldGenerator
from dev_slm.eval.binding_probe import FixedEvidence
from dev_slm.eval.continuation import M9_RUNS, sha
from dev_slm.eval.curriculum_probe import cases
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import SHARDS


def prompts(anchor, direction):
    """Same temporal relation, expressed in the trained register and two other registers."""
    heading = "first to last" if direction == "after" else "last to first"
    yield "account", f"marks into a book. In the list from {heading}, the ends were {anchor} and", "."
    yield "cloze", f"The event that comes {direction} {anchor} is", "."
    yield "question", f"Question: Which comes {direction} {anchor}?\nAnswer:", "\n"


def accumulate(counts, hits):
    """Each edge of the switch cube toggles exactly one link and flips the target."""
    if len(hits) not in (2, 4):
        raise ValueError("Incomplete switch group")
    counts["groups"] += 1
    counts["all_correct"] += int(all(hits))
    counts["trials"] += len(hits)
    counts["correct"] += sum(hits)
    for bit in (1, 2) if len(hits) == 4 else (1,):
        for i in range(len(hits)):
            if not i & bit:
                counts["swaps"] += 1
                counts["both_correct"] += int(hits[i] and hits[i ^ bit])
                # The correct option changes. Equal hit indicators imply different binary predictions.
                counts["changed"] += int(hits[i] == hits[i ^ bit])


def probe(reader, names, seed=817, sets=32):
    tok = reader.tokenizer
    results = {}
    for kind, anchor, direction, options, group in cases(names, seed=seed, sets=sets):
        for form, prompt, boundary in prompts(anchor, direction):
            counts = results.setdefault(form, {}).setdefault(
                kind, dict(groups=0, all_correct=0, trials=0, correct=0, swaps=0, both_correct=0, changed=0)
            )
            hits = []
            for facts, target in group:
                store = TokenIdEpisodicStore(max_episodes=4, key_dim=reader.model.cfg.mem_key_dim)
                for fact in facts:
                    store.add_episode(fact, tok.encode(fact))
                reader.episodic_store = store
                scores = reader.score_continuations(prompt, format_choice_continuations(options, boundary=boundary))
                ids = [r["id"] for r in reader.last_retrieved_episodes]
                if len(ids) != len(facts) or sum(len(store.get(i).token_ids) for i in ids) > reader.mem_k_tokens:
                    raise ValueError("Missing or truncated evidence")
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite score")
                hits.append(int(np.argmax(scores) == target))
            accumulate(counts, hits)
    return results


def main():
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", type=Path, default=Path("runs/m9_comparison/transfer.json"))
    args = ap.parse_args()
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    vocab = ProceduralRelationalWorldGenerator()
    names = [w for w in vocab.adjectives if len(tok.encode(w)) == 1 and w not in vocab.entities + vocab.code_labels]
    familiar = Binding([8] * 4, 1701, "bound", tok).names
    if set(names).intersection(familiar):
        raise ValueError("Overlapping label pools")
    report = dict(
        seed=817,
        sets=32,
        names=names,
        familiar=familiar,
        loops=8,
        device=args.device,
        checkpoints={},
        results={},
        familiar_results={},
    )
    for name, run in M9_RUNS.items():
        path = run / "checkpoint_final.pt"
        report["checkpoints"][name] = sha(path)
        model, _ = load_checkpoint_model(path, device=args.device)
        reader = FixedEvidence(model, tok, device=args.device, eval_loops=8, bind_evidence=True)
        report["results"][name] = probe(reader, names)
        print(name, report["results"][name], flush=True)
        report["familiar_results"][name] = probe(reader, familiar)
        del reader, model
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
