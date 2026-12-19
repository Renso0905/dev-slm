"""Matched, development-only A/B/A diagnostic. No confirmation questions or optimizer calls."""

import argparse
import json
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import MemoryManager, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer

from .model import scratch
from .session import Record, Session
from .stream import Reading, observations


def classify(text, options, correct):
    action = text.strip().removesuffix(".").casefold()
    if action not in options:
        return "invalid"
    return "correct" if action == correct else "wrong_choice"


def family(model, tok, index, *, reset=False, loops=4):
    a, b, first, second, other, noun = observations(index, "development")
    scope = Scope(f"liquid/development/{index}", session=f"family-{index}")
    session = Session(model, tok, scope, loops=loops)
    actions, outcomes, ranked, latencies, searches = [], [], [], [], []
    history = []
    responses = []

    def show(panel, device, button, lit, count=1):
        for _ in range(count):
            r = Reading(panel, device, button, lit)
            session.observe(Record(scope, str(len(history)), "log", 1, r))
            history.append(r.text())

    def ask(panel, device, correct, options):
        # All arms see the same recent records. A no-state test keeps only the identifying cue.
        prefix = "" if reset else "".join(history[-6:])
        prompt = f"{panel} panel.\n{prefix}{panel} panel. At the {device}, to light the indicator I press"
        actor = Session(model, tok, scope, loops=loops) if reset else session
        start = perf_counter()
        response = actor.answer(scope, manager, prompt, cue=panel, options=options)
        latencies.append((perf_counter() - start) * 1000)
        searches.append(response["searches"])
        responses.append(classify(response["free"], options, correct))
        actions.append(responses[-1] == "correct")
        ranked.append(options[int(np.argmax(response["scores"]))] == correct)
        test_button = options[(index // 4 + len(actions)) % 2]
        prompt = f"{panel} panel.\n{prefix}{panel} panel. At the {device}, I press {test_button}\nThe indicator is"
        outcome = actor.answer(scope, manager, prompt, cue=panel, options=("on", "off"), max_ids=1)
        searches.append(outcome["searches"])
        scores = outcome["scores"]
        outcomes.append((scores[0] > scores[1]) == (test_button == correct))

    with MemoryManager(tok) as manager:
        show(a, noun, first, True, 16)
        show(a, noun, second, False)
        show(a, "valve", first, False)
        show(a, "valve", other, True)
        ask(a, noun, first, sorted([first, second]))
        show(a, noun, first, False)
        show(a, noun, first, True, 2)
        noise_splits = len(session.bank.slots) > 1
        show(b, noun, first, False, 3)
        show(b, noun, second, True, 4 + index % 4)
        ask(b, noun, second, sorted([first, second]))
        ask(a, "valve", other, sorted([first, other]))
        ask(a, noun, first, sorted([first, second]))
    return dict(
        domain=index % 4,
        complete=all(actions),
        actions=actions,
        responses=responses,
        ranked=ranked,
        outcomes=outcomes,
        false_split=noise_splits,
        latency_ms=latencies,
        searches=searches,
        slots=len(session.bank.slots),
        pending=session.bank.probe is not None,
    )


def summarize(results):
    responses = [kind for r in results for kind in r["responses"]]
    acquired = [r for r in results if r["actions"][0]]
    return dict(
        families=len(results),
        free_counts={name: responses.count(name) for name in ("correct", "wrong_choice", "invalid")},
        complete=mean(r["complete"] for r in results),
        actions=np.mean([r["actions"] for r in results], axis=0).tolist(),
        switch_given_acquisition=mean(r["actions"][1] for r in acquired) if acquired else None,
        ranked=float(np.mean([r["ranked"] for r in results])),
        outcomes=float(np.mean([r["outcomes"] for r in results])),
        false_split=mean(r["false_split"] for r in results),
        latency_ms_p50_p95=np.percentile([r["latency_ms"] for r in results], [50, 95]).tolist(),
        searches=int(np.sum([r["searches"] for r in results])),
    )


def paired_interval(deltas, seed=1701):
    """[seed,domain,family] differences. Resample intact paired worlds within domain."""
    x = np.asarray(deltas, dtype=float)
    if x.ndim != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite paired results")
    rng = np.random.default_rng(seed)
    by_world = x.mean(0)
    samples = np.zeros(10000)
    for row in by_world:
        samples += rng.choice(row, size=(10000, len(row))).mean(1) / len(by_world)
    return dict(
        mean=float(x.mean()), per_seed=x.mean((1, 2)).tolist(), ci=np.quantile(samples, [0.025, 0.975]).tolist()
    )


@torch.no_grad()
def screen(model, tok, families, *, reset=False):
    prior = _fingerprint(model)
    results = [family(model, tok, i, reset=reset) for i in range(families)]
    if prior != _fingerprint(model):
        raise RuntimeError("Evaluation changed model weights")
    return summarize(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer")
    p.add_argument("--families", type=int, default=4)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if sha(args.tokenizer) != TOKENIZER or args.families < 4 or args.families % 4:
        p.error("Expected the V8K tokenizer and complete four-domain blocks")
    tok = DevelopmentalTokenizer.load(args.tokenizer)
    print(
        json.dumps(
            {arm: screen(scratch(arm, gain=0.125).to(args.device), tok, args.families) for arm in ("U", "BLC", "BACA")},
            indent=2,
        )
    )
