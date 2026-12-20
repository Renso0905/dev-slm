"""v5.2/5.4 visible-cue stopping and fixed-depth controls on the frozen reader."""

from collections import Counter
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.model.layers import allow_mask_to_additive

from .joint_v49 import crossed
from .score_v49 import fork
from .score_v4110 import multiword
from .supplied import example, load, target
from .supplied_eval import generate
from .v5_memory import N, parser, save, source

DEPTHS = (1, 2, 4, 8, 12, 16, 25)
STARTS = {"screen": 50000, "confirm": 60000}
PANELS = ("fork", "sees", "observes")


class Reader:
    """Route only supplied-evidence requests. Prompt and incremental decode share cache depth."""

    def __init__(self, model, policy):
        if model.training or policy not in (*DEPTHS, "route", "halt"):
            raise ValueError("Expected frozen depth experiment")
        self.model = model
        self.policy = policy
        self.histogram = Counter()

    def __getattr__(self, key):
        return getattr(self.model, key)

    def options(self, ids, mem, mask):
        if isinstance(self.policy, int):
            return dict(num_loops=self.policy)
        bias = allow_mask_to_additive(mask, dtype=torch.float32) if mask is not None else None
        plan = self.model.cursor.plan(self.cell.binding.walk, mem, ids, ids.shape[1], bias)
        if plan is None or not plan.active[:, -1].all():
            return dict(num_loops=4)
        # Never shorten a mixed batch below the longest licensed chain.
        required = max(2, int(plan.depth.max()))
        if self.policy == "route":
            return dict(num_loops=required)
        return dict(num_loops=8, r_min=required, adaptive_eps=0.15)

    def forward_hidden(self, ids, **kwargs):
        cache = kwargs.get("past_cache")
        mem = kwargs.get("encoded_mem")
        if mem is not None and kwargs.get("pointer_features"):
            if cache is None:
                kwargs.update(self.options(ids, mem, kwargs.get("attention_allow_mask")))
            else:
                kwargs["num_loops"] = cache.num_loops
        result = self.model.forward_hidden(ids, **kwargs)
        if cache is None:
            self.histogram[result[2]] += len(ids)
        return result


def worlds(start, n):
    indices = range(start, start + n)
    groups = {"fork": [list(fork(i)) for i in indices]}
    for name in ("sees", "observes"):
        groups[name] = [list(crossed(i, name, 3)) for i in indices]
    groups["single"] = [list(crossed(i, "sees", 1)) for i in indices]
    return groups


def hits(reader, tok, rows):
    answers = generate(reader, tok, rows)
    return [answer == target(tok, row.answer)[0] for row, answer in zip(rows, answers, strict=True)]


def paired(reader, tok, groups):
    rows = [row for pair in groups for row in pair]
    correct = hits(reader, tok, rows)
    return [i for i in range(len(groups)) if all(correct[2 * i : 2 * i + 2])]


@torch.inference_mode()
def evaluate_policy(model, tok, groups, policy, start):
    reader = Reader(model, policy)
    passed = {}
    times = {}
    for name, group in groups.items():
        tick = perf_counter()
        passed[name] = paired(reader, tok, group)
        times[name] = round(perf_counter() - tick, 5)
    counts = dict(reader.histogram)
    external = [
        tuple(example(i, "compose", "development", edit) for edit in ("base", "binding"))
        for i in range(start, start + N)
    ]
    safety = dict(rebind=len(paired(reader, tok, external)), multiword=multiword(reader, tok)["strict"])
    for kind in ("missing_owner", "missing_item"):
        rows = [example(i, "compose", "development", kind) for i in range(start, start + N)]
        safety[kind] = sum(hits(reader, tok, rows))
    return dict(passed=passed, seconds=times, passes=counts, safety=safety)


def assess(model, tok, phase):
    start = STARTS[phase]
    groups = worlds(start, N)
    before = _fingerprint(model)
    results = {}
    for mode in (4, "route") if model.seed % 2 else ("route", 4):
        results[str(mode)] = evaluate_policy(model, tok, groups, mode, start)
    if _fingerprint(model) != before:
        raise ValueError("Reader changed during evaluation")
    return dict(phase=phase, start=start, n=N, fingerprint=before, results=results)


@torch.inference_mode()
def sweep(model, tok):
    groups = worlds(52000, 8)
    scores = {}
    for policy in (*DEPTHS, "route", "halt"):
        reader = Reader(model, policy)
        tick = perf_counter()
        correct = {k: len(paired(reader, tok, g)) for k, g in groups.items()}
        scores[str(policy)] = dict(
            correct=correct, passes=dict(reader.histogram), seconds=round(perf_counter() - tick, 5)
        )
    return dict(start=52000, n=8, fingerprint=_fingerprint(model), scores=scores)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--phase", choices=STARTS, default="screen")
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    tok = load(args.tokenizer)
    for seed in args.seeds:
        for name in args.arms:
            model = source(args.root, args.out, seed, name)
            record = sweep(model, tok) if args.sweep else assess(model, tok, args.phase)
            save(args.out / str(seed), name, "sweep" if args.sweep else "reader", record)
            print(seed, name, record, flush=True)
