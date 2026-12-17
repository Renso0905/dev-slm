"""Development-only complete sets. No answer, prompt or trace leaves the evaluator."""

from collections import defaultdict
from dataclasses import replace

import torch

from dev_slm.data.worlds import Book, WorldGenerator, check_name
from dev_slm.eval.generalization import _fingerprint, trial
from dev_slm.eval.library_reader import LibraryReader
from dev_slm.eval.world_probes import (
    Probe,
    Request,
    acquisition,
    bindings,
    functions,
    primary,
    relations,
    structural_transfer,
)
from dev_slm.memory.library import Record
from dev_slm.train.development import SKILLS, seed, selected, ticket


def cases(g, domain, index, i, d, tok):
    if g.split != "development":
        raise ValueError("Development only")
    w = g.world(domain, index)
    a, b, c, e = w.names + w.classes
    blank = Book(w.scope, ())
    if d not in (0, 1, 2):
        raise ValueError("Unknown difficulty")
    if i == 1 and d == 2:
        yield Probe(
            "update",
            "correction",
            Request(blank, f"What does {a} own now?", f"{a} owned {c}. Then {b} traded {e} for it."),
            (c, e),
            e,
        )
    if i == 2 and d > 0:
        yield from (p for p in bindings(g, domain, index) if p.family == ("binding_2" if d == 1 else "binding_5"))
    if i == 3 and d:
        context = f"{a} walked ten steps. {b} walked six steps. {c} walked eight steps."
        yield Probe("observable", "middle", Request(blank, "Who walked the middle distance?", context), (a, b, c), c)
        if d == 2:
            yield Probe(
                "comparison",
                "unresolved",
                Request(blank, f"Who walked farther, {a} or {b}?", f"{a} walked three steps. {b} walked two metres."),
                (a, b),
                "unknown",
            )
    if i == 4 and d:
        context = f"{a} is blue. {b} is red. Red means go, blue means wait."
        if d == 2:
            context += " The colors now exchange meanings."
        yield Probe(
            "arbitrary", "switch", Request(blank, "Which piece means go?", context), w.names, b if d == 1 else a
        )
    if i == 6 and d == 2:
        yield Probe(
            "indeterminate",
            "fork",
            Request(blank, f"Who arrived earlier, {a} or {b}?", f"{a} arrived before {c}. {b} arrived before {c}."),
            w.names,
            "unknown",
        )
    if i == 8 and d:
        yield from primary(w.change("goal" if d == 1 else "binding"))
    if i == 10 and d:
        context = f"{a} lends to {b}. {e} borrows from {c}."
        if d == 2:
            context += f" {b} also borrows from {e} the next day. Use the first two transactions."
        yield Probe("analogy", "voice", Request(blank, f"Who plays the same lending role as {a}?", context), (c, e), c)
    if i == 11 and d == 2:
        yield Probe(
            "perspective",
            "absent",
            Request(blank, f"Where will {a} look first?", f"{a} left the box at {c}. In secret {b} took it to {e}."),
            (c, e),
            c,
        )
    if i == 0:
        length = 1 + index % 4 + 4 * d
        rng = g.rng(domain, index, "letters")
        stem = " ".join(rng.choices("djmp", k=length - 1))
        names = tuple((stem + " " + x).strip() for x in rng.sample("djmp", 2))
        for name in names:
            check_name(name)
            if len(tok.encode(name)) != length:
                raise ValueError("Wrong symbol length")
        for j, name in enumerate(names):
            text = f'The {a} code reads "{names[0]}". The {b} code reads "{names[1]}".'
            text += " We waited for the next turn." * (1 + min(d, 8))
            yield Probe(
                "symbols", str(j), Request(blank, f"Repeat the code for {w.names[j]} exactly.", text), names, name
            )
    elif i == 1:
        for p in bindings(g, domain, index):
            if p.family == ("binding_5" if d else "binding_2"):
                yield p
    elif i == 2:
        context = f"The striped stone is called {a}. The plain stone is called {b}."
        yield Probe("naming", "forward", Request(blank, "Name the striped stone.", context), (a, b), a)
        yield Probe(
            "naming", "reverse", Request(blank, f"Is {b} striped or plain?", context), ("striped", "plain"), "plain"
        )
    elif i == 3:
        left, right = w.names[:: 1 if w.binding else -1]
        context = f"{left} has {3 + d} beads. {right} has {1 + d} beads."
        for cue, name in (("more", left), ("fewer", right)):
            yield Probe("observable", cue, Request(blank, f"Who has {cue} beads?", context), w.names, name)
    elif i == 4:
        for j in (0, 1):
            cue = ("lighter", "heavier")[j]
            text = f"{a} weighs one unit and {b} weighs ten. In this game only the {cue} piece wins."
            yield Probe("arbitrary", cue, Request(blank, "Which piece wins?", text), w.names, w.names[j])
    elif i in (5, 6, 9):
        for p in relations(g, domain, index):
            if (
                i == 5
                and p.family in ("inverse_time", "inverse_rank", "inverse_space")[: 1 + d]
                or i == 6
                and p.family in ("indeterminate", "links_3" if d else "links_2")
                or i == 9
                and p.family in ("bridge", "alias_cycle")[: 1 + d]
            ):
                yield p
        if i == 9 and d == 2:
            records = tuple(
                Record("log", "mark", "episodic", f"{a} carries {value}.", "diary", version=j)
                for j, value in enumerate((c, e), 1)
            )
            req = Request(Book(w.scope, records), f"What does {a} carry now?", "Time passed. " * 8)
            yield Probe("revision", "delay", req, (c, e), e, (frozenset({"log/mark@2"}),))
    elif i == 7:
        yield from (
            p for p in functions(g, domain, index) if p.family in ("function", "indeterminate", "magnitude")[: 1 + d]
        )
    elif i == 8:
        yield from primary(w)
    elif i in (10, 11):
        families = ("analogy",) if i == 10 else ("perspective", "hierarchy", "containment")
        yield from (p for p in structural_transfer(g, domain, index) if p.family in families)
        if i == 11 and d:
            text = f'{a} said yesterday, "I am at {c}." Today {a} told {b}, "I am now at {e}."'
            for day, room in (("yesterday", c), ("today", e)):
                yield Probe("perspective", day, Request(blank, f"Where was the speaker {day}?", text), (c, e), room)
    elif i == 12:
        dose = (8, 4, 2)[min(2, d)]
        yield from (p for p in acquisition(g, domain, index) if int(p.variant) == dose)
    else:
        raise ValueError("Unknown skill")


def variant(p, alternate, d):
    req = p.request
    query = req.query
    if alternate:
        for first, second in (
            ("Which", "Identify which"),
            ("What does", "Tell me what"),
            ("Who", "State who"),
            ("Repeat", "Reproduce"),
            ("Name", "Give the name of"),
            ("Is ", "Tell me whether "),
            ("Where", "Tell me where"),
            ("Start at", "Beginning at"),
        ):
            if query.startswith(first):
                query = second + query[len(first) :]
                break
        else:
            query = "According to these observations, " + query[0].lower() + query[1:]
    delay = " A quiet minute passed." * min(d, 8)
    return replace(p, request=replace(req, query=query, context=req.context + delay))


def measure(reader, address, i, d, n, paired=True):
    """One independent address per index, even when both renderings and many trials are scored."""
    g = WorldGenerator(address, "development")
    counts = [0, 0]
    bins = defaultdict(list)
    for j in range(n):
        domain = (j + address) % 4
        group = list(cases(g, domain, j, i, d, reader.tokenizer))
        if not group:
            raise ValueError("Empty complete set")
        for style in range(1 + int(paired)):
            outcomes = defaultdict(list)
            correct = []
            for p in group:
                result, _ = trial(reader, variant(p, style, d), calls=4, rank=False)
                ok = int(result["correct"])
                correct.append(ok)
                depth = next((k for k in (2, 3) if p.family == f"links_{k}"), 0)
                frame = {"inverse_rank": 1, "inverse_time": 2, "inverse_space": 3}.get(p.family, 0)
                extra = max(0, len(p.request.book.records) - min(map(len, p.supports), default=0))
                for axis, key in (
                    ("domain", domain),
                    ("frame", frame),
                    ("length", result["answer_ids"]),
                    ("wording", style),
                    ("channel", int(bool(p.request.book.records))),
                    ("distractors", extra),
                    ("depth", depth),
                ):
                    outcomes[f"{axis}/{key}"].append(ok)
            if i == 12 and (len(correct) != 2 or len({p.family for p in group}) != 2):
                raise ValueError("Incomplete operator orders")
            counts[style] += int(all(correct))
            for key, vals in outcomes.items():
                bins[key].append(int(all(vals)))
    return dict(
        families=n,
        difficulty=d,
        names=[counts[0], n],
        wording=[counts[1], n] if paired else None,
        slices={k: [sum(v), len(v)] for k, v in bins.items()},
    )


@torch.inference_mode()
def review(model, tok, state, *, n=64):
    snapshot = _fingerprint(model)
    t = ticket(state, snapshot)
    was_training = model.training
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Fence and clear gradients before review")
    try:
        reader = LibraryReader(model.eval(), tok, loops=8)
        results, retention = {}, {}
        for i, k in enumerate(state["skills"]):

            def separate(d, i=i):
                return measure(reader, seed(t["seed"], i, d, "retention"), i, d, n, False)["names"]

            for b in k["baselines"]:
                d = b["difficulty"]
                retention[f"{i}/{d}"] = separate(d)
            if i in selected(state["update"]):
                d = k["difficulty"]
                r = measure(reader, seed(t["seed"], i, "fresh"), i, d, n)
                if k["passes"]:
                    r["baseline"] = separate(d)
                results[SKILLS[i]] = r
        return dict(**t, results=results, retention=retention)
    finally:
        model.core.unmerge_entry_lora()
        model.train(was_training)
        if _fingerprint(model) != snapshot or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Review changed model or gradients")


@torch.inference_mode()
def battery(model, tok, address, per_domain=16):
    """Phase diagnostics stay separate from decisions and use fresh development families."""
    from dev_slm.data.worlds import DOMAINS
    from dev_slm.eval.transfer_metrics import summarize
    from dev_slm.eval.world_probes import probes

    was_training = model.training
    snapshot = _fingerprint(model)
    try:
        reader = LibraryReader(model.eval(), tok, loops=8)
        gen = WorldGenerator(seed(address, "battery"), "development")
        rows = []
        for domain, spec in enumerate(DOMAINS["development"]):
            for j in range(per_domain):
                for p in probes(gen, domain, j):
                    row, _ = trial(reader, p, calls=4, rank=True)
                    rows.append(dict(row, domain=spec.noun, world=j))
        report = summarize(rows, seed=address, draws=10000)
        report.pop("prior_action_counts", None)
        return report
    finally:
        model.core.unmerge_entry_lora()
        model.train(was_training)
        if _fingerprint(model) != snapshot:
            raise RuntimeError("Diagnostic changed state")
