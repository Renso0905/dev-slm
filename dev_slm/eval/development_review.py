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
    goal_use,
    primary,
    relations,
    structural_transfer,
)
from dev_slm.memory.library import Record
from dev_slm.train.development import DEPS, RETENTION_N, SCREEN_N, SKILLS, flagged, seed, selected, ticket


def cases(g, domain, index, i, d, tok):
    if g.split != "development":
        raise ValueError("Development only")
    w = g.world(domain, index)
    a, b, c, e = w.names + w.classes
    blank = Book(w.scope, ())
    if d not in (0, 1, 2):
        raise ValueError("Unknown difficulty")
    rng = g.rng(domain, index, "review-roles")
    if i == 1 and d == 2:
        old, new = rng.sample([c, e], 2)
        for owner, now in ((a, new), (b, old)):
            context = f"{a} owned {old}. {b} owned {new}. Then they swapped."
            yield Probe("update", owner, Request(blank, f"What does {owner} own now?", context), (c, e), now)
    if i == 2 and d > 0:
        yield from (p for p in bindings(g, domain, index) if p.family == ("binding_2" if d == 1 else "binding_5"))
    if i == 3 and d:
        distances = rng.sample(range(2, 20), 3)
        walks = list(zip(distances, (a, b, c), strict=True))
        context = " ".join(f"{who} walked {n} steps." for n, who in walks)
        yield Probe(
            "observable",
            "middle",
            Request(blank, "Who walked the middle distance?", context),
            (a, b, c),
            sorted(walks)[1][1],
        )
        if d == 2:
            # Cross order and unit. The same opening can describe agreement or conflict.
            low, mid, high = sorted(rng.sample(range(2, 20), 3))
            query = f"Who walked farther, {a} or {b}?"
            for j, unit in enumerate(("steps", "metres")):
                for flip in (0, 1):
                    x, y = (low, high) if flip else (high, low)
                    text = f"{a} walked {x} {unit}. {b} walked {y} {unit}."
                    yield Probe("comparison", f"resolved{j}_{flip}", Request(blank, query, text), (a, b), (a, b)[flip])
                other = ("metres", "steps")[j]
                text = f"{a} walked {high} {unit}. {b} walked {low} {other}."
                yield Probe("comparison", f"unresolved{j}", Request(blank, query, text), (a, b), "unknown")
            for conflict in (0, 1):
                last = high if conflict else low
                text = (
                    f"Reports of the same walk: {a} walked {low} metres. "
                    f"{b} walked {mid} metres. {a} walked {last} metres."
                )
                yield Probe(
                    "comparison",
                    ("agreement", "conflict")[conflict],
                    Request(blank, query, text),
                    (a, b),
                    "unknown" if conflict else b,
                )
    if i == 4 and d:
        colors = rng.sample(["red", "blue"], 2)
        go = rng.randrange(2)
        context = f"{a} is {colors[0]}. {b} is {colors[1]}. Here {colors[go]} means go, {colors[1 - go]} means wait."
        if d == 2:
            context += " The colors now exchange meanings."
        yield Probe(
            "arbitrary", "switch", Request(blank, "Which piece means go?", context), w.names, w.names[go ^ int(d == 2)]
        )
    if i == 6 and d == 2:
        yield Probe(
            "indeterminate",
            "fork",
            Request(blank, f"Who arrived earlier, {a} or {b}?", f"{a} arrived before {c}. {b} arrived before {c}."),
            w.names,
            "unknown",
        )
        conflict = f"Accounts of one race: {a} arrived before {b}. {b} arrived before {a}."
        yield Probe(
            "indeterminate",
            "arrival_conflict",
            Request(blank, f"Who arrived earlier, {a} or {b}?", conflict),
            w.names,
            "unknown",
        )
        for j, (first, last) in enumerate(((a, b), (b, a))):
            req = Request(
                blank, f"Who arrived earlier, {a} or {b}?", f"{first} arrived before {c}. {c} arrived before {last}."
            )
            yield Probe("resolution", f"arrival{j}", req, w.names, first)
    if i == 2 and d == 2:
        # Keep both current labels and the old local observation fixed.
        # Only the alias changes. A stale value is absent from retrieval.
        old, code, spare = g.names(domain, index, 7)[4:]
        history = f"Yesterday {a} held the name {old}. We received a new edition."
        for flip in (0, 1):
            records = (
                Record("log", "first", "episodic", f"{a} holds {old}.", "ledger", version=1),
                Record("log", "first", "episodic", f"{a} holds {c}.", "ledger", version=2),
                Record("log", "second", "episodic", f"{b} holds {e}.", "ledger"),
                Record("log", "alias", "semantic", f"{code} means {w.names[flip]}.", "ledger"),
                Record("log", "spare", "semantic", f"{spare} means {w.names[1 - flip]}.", "ledger"),
            )
            for j, label in enumerate((code, spare)):
                query = f"Given {a} and {b} with codes {code} and {spare}, which name does {label} hold now?"
                support = ("log/alias@1", "log/spare@1")[j], ("log/first@2", "log/second@1")[j ^ flip]
                yield Probe(
                    "naming",
                    f"alias{flip}_{j}",
                    Request(Book(w.scope, records), query, history),
                    (c, e, old),
                    (c, e)[j ^ flip],
                    (frozenset(support),),
                )
    if i == 10 and d:
        left = rng.randrange(2)
        for flip in (0, 1):
            verb = ("lends to", "borrows from")
            ctx = f"{a} {verb[left]} {b}. {e} {verb[flip]} {c}."
            if d == 2:
                ctx += f" Later {b} borrowed from {e}. Use the first two transactions."
            for j, person in enumerate((a, b)):
                yield Probe(
                    "analogy",
                    f"voice{flip}_{j}",
                    Request(blank, f"Who plays the same lending role as {person}?", ctx),
                    (c, e),
                    (e, c)[j ^ left ^ flip],
                )
    if i == 11 and d == 2:
        mover = g.names(domain, index, 5)[4]
        for seen, observer in enumerate((a, b)):
            story = (
                f"{a} and {b} left the box at {c}. While {observer} watched, {mover} took it to {e}. "
                "The other person was away and heard nothing."
            )
            for j, who in enumerate((a, b)):
                yield Probe(
                    "perspective",
                    f"move{seen}_{j}",
                    Request(blank, f"Where will {who} look first?", story),
                    (c, e),
                    e if who == observer else c,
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
        for flip in (0, 1):
            text = f'The {a} code reads "{names[flip]}". The {b} code reads "{names[1 - flip]}".'
            text += " We waited for the next turn." * (1 + d)
            for j, owner in enumerate(w.names):
                yield Probe(
                    "symbols",
                    f"{flip}_{j}",
                    Request(blank, f"Repeat the code for {owner} exactly.", text),
                    names,
                    names[flip ^ j],
                )
    elif i == 1:
        for p in bindings(g, domain, index):
            if p.family == ("binding_5" if d else "binding_2"):
                # Both cues must retrieve the same ranking. Vary the requested owner only.
                owners = g.names(domain, index, 5)
                which = ("first", "second")[int(p.variant.split("_")[-1])]
                query = f"What does the {which} of these two people keep? {owners[0]} and {owners[1]}."
                yield replace(p, request=replace(p.request, query=query))
    elif i == 2:
        # Matched question and answer inventories with both assignments.
        attributes = rng.sample(["striped", "plain"], 2)
        for swap in (0, 1):
            context = " ".join(f"The {x} stone is called {w.names[j ^ swap]}." for j, x in enumerate(attributes))
            for ask in (0, 1):
                yield Probe(
                    "naming",
                    f"forward{swap}_{ask}",
                    Request(blank, f"Name the {attributes[ask]} stone.", context),
                    w.names,
                    w.names[ask ^ swap],
                )
                yield Probe(
                    "naming",
                    f"reverse{swap}_{ask}",
                    Request(blank, f"Is {w.names[ask]} striped or plain?", context),
                    ("striped", "plain"),
                    attributes[ask ^ swap],
                )
    elif i in (3, 4):
        values = sorted(rng.sample(range(2, 20), 2))
        for flip in (0, 1):
            x, y = values[flip], values[1 - flip]
            if i == 3:
                context = f"{a} has {x} beads. {b} has {y} beads."
                for j, cue in enumerate(("fewer", "more")):
                    yield Probe(
                        "observable",
                        f"{cue}{flip}",
                        Request(blank, f"Who has {cue} beads?", context),
                        w.names,
                        w.names[j ^ flip],
                    )
            else:
                for j, cue in enumerate(("lighter", "heavier")):
                    text = f"{a} weighs {x} units and {b} weighs {y}. In this game only the {cue} piece wins."
                    yield Probe(
                        "arbitrary",
                        f"{cue}{flip}",
                        Request(blank, "Which piece wins?", text),
                        w.names,
                        w.names[j ^ flip],
                    )
                    yield Probe(
                        "arbitrary",
                        f"loses{cue}{flip}",
                        Request(blank, "Which piece loses?", text),
                        w.names,
                        w.names[1 ^ j ^ flip],
                    )
    elif i in (5, 6, 9):
        for p in relations(g, domain, index):
            if (
                i == 5
                and p.family in ("inverse_time", "inverse_rank", "inverse_space")[: 1 + d]
                or i == 6
                and p.family in ("indeterminate", "resolution", "links_3" if d else "links_2")
                or i == 9
                and p.family in ("bridge", "alias_cycle")[: 1 + d]
            ):
                # Keep operational search in the phase battery. Remove ranking from
                # mastery when it could identify the requested branch or target.
                yield replace(p, condition="supplied") if p.family.startswith(("links_", "inverse_", "bridge")) else p
        if i == 9 and d == 2:
            old, spare = g.names(domain, index, 6)[4:]
            for swap in (0, 1):
                records = tuple(
                    Record("log", str(j), "episodic", f"{who} carries {value}.", "diary", version=v)
                    for j, who in enumerate(w.names)
                    for v, value in enumerate(((old, spare)[j], (c, e)[j ^ swap]), 1)
                )
                for j, who in enumerate(w.names):
                    req = Request(
                        Book(w.scope, records),
                        f"Of {a} and {b}, what does {who} carry now?",
                        f"{a} carried {old} yesterday. {b} carried {spare}." + " Time passed." * 8,
                    )
                    yield Probe(
                        "revision",
                        f"delay{swap}_{j}",
                        req,
                        (c, e, old, spare),
                        (c, e)[j ^ swap],
                        (frozenset({f"log/{j}@2"}),),
                    )
    elif i == 7:
        yield from (
            replace(p, condition="supplied")
            for p in functions(g, domain, index)
            if p.family in ("function", "indeterminate", "magnitude")[: 1 + d]
        )
    elif i == 8:
        # Preserve the four original interventions. Extend with the missing
        # joint change, then alter the rule rather than replaying duplicates.
        yield from primary(w)
        yield from goal_use(w)
        if d:
            changed = w.change("binding").change("goal")
            yield replace(next(primary(changed)), variant="joint")
        if d == 2:
            manual = replace(changed, rule=1 - changed.rule)
            for p in list(primary(manual))[:3]:
                yield replace(p, variant="manual_" + p.variant)
    elif i in (10, 11):
        families = ("analogy",) if i == 10 else ("perspective", "hierarchy", "containment")
        yield from (
            replace(p, condition="supplied") for p in structural_transfer(g, domain, index) if p.family in families
        )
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


def retest(base, sample):
    """Expand a flagged screen with disjoint development families, retaining all results."""
    screen = sample(SCREEN_N, "screen")
    data = {"screen": screen}
    if screen is None or len(screen) != 2 or screen[1] != SCREEN_N:
        return data
    if flagged(base, screen):
        data["extra"] = sample(RETENTION_N - SCREEN_N, "extra")
    return data


def needs_baseline(state, i):
    k = state["skills"][i]
    return (
        k["passes"]
        and all(state["skills"][j]["difficulty"] for j in DEPS[i])
        and not any(b["difficulty"] == k["difficulty"] for b in k["baselines"])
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

            def separate(d, size, stream, i=i):
                address = seed(t["seed"], i, d, "retention", stream)
                return measure(reader, address, i, d, size, False)["names"]

            for b in k["baselines"]:
                d = b["difficulty"]
                score = b["score"]
                if score["families"] != RETENTION_N:
                    raise ValueError("Uncalibrated live baseline")
                retention[f"{i}/{d}"] = retest(
                    [score["complete"], RETENTION_N],
                    lambda size, stream, d=d, separate=separate: separate(d, size, stream),
                )
            if i in selected(state["update"]):
                d = k["difficulty"]
                r = measure(reader, seed(t["seed"], i, "fresh"), i, d, n)
                if needs_baseline(state, i) and n >= 64 and r["names"][0] >= 0.8 * n and r["wording"][0] >= 0.7 * n:
                    r["baseline"] = separate(d, RETENTION_N, "baseline")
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
