"""In-memory causal interventions. Only used during evaluation. No oracle in the model."""

from contextlib import ExitStack, contextmanager

import torch
from torch.nn import functional as F

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit

from .session import generate
from .spec import Options


def book(tok, lines, episodic=False):
    return Book(
        tuple(Passage(str(i), tuple(tok.encode(s)), "test", i if episodic else None) for i, s in enumerate(lines))
    )


def read(m, t, q, data, **settings):
    x = torch.tensor(t.encode(q, add_bos=True), device=m.initial.device)
    return m(x, len(x) - 1, data, Options(separator=t.encode("|")[0], **settings), tokenizer=t)


def ask(m, t, q, lines, *, episodic=False, steps=8, **settings):
    with MemoryManager(t) as db:
        scope = Scope("fixture", time=10000, session="audit")
        if lines:
            commit(
                db,
                scope,
                [
                    Record(str(i), "x", "episodic" if episodic else "semantic", s, "demo", start=i if episodic else 0)
                    for i, s in enumerate(lines)
                ],
            )
        opts = Options(grounded=True, adaptive=True, separator=t.encode("|")[0], **settings)
        return generate(m, db, scope, q, options=opts, steps=steps)


@contextmanager
def intervene(m, t, name, label):
    """Override one head for one evaluation and always restore normal execution."""
    if m.training or torch.is_grad_enabled():
        raise RuntimeError("Evaluation only")

    def hook(module, args, out):
        if isinstance(label, str):
            index = torch.tensor(t.encode(label), device=out.device)
            return 24 * F.normalize(m.tokens(index).float().mean(0), dim=0)
        return label * out

    handle = m.executive.heads[name].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def interventions(m, t):
    rows = ["press|temperature|85", "press|limit|70"]
    query = "is press temperature above press limit?"
    results = {}
    for head, values in {
        "operation": ("above", "below"),
        "hypothesis": ("above", "below"),
        "synthesis": ("yes", "no"),
        "decompose": ("12", "19"),
        "missing": ("press limit", "press temperature"),
        "query": ("press", "limit"),
        "relation": (100, -100),
    }.items():
        results[head] = []
        for choice in values:
            lines, q = list(rows), query
            if head == "decompose":
                lines = ["north|count|12", "south|count|9", "depot|limit|19"]
                q = "sum of north count and south count and depot limit"
            elif head == "missing":
                lines = ["other|state|open"]
            elif head == "query":
                lines += [f"unit {i}|limit|red" for i in range(24)]
                lines += [f"press {i}|temperature|green" for i in range(24)]
            elif head == "relation":
                lines = ["press|lever|red", "press|part|green"]
                q = "press"
            # Hold the other final decisions constant for a controlled
            # comparison. No rule prior is used in either direction.
            with ExitStack() as stack:
                op, answer = ("sum", "40") if head == "decompose" else ("above", "yes")
                for name, value in (("operation", op), ("hypothesis", op), ("synthesis", answer)):
                    if name != head:
                        stack.enter_context(intervene(m, t, name, value))
                stack.enter_context(intervene(m, t, head, choice))
                r = ask(m, t, q, lines)
            program = r.trace[-1].get("program", {})
            results[head].append(
                dict(
                    forced=choice,
                    reply=t.decode(r.ids),
                    proposed=t.decode(list(r.proposed)),
                    verified=r.verified,
                    action=r.action,
                    reason=r.reason,
                    request=r.request,
                    operator=program.get("operator"),
                    hypothesis=program.get("hypothesis"),
                    tree=program.get("tree"),
                    computed=program.get("tree"),
                    edge=r.trace[0].get("edge", (None,))[0],
                    candidates=tuple(i.split("/")[0].split(".")[-1] for i in r.trace[0]["fetched"]),
                    keywords=r.trace[0].get("keywords"),
                    first_focus=r.trace[0].get("focus"),
                )
            )
    return results
