"""Small typed language of questions. No action can write memory or invoke external code."""

import re
from dataclasses import dataclass
from decimal import Decimal

import torch

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v72.support import Support


@dataclass(frozen=True)
class Request:
    operator: str
    operands: tuple[str, ...]
    candidates: tuple[str, ...]
    inner: str = ""


def parse(text):
    """Only expose operations justified by the visible syntax. Never parse a target."""
    text = text.strip(" .?!").casefold()
    if not text or re.search(r"\b(?:not|never|unless|except)\b", text):
        return None
    m = re.fullmatch(r"(?:what is (?:the )?)?(sum|difference) of (.+?) and (.+)", text)
    if m:
        return Request(m[1], (m[2], m[3]), ("sum", "difference"))
    m = re.fullmatch(r"are (.+?) (and|or) (.+?) true", text)
    if m:
        return Request(m[2], (m[1], m[3]), ("and", "or"))
    m = re.fullmatch(r"is (.+?) (above|greater than|below|less than|equal to) (.+)", text)
    if m:
        op = {"greater than": "above", "less than": "below", "equal to": "equal"}.get(m[2], m[2])
        child = re.fullmatch(r"(?:the )?(sum|difference) of (.+?) and (.+)", m[1])
        if child:
            return Request(op, (child[2], child[3], m[3]), ("above", "below", "equal"), child[1])
        return Request(op, (m[1], m[3]), ("above", "below", "equal"))
    # Explicit toy policy. Satisfying one recorded condition conveys no general safety verdict.
    m = re.fullmatch(r"does (.+?) satisfy (?:the )?cooling rule", text)
    if m:
        s = m[1]
        return Request(
            "cooling",
            (s + " uses requires cooling above", s + " temperature", s + " cooling"),
            ("cooling", "above", "below"),
        )
    return None


def number(text):
    if not re.fullmatch(r"-?(?:\d{1,12}(?:\.\d{1,8})?|\.\d{1,8})", text):
        raise ValueError("Expected a bounded number in common units")
    return Decimal(text)


def boolean(text):
    if text not in ("true", "false", "available", "unavailable", "yes", "no"):
        raise ValueError("Expected explicit truth value")
    return text in ("true", "available", "yes")


def execute(op, values):
    """Typed operations, no evaluation of supplied code."""
    if op in ("and", "or"):
        x, y = map(boolean, values)
        return x and y if op == "and" else x or y
    if op == "cooling":
        limit, observed, available = values
        has_cooling = boolean(available)
        return number(observed) <= number(limit) or has_cooling
    x, y = map(number, values[:2])
    return {"above": x > y, "below": x < y, "equal": x == y, "sum": x + y, "difference": x - y}[op]


def render(result):
    if isinstance(result, bool):
        return "yes" if result else "no"
    return format(result.normalize(), "f") if result else "0"


def strings(model, tok, q, labels):
    ids = [torch.tensor(tok.encode(label), device=q.device, dtype=torch.long) for label in labels]
    return torch.stack([model.tokens(row).float().mean(0) for row in ids])


def votes(decisions, name, keys):
    return decisions.scores(name, keys) if decisions else keys.new_zeros(len(keys))


@dataclass
class Goal:
    remaining: str
    value: str | None = None
    sources: tuple = ()
    error: str = ""
    attempts: int = 0


class Program:
    """The controller schedules one bounded subgoal per pass. Only retrieved edges can advance it."""

    def __init__(self, request, catalog, prior):
        self.prior = prior
        self.request = request
        self.catalog = catalog
        self.tok = catalog.codec.tok
        self.goals = [Goal(x) for x in request.operands]
        self.observed = {}
        # Only address metadata is used to distinguish unavailable facts from
        # existing ones which have not yet fit in the retrieval or step budget.
        self.addresses = {}
        for f in catalog.facts.values():
            name = self.tok.decode(list(f.subject)).strip() + " " + self.tok.decode(list(f.predicate)).strip()
            self.addresses.setdefault(name, set()).add((f.subject, f.predicate))
        self.support = Support(False, "incomplete program")
        self.need = ""
        self.emission = None
        self.ready = False
        self.focus = ()
        self.index = 0
        self.method = None
        self.log = {}

    def matching(self, goal):
        words = goal.remaining.split(" ")
        for i in range(2, len(words) + 1):
            yield from self.addresses.get(" ".join(words[:i]), ())

    def schedule(self, model, q, decisions):
        # A soft address carries gradients. Its hard counterpart actually changes the next search.
        pending = [i for i, g in enumerate(self.goals) if g.value is None and not g.error]
        self.log = {}
        if not pending:
            self.focus = ()
            return torch.zeros_like(q)
        fewest = min(self.goals[i].attempts for i in pending)
        pending = [i for i in pending if self.goals[i].attempts == fewest]
        strategy = torch.zeros_like(q)
        if self.request.inner:
            # Equivalent trees. (a+b)>c can also be executed as a>(c-b).
            # Commit to a decomposition once, before any operand is retrieved.
            if self.method is None:
                methods = ("combine", "isolate")
                codes = strings(model, self.tok, q, methods)
                policy = votes(decisions, "decompose", codes)
                self.method = methods[int(policy.detach().argmax())]
                if decisions:
                    strategy = unit(policy.softmax(0) @ codes)
            self.log["tree"] = self.method
            first = (0, 1) if self.method == "combine" else (1, 2)
            pending = [i for i in pending if i in first] or pending
        labels = [self.goals[i].remaining for i in pending]
        keys = strings(model, self.tok, q, labels)
        scores = votes(decisions, "decompose", keys)
        self.index = pending[int(scores.detach().argmax())]
        goal = self.goals[self.index]
        goal.attempts += 1
        self.focus = tuple(self.tok.encode(goal.remaining))
        self.log.update(subgoal=goal.remaining, slot=self.index)
        return strategy + unit(scores.softmax(0) @ keys) if decisions else torch.zeros_like(q)

    def advance(self, model, q, decisions, packed):
        self.observed.update((i, self.catalog.facts[i]) for i in packed if i in self.catalog.facts)
        tok = self.tok

        def text(ids):
            return tok.decode(list(ids)).strip()

        goal = self.goals[self.index]
        if goal.value is not None or goal.error:
            return torch.zeros_like(q)
        candidates = []
        for i, f in self.observed.items():
            prefix = text(f.subject) + " " + text(f.predicate)
            if goal.remaining == prefix or goal.remaining.startswith(prefix + " "):
                candidates.append((i, f, prefix))
        if not candidates:
            return torch.zeros_like(q)
        # Rank legal relations and competing grounded records separately.
        rel = strings(model, tok, q, [p for _, _, p in candidates])
        values = strings(model, tok, q, [text(f.obj) for _, f, _ in candidates])
        scores = votes(decisions, "relation", rel) + votes(decisions, "hypothesis", values)
        i, f, prefix = candidates[int(scores.detach().argmax())]
        page = self.catalog.book.pages[i]
        self.log.update(selected=page.uid, alternatives=len(candidates))
        addresses = set(self.matching(goal))
        if len(addresses) != 1 or len(self.catalog.alternatives[0, f.subject, f.predicate]) != 1:
            goal.error = "ambiguous evidence"
        elif (f.subject, f.predicate) in self.catalog.unsettled or not page.uid:
            goal.error = "unconfirmed evidence"
        else:
            goal.sources += (page.uid,)
            tail = goal.remaining[len(prefix) :].strip()
            if tail:
                goal.remaining = text(f.obj) + " " + tail
            else:
                goal.value = text(f.obj)
        return unit(scores.softmax(0) @ values) if decisions else torch.zeros_like(q)

    def finish(self, model, q, decisions):
        missing = [g for g in self.goals if g.value is None]
        if missing:
            unresolved = [g for g in missing if g.error]
            missing = unresolved or [g for g in missing if not any(self.matching(g))]
            if not missing:
                self.need = ""
                self.support = Support(False, "reasoning or retrieval budget exhausted")
                return torch.zeros_like(q)
            labels = [g.remaining for g in missing]
            keys = strings(model, self.tok, q, labels)
            scores = votes(decisions, "missing", keys)
            selected = missing[int(scores.detach().argmax())]
            self.need = selected.remaining
            self.log.update(missing=self.need)
            reason = selected.error or "missing premise"
            self.support = Support(False, reason)
            return unit(scores.softmax(0) @ keys) if decisions else torch.zeros_like(q)
        self.ready = True
        self.need = ""
        values = [g.value for g in self.goals]
        ops = self.request.candidates
        keys = strings(model, self.tok, q, ops)
        # Optional comparison arm only. The default has zero rule preference.
        logits = votes(decisions, "operation", keys)
        syntax = self.prior * logits.new_tensor([2.0 if op == self.request.operator else 0.0 for op in ops])
        logits = logits + syntax
        operator = ops[int(logits.detach().argmax())]
        self.log.update(operator=operator, requested=self.request.operator, values=tuple(values))
        self.emission = None
        delta = unit(logits.softmax(0) @ keys) if decisions else torch.zeros_like(q)
        try:
            args = values
            if self.request.inner:
                # Check the selected execution against the literal expression.
                a, b, c = values
                mid = render(execute(self.request.inner, (a, b)))
                literal = (mid, c)
                if self.method == "isolate":
                    inverse = "difference" if self.request.inner == "sum" else "sum"
                    args = (a, render(execute(inverse, (c, b))))
                else:
                    args = literal
                if execute(operator, literal) != execute(operator, args):
                    raise ValueError("Decompositions disagree")
                self.log.update(tree=self.method, computed=tuple(args))
            answers = [render(execute(op, args)) for op in ops]
        except ValueError:
            self.support = Support(False, "incompatible operands")
            return delta
        # Compete executable hypotheses. A wrong program cannot be certified
        # just because it happens to produce the same token on this instance.
        labels = list(dict.fromkeys(answers))
        if "yes" in labels or "no" in labels:
            labels = ["yes", "no"]
        outcome = answers[ops.index(operator)]
        words = strings(model, self.tok, q, labels)
        scores = votes(decisions, "hypothesis", keys + strings(model, self.tok, q, answers)) + syntax
        best = ops[int(scores.detach().argmax())]
        self.log.update(hypothesis=best)
        if decisions:
            delta = delta + unit(scores.softmax(0) @ keys)
        # Never let the order of the candidate table break an undecided policy tie.
        if (logits == logits.max()).sum() != 1 or (scores == scores.max()).sum() != 1:
            self.support = Support(False, "undecided operation")
            return delta
        if operator != self.request.operator or best != operator:
            self.support = Support(False, "operation disagreement")
            return delta
        ids = tuple(self.tok.encode(outcome))
        if not ids or any(i < 16 or i == 272 for i in ids) or self.tok.decode(list(ids)) != outcome:
            self.support = Support(False, "unrepresentable conclusion")
            return delta
        sources = tuple(dict.fromkeys(uid for g in self.goals for uid in g.sources))
        self.support = Support(True, "derived", ids, sources)
        # Let the language decoder compete with candidate conclusions. Verify the
        # actual emitted sequence in the session independently of its probability.
        lexical = votes(decisions, "synthesis", words)
        prior = lexical.new_tensor([2.5 if s == outcome else 0.0 for s in labels])
        weight = (lexical + self.prior * prior).softmax(0)
        if (weight == weight.max()).sum() != 1:
            self.support = Support(False, "undecided conclusion")
            return delta
        confidence = logits.softmax(0)[ops.index(operator)] * scores.softmax(0)[ops.index(operator)]
        strength = (1.5 + lexical[labels.index(outcome)] + confidence).sigmoid()
        self.emission = (tuple(tuple(self.tok.encode(s)) for s in labels), weight, strength)
        self.log.update(proposal=labels[int(weight.detach().argmax())])
        if decisions:
            delta = delta + unit(weight @ words)
        return delta
