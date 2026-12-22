"""Incremental dependency discovery, proposal scoring and independent verification."""

from decimal import localcontext

import torch

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v72.support import Support
from dev_slm_liquid.v76.program import Program as Previous
from dev_slm_liquid.v76.program import execute, number, render, strings, votes

from .credit import Credit
from .planning import ARITH, construct, evaluate, proposals


def root_need(request):
    if request.operator == "cooling":
        return request.operands[0].removesuffix(" requires cooling above")
    return request.operands[0]


def question(need):
    if need.endswith(" uses"):
        return f"Which part does {need[:-5]} use?"
    if need.endswith(" requires cooling above"):
        return f"Above what temperature does {need.removesuffix(' requires cooling above')} require cooling?"
    return f"What is the value of {need}?"


class Program(Previous):
    def __init__(self, request, catalog, options):
        super().__init__(request, catalog, options.program_prior)
        self.options = options
        self.credit = None
        self.context = None
        self.facts = ()
        self.evidence = []
        self.chain = []
        self.waiting = request.operator == "cooling"
        if self.waiting:
            self.goals[0].remaining = root_need(request)

    def schedule(self, model, q, decisions):
        # Rank all unresolved nodes instead of committing to a hard-coded tree.
        self.log = {}
        pending = [i for i, g in enumerate(self.goals) if g.value is None and not g.error]
        if not pending:
            self.focus = ()
            return torch.zeros_like(q)
        first = min(self.goals[i].attempts for i in pending)
        pending = [i for i in pending if self.goals[i].attempts == first]
        keys = strings(model, self.tok, q, [self.goals[i].remaining for i in pending])
        score = votes(decisions if self.options.neural_plans else None, "decompose", keys)
        self.index = pending[int(score.detach().argmax())]
        g = self.goals[self.index]
        g.attempts += 1
        self.focus = tuple(self.tok.encode(g.remaining))
        self.log.update(slot=self.index, subgoal=g.remaining)
        return unit(score.softmax(0) @ keys) if decisions and self.options.neural_plans else torch.zeros_like(q)

    def advance(self, model, q, decisions, packed):
        g = self.goals[self.index]
        before = g.remaining
        n = len(g.sources)
        signal = super().advance(model, q, decisions, packed)
        if len(g.sources) > n:
            self.chain.append((before, g.sources[-1]))
            if self.waiting and self.index == 0 and g.value is not None:
                g.remaining = g.value + " requires cooling above"
                g.value = None
                self.waiting = False
                self.log["unlocked"] = g.remaining
        self.log["dependencies"] = tuple(self.chain)
        return signal

    def finish(self, model, q, decisions):
        if any(g.value is None for g in self.goals):
            return super().finish(model, q, decisions)
        self.ready = True
        self.need = ""
        self.emission = self.context = self.credit = None
        values = tuple(g.value for g in self.goals)
        req = self.request
        try:
            pairs, answers, keys, words, op, hyp, synth, plan = proposals(
                model, self.tok, q, decisions, req, values, self.prior, self.options.neural_plans
            )
        except (ValueError, ArithmeticError):
            self.support = Support(False, "incompatible operands")
            return torch.zeros_like(q)
        sources = tuple(dict.fromkeys(uid for g in self.goals for uid in g.sources))
        tokens = tuple(tuple(self.tok.encode(x)) for x in answers)
        # When all legal operations produce the same Boolean answer the
        # observation cannot distinguish them. Synthesis can still learn the
        # answer relative to its logical complement.
        binary = answers[0] in ("yes", "no")
        signal = ()
        if binary:
            labels = ("yes", "no")
            scores = votes(decisions, "synthesis", strings(model, self.tok, q, labels))
            signal = (tuple(tuple(self.tok.encode(x)) for x in labels), scores)
        self.credit = Credit(
            tokens, op, hyp, synth, tuple(self.evidence), sources, (plan,) if req.inner else (), signal
        )
        # Keep all proposals differentiable even if the chosen one fails the verifier.
        posterior = (op + hyp + synth).softmax(0)
        self.context = torch.cat((keys, words, strings(model, self.tok, q, values), (posterior @ words)[None]))
        delta = (
            unit(op.softmax(0) @ keys) + unit(hyp.softmax(0) @ keys) + unit(posterior @ words)
            if decisions
            else torch.zeros_like(q)
        )
        i = int(op.detach().argmax())
        j = int(hyp.detach().argmax())
        inner, operator = pairs[i]
        actual = answers[i]
        valid = True
        self.log.update(operator=operator, inner=inner, hypothesis=pairs[j], requested=req.operator, values=values)
        if (inner or operator) in ARITH:
            args = values[:-1] if inner else values
            branch = decisions if self.options.neural_plans else None
            node, tree, update = construct(model, self.tok, q, branch, args, inner or operator, self.prior)
            delta = delta + 0.1 * update
            valid = (inner or operator) != "difference" or node.ids == (0, 1)
            result = node.value
            if inner:
                limit = number(values[-1])
                result = {"above": result > limit, "below": result < limit, "equal": result == limit}[operator]
                if len(args) == 2 and inner in ("sum", "difference"):
                    methods = strings(model, self.tok, q, ["combine", "isolate"])
                    method = votes(branch, "decompose", methods)
                    if branch:
                        delta = delta + 0.1 * unit(method.softmax(0) @ methods)
                    if int(method.detach().argmax()) == 1:
                        inverse = "difference" if inner == "sum" else "sum"
                        right = execute(inverse, (values[-1], args[1]))
                        left = number(args[0])
                        result = {"above": left > right, "below": left < right, "equal": left == right}[operator]
                        tree = (f"(2 {inverse} 1)", f"0 {operator} previous")

            with localcontext() as ctx:
                ctx.prec = 128
                actual = render(result)
            self.log["tree"] = tree
        if (op == op.max()).sum() != 1 or (hyp == hyp.max()).sum() != 1:
            self.support = Support(False, "undecided operation")
            return delta
        if (
            i != j
            or not valid
            or pairs[i] != (req.inner, req.operator)
            or actual != evaluate(req.operator, values, req.inner)
        ):
            self.support = Support(False, "operation disagreement")
            return delta
        ids = tokens[i]
        if not ids or any(k < 16 or k == 272 for k in ids) or self.tok.decode(list(ids)) != actual:
            self.support = Support(False, "unrepresentable conclusion")
            return delta
        labels = ["yes", "no"] if actual in ("yes", "no") else list(dict.fromkeys(answers))
        lexical = votes(decisions, "synthesis", strings(model, self.tok, q, labels))
        weights = (lexical + lexical.new_tensor([2.5 * self.prior * (s == actual) for s in labels])).softmax(0)
        if (weights == weights.max()).sum() != 1:
            self.support = Support(False, "undecided conclusion")
            return delta
        strength = (1.5 + lexical[labels.index(actual)] + op.softmax(0)[i] * hyp.softmax(0)[i]).sigmoid()
        self.emission = (tuple(tuple(self.tok.encode(s)) for s in labels), weights, strength)
        self.support = Support(True, "derived", ids, sources)
        self.facts = (req, values, actual)
        self.log["proposal"] = labels[int(weights.detach().argmax())]
        return delta
