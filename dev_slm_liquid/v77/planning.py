"""Build a reduction tree from live operand states. Bound both arity and precision."""

import itertools
import re
from dataclasses import dataclass
from decimal import localcontext

import torch

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v76.program import Request, execute, number, render, strings, votes
from dev_slm_liquid.v76.program import parse as previous

ARITH = ("sum", "difference", "product")
COMPARE = ("above", "below", "equal")


def parse(text):
    text = " ".join(text.casefold().strip(" .?!").split())
    if re.search(r"\b(?:not|never|unless|except|nor)\b|[?!]", text):
        return None
    m = re.fullmatch(r"does (.+?) exceed (.+)", text)
    if m:
        text = f"is {m[1]} above {m[2]}"
    text = text.replace(" higher than ", " above ").replace(" lower than ", " below ")
    if re.search(r"\b(?:above|below) or\b", text):
        return None
    m = re.fullmatch(r"is (.+?) (above|below|equal to|greater than|less than) (.+)", text)
    clause = m[1] if m else text
    group = re.fullmatch(r"(?:what is )?(?:the )?(sum|product|difference) of (.+)", clause)
    if group:
        args = tuple(re.split(r", (?:and )?| and ", group[2]))
        if not 2 <= len(args) <= 5 or not all(args) or (group[1] == "difference" and len(args) != 2):
            return None
        if m:
            op = {"equal to": "equal", "greater than": "above", "less than": "below"}.get(m[2], m[2])
            return Request(op, args + (m[3],), COMPARE, group[1])
        return Request(group[1], args, ARITH if len(args) == 2 else ("sum", "product"))
    return previous(text)


def reduce_values(op, values):
    if op == "product":
        result = number(values[0])
        for x in values[1:]:
            result *= number(x)
        return result
    if op == "sum":
        return sum(map(number, values))
    return execute(op, values)


def evaluate(op, values, inner=""):
    with localcontext() as ctx:
        ctx.prec = 128
        if inner:
            a = reduce_values(inner, values[:-1])
            b = number(values[-1])
            return render({"above": a > b, "below": a < b, "equal": a == b}[op])
        return render(reduce_values(op, values))


@dataclass
class Node:
    ids: tuple
    key: torch.Tensor
    value: object
    expression: str


def construct(model, tok, q, decisions, values, op, prior):
    """Choose operands at each step, feeding the merged state into the next choice.

    For subtraction the operand order is a real policy decision. The verifier
    checks direction even if the two operands happen to be equal.
    """
    vecs = strings(model, tok, q, values)
    nodes = [Node((i,), k, number(x), str(i)) for i, (x, k) in enumerate(zip(values, vecs, strict=True))]
    trace = []
    update = torch.zeros_like(q)
    with localcontext() as ctx:
        ctx.prec = 128
        while len(nodes) > 1:
            edges = list(
                itertools.permutations(range(len(nodes)), 2)
                if op == "difference"
                else itertools.combinations(range(len(nodes)), 2)
            )
            keys = torch.stack(
                [unit(nodes[i].key + 0.5 * nodes[j].key + nodes[i].key * nodes[j].key) for i, j in edges]
            )
            policy = votes(decisions, "decompose", keys)
            if op == "difference":
                policy = policy + policy.new_tensor([2.0 * prior, 0.0])
            pick = int(policy.detach().argmax())
            i, j = edges[pick]
            left, right = nodes[i], nodes[j]
            x, y = left.value, right.value
            result = {"sum": x + y, "difference": x - y, "product": x * y}[op]
            symbol = {"sum": "+", "difference": "-", "product": "*"}[op]
            expr = f"({left.expression}{symbol}{right.expression})"
            trace.append(expr)
            context = unit(policy.softmax(0) @ keys) if decisions else update
            update = update + context
            merged = Node(left.ids + right.ids, unit(keys[pick] + context), result, expr)
            nodes = [z for k, z in enumerate(nodes) if k not in (i, j)] + [merged]
        return nodes[0], tuple(trace), update


def proposals(model, tok, q, view, req, values, prior, neural_plans=True):
    # Form all type-compatible programs. The current prompt never supplies
    # a target token. The literal semantics are checked separately at release.
    modes = (ARITH if len(values) == 3 else ("sum", "product")) if req.inner else ("",)
    if not neural_plans:
        modes = (req.inner,)
    pairs = tuple(itertools.product(modes, req.candidates))
    answers = tuple(evaluate(op, values, inner) for inner, op in pairs)
    keys = strings(model, tok, q, [op for _, op in pairs])
    words = strings(model, tok, q, answers)
    op = votes(view, "operation", keys)
    if req.inner:
        mid = strings(model, tok, q, [inner for inner, _ in pairs])
        decompose = votes(view if neural_plans else None, "decompose", mid)
        keys = keys + mid
    else:
        decompose = torch.zeros_like(op)
    hyp = votes(view, "hypothesis", keys + words)
    synth = votes(view, "synthesis", words)
    bias = op.new_tensor([2.0 * prior * int(pair == (req.inner, req.operator)) for pair in pairs])
    return pairs, answers, keys, words, op + decompose + bias, hyp + bias, synth, decompose
