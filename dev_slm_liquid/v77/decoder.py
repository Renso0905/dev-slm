"""Causal full-vocabulary synthesis with semantic verification on release."""

import re
from dataclasses import replace
from decimal import Decimal, InvalidOperation

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v76.decoder import Decoder as Previous


class Decoder(Previous):
    def routes(self, model, result, h, positions):
        # In explanation mode no precomputed string or pointer is used to
        # generate the proof. Keep the inherited paths for normal replies.
        free = result.options.explain and result.context is not None
        base = replace(result, emission=None) if free else result
        word, token, span = super().routes(model, base, h, positions)
        if result.context is None:
            return word, token, span
        state = result.synthesis if result.synthesis is not None else torch.zeros_like(h[0])
        address = unit(h.float() + state)
        memory = unit(result.context.float())
        weights = (address @ memory.T / (h.size(-1) ** 0.5)).float().softmax(-1)
        hidden = unit(address + weights @ memory)
        vocab = F.linear(hidden, model.tokens.weight).float().softmax(-1)
        gate = (
            torch.ones(len(h), device=h.device)
            if free
            else 0.35 * F.cosine_similarity(address, hidden).float().sigmoid()
        )
        mass = gate[:, None] * (positions >= result.boundary)[:, None]
        return word * (1 - mass) + vocab * mass, token * (1 - mass), span * (1 - mass)


def accepts(result, tok, ids):
    if not result.support.sufficient or not ids:
        return False
    if result.support.accepts(ids):
        return True
    if not result.proof or not result.options.generate_conclusions or any(i < 16 or i == 272 for i in ids):
        return False
    req, values, expected = result.proof
    text = " ".join(tok.decode(list(ids)).casefold().split()).removesuffix(".")
    if expected in ("yes", "no"):
        truth = expected == "yes"
        return text in (("yes", "true", "it is true") if truth else ("no", "false", "it is false"))
    # Numeric paraphrases or an arbitrary-length equation over precisely
    # the cited operands. Never execute generated source or accept extra claims.
    try:

        def decimal(s):
            if not re.fullmatch(r"-?(?:\d{1,128}(?:\.\d{1,64})?|\.\d{1,64})", s):
                raise ValueError("Non-numeric response")
            return Decimal(s)

        if "=" not in text:
            prefix = re.fullmatch(r"(?:(?:the )?(answer|result|sum|difference|product) is )?(.+)", text)
            return bool(
                prefix
                and prefix[1] in (None, "answer", "result", req.operator)
                and decimal(prefix[2]) == decimal(expected)
            )
        left, answer = text.split("=")
        if decimal(answer.strip()) != decimal(expected):
            return False
        op = {"sum": r"\+", "product": r"[×*]", "difference": "-"}[req.operator]
        # Whitespace around subtraction distinguishes a sign from an operator.
        parts = re.split(r"\s+" + op + r"\s+" if op == "-" else r"\s*" + op + r"\s*", left.strip())
        given = list(map(decimal, parts))
        source = list(map(decimal, values))
        return given == source if op == "-" else sorted(given) == sorted(source)
    except (ValueError, InvalidOperation, KeyError):
        return False
