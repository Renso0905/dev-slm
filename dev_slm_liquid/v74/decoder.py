"""A legal source-position distribution shared by the token and span routes."""

import torch
from torch.nn import functional as F

from dev_slm_liquid.v72.decoder import Decoder as Previous


def endpoint(model, path, chosen, book, ev, q, options):
    if not path or not options.path_copy or not path.support().sufficient:
        return None
    hop = path.selected
    if hop.index not in chosen:
        return None
    start, end = path.facts[hop.index].slices[0 if hop.reverse else 2]
    offset = sum(len(book.pages[i].ids) for i in chosen[: chosen.index(hop.index)])
    a, b = offset + start, offset + end
    gate = model.features.emit(q, ev[a:b].mean(0))
    return a, b, gate


class Decoder(Previous):
    def routes(self, model, result, h, positions):
        gen, single, span = super().routes(model, result, h, positions)
        if not single.numel():
            return gen, single, span
        known = torch.tensor([bool(uid) for uid in result.sources], device=h.device)
        valid = (result.ids >= 16) & (result.ids != 272) & known
        # Redistribute within the copy route. Return its entire mass to
        # generation if there is no legal token.
        legal = single * valid
        total = single.sum(-1, keepdim=True)
        subtotal = legal.sum(-1, keepdim=True)
        single = legal * (total / subtotal.clamp_min(1e-30))
        gen = gen + (total - single.sum(-1, keepdim=True)).clamp_min(0) * F.linear(
            h, model.tokens.weight
        ).float().softmax(-1)
        if result.endpoint is None:
            return gen, single, span
        a, b, gate = result.endpoint
        at = positions - result.boundary
        live = (at >= 0) & (at < b - a)
        mass = (gate * live.float())[:, None]
        pointer = F.one_hot((a + at).clamp(a, b - 1), len(result.ids)).float()
        # A complete endpoint span competes as a single decoder action.
        index = next((j for j, (i, k, _, _) in enumerate(result.spans) if i == a and k + 1 == b), None)
        use_span = (at == 0)[:, None] if index is not None else torch.zeros_like(mass, dtype=torch.bool)
        dest = torch.zeros_like(span)
        if index is not None:
            dest[:, index] = use_span[:, 0].float()
        return gen * (1 - mass), single * (1 - mass) + mass * pointer * (~use_span), span * (1 - mass) + mass * dest
