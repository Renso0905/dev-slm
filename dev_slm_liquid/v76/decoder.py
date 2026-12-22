"""Compete neural conclusion proposals with the existing word and copy distributions."""

import torch

from dev_slm_liquid.v74.decoder import Decoder as Parent


class Decoder(Parent):
    def routes(self, model, result, h, positions):
        gen, token, span = super().routes(model, result, h, positions)
        if result.emission is None:
            return gen, token, span
        sequences, weights, strength = result.emission
        offset = positions - result.boundary
        extra = torch.zeros_like(gen)
        for seq, w in zip(sequences, weights, strict=True):
            tokens = positions.new_tensor(seq)
            target = tokens[offset.clamp(0, len(seq) - 1)]
            mass = ((offset >= 0) & (offset < len(seq))).float() * w * strength
            extra = extra.scatter_add(1, target[:, None], mass[:, None])
        remaining = (1 - extra.sum(-1, keepdim=True)).clamp_min(0)
        return gen * remaining + extra, token * remaining, span * remaining
