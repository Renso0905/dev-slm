"""Mix a selected source distribution directly into the decoder's action probabilities."""

import torch


def evidence_mixture(route, token, evidence, valid):
    """Fold gated evidence into the single-copy action, preserving its joint probability.

    Evidence is subnormalized. Any unassigned probability stays with the entire
    ordinary decoder, including generation, spans and ordinary single copies.
    """
    if evidence.shape != token.shape:
        raise ValueError("Expected a gated candidate per source")
    with torch.autocast(token.device.type, enabled=False):
        evidence = evidence.float().masked_fill(~valid[:, None], 0)
        mass = evidence.sum(-1, keepdim=True)
        # Keep a finite residual even for a saturated gate or a rounded path.
        evidence = evidence / mass.clamp_min(1.0) * (1 - 1e-6)
        mass = evidence.sum(-1, keepdim=True)
        base = route + torch.log1p(-mass)
        joint = evidence + (base[..., 1:2] + token).exp()
        copy = joint.sum(-1, keepdim=True)
        conditional = (joint.clamp_min(1e-38).log() - copy.clamp_min(1e-38).log()).masked_fill(
            ~valid[:, None], -torch.inf
        )
        mixed = torch.cat((base[..., :1], copy.clamp_min(1e-38).log(), base[..., 2:]), -1)
        active = mass > 0
        return torch.where(active, mixed, route), torch.where(active, conditional, token)
