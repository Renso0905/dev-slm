"""Local signed modes at posterior means. No audit signal is used by the optimizer."""

import torch


def audit(cell, step, code, head, channel, *, posterior=None, prior=None):
    if cell.arm in ("A", "G") or (head == "rate" and cell.arm == "F"):
        raise ValueError("Requested channel has no bilinear projection")
    if head not in ("candidate", "rate") or step.z.ndim != 1:
        raise ValueError("Select one event and one preactivation")
    z = step.z.detach().double()
    weights = {k:p for k,p in cell.named_parameters() if p.requires_grad}
    gate = 2 * (cell.G.weight.double() @ code.double()).sigmoid() if hasattr(cell, "G") else 1.0
    row = cell.H.weight[channel] if head == "candidate" else cell.L.weight[channel]
    regulation = step.gain.detach() if head == "candidate" and cell.design is None else 1.0
    gains = gate * regulation
    mat = cell.A.weight.double().T @ ((row.double() * gains)[:, None] * cell.B.weight.double())
    q = (mat + mat.T) / 2
    values, vectors = torch.linalg.eigh(q.detach())
    order = values.abs().argsort(descending=True)
    values, vectors = values[order], vectors[:, order]
    terms = values * (vectors.T @ z).square()
    energy = values.square().sum()
    observed = row.detach() @ (step.product.detach() * regulation)
    result = dict(
        zero_energy=bool(energy == 0),
        score=float(terms.sum()),
        relative_error=float((terms.sum() - observed).abs() / observed.abs().clamp_min(1e-8)),
        energy={},
        protection=None,
    )
    if energy > 0:
        result["energy"] = {n: float(values[:n].square().sum() / energy) for n in (1, 4, 8)}
        if posterior is not None:
            u = vectors[:, 0]
            grads = torch.autograd.grad(u @ q @ u, tuple(weights.values()), allow_unused=True)

            def variance(sigmas):
                return sum(
                    (g.double() * sigmas[k].double()).square().sum() for k, g in zip(weights, grads) if g is not None
                )

            before, after = variance(prior), variance(posterior)
            if before > 1e-20:
                result["protection"] = float(torch.log((before + 1e-30) / (after + 1e-30)))

    def remove(z, candidate, rate):
        target = candidate if head == "candidate" else rate
        edited = target.clone()
        edited[..., channel] -= (values[0] * (z.double() @ vectors[:, 0]).square()).to(target.dtype)
        return (edited, rate) if head == "candidate" else (candidate, edited)

    return result, remove
