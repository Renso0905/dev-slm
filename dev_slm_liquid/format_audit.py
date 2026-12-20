"""Decode the realized training stream independently of the format sampler."""

import torch

from .context_play import BATCH, FIRST, MOVES, SECOND
from .format_train import ALT_A, ALT_B, ALTERNATE, ARMS, FOLLOWUP, ORDERS
from .interaction_eval import audit_rules
from .pass_report import require
from .wheels import symbols


def canonical(tok, rows, orders=ORDERS):
    """Recover the latent move and the order/vocabulary code from the actual words."""
    rings, _, stop = symbols(tok)
    words = [tok.encode(" " + w)[0] for w in (*FIRST, *SECOND, *ALT_A, *ALT_B)]
    size = max(int(rings.max()), max(words), int(rows.max())) + 1
    role = torch.full((size,), -1)
    role[rings.flatten()] = 0
    role[words] = torch.tensor([1, 1, 2, 2] * 2)
    original = torch.arange(size)
    original[words[4:]] = torch.tensor(words[:4])
    moves = rows.view(-1, BATCH, MOVES, 5)
    prefix = moves[..., :3]
    axis = role[prefix]
    seq = 9 * axis[..., 0] + 3 * axis[..., 1] + axis[..., 2]
    allowed = [sum("XAB".index(c) * k for c, k in zip(order, (9, 3, 1), strict=True)) for order in orders]
    require(bool((axis >= 0).all() and torch.isin(seq, torch.tensor(allowed)).all()), "Unseen arrangement in training")
    decoded = prefix.gather(-1, axis.argsort(-1))
    base = original[decoded]
    a = decoded[..., 1] != base[..., 1]
    b = decoded[..., 2] != base[..., 2]
    require(not bool((a & b).any()), "Held-out vocabulary combination")
    require(bool((moves[..., 4] == stop).all()), "Missing boundary")
    latent = torch.cat((base, moves[..., 3:]), -1)
    return latent.view_as(rows), seq * 3 + a.long() + 2 * b.long()


def verify(tok, rows):
    require(set(rows) == set((*ARMS, *FOLLOWUP)), "Incomplete arms")
    fixed = rows["fixed"]
    mask = torch.arange(len(fixed)) % 3 != 2
    audit_rules(tok, {"agreement": fixed})
    # Check the shared single-cue subset separately, reusing the existing two-offset audit.
    single = fixed.clone()
    single[1::3] = fixed[::3]
    audit_rules(tok, {"single": single})
    codes = {}
    for name, data in rows.items():
        require(torch.equal(data[~mask], fixed[~mask]), "Different rehearsal")
        latent, code = canonical(tok, data[mask], ALTERNATE if name in FOLLOWUP else ORDERS)
        require(torch.equal(code[:, ::2], code[:, 1::2]), "Changed format between twins")
        if name not in ("shuffled", "positions_null"):
            require(torch.equal(latent, fixed[mask]), "Changed latent play")
        codes[name] = code
    require(codes["fixed"].unique().numel() == 1, "Variable fixed control")
    separate, mixed = codes["separate"], codes["mixed"]
    require(bool((separate == separate[:, :, :1]).all()), "Format changed within a separate play")
    require(bool((mixed != mixed[:, :, :1]).any()), "No within-play variation")
    require(
        mixed.unique().numel() == 12 and torch.equal(mixed.sort(1).values, separate.sort(1).values),
        "Different presentation counts",
    )
    x, y = (rows[a][mask].view(-1, 2, MOVES, 5) for a in ("mixed", "shuffled"))
    require(
        torch.equal(x[..., :3], y[..., :3])
        and torch.equal(x.sort(1).values, y.sort(1).values)
        and not torch.equal(x, y),
        "Changed shuffled observations",
    )
    # Verify the actual post-hoc substitution in both the real and null streams.
    for primary, alternate in zip(("mixed", "shuffled"), FOLLOWUP, strict=True):
        before = rows[primary][mask].view(-1, BATCH, MOVES, 5)
        after = rows[alternate][mask].view_as(before)
        expected = before.clone()
        # AXB has the wheel word in the middle. No other primary template does.
        rings, _, _ = symbols(tok)
        change = torch.isin(before[..., 1], rings)
        require(bool(change.any()), "Missing AXB examples")
        expected[change] = before[change][:, [2, 1, 0, 3, 4]]
        require(torch.equal(expected, after), "Changed more than AXB to BXA")
