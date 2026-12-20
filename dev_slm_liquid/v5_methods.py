"""Opt-in Core optimizers, causal depth mixing and text-only objectives for #60."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.train.optim import _adjust_muon_lr, _apply_decoupled_wd, _zeropower_via_newtonschulz

from .efficiency import optimizer


@dataclass(frozen=True)
class Recipe:
    core: str = "normuon"
    rho: bool = False
    order: bool = False
    depth: bool = False
    auxiliary: str = "none"

    def __post_init__(self):
        if self.core not in ("normuon", "vs", "nsr", "mona") or self.auxiliary not in ("none", "top", "mtp", "soft"):
            raise ValueError("Invalid v5 method")


RECIPES = {
    "outer32": Recipe(),
    "vs": Recipe(core="vs"),
    "nsr": Recipe(core="nsr"),
    "mona": Recipe(core="mona"),
    "rho": Recipe(rho=True),
    "order": Recipe(order=True),
    "curriculum": Recipe(rho=True, order=True),
    "depth": Recipe(depth=True),
    "top": Recipe(auxiliary="top"),
    "mtp": Recipe(auxiliary="mtp"),
    "soft": Recipe(auxiliary="soft"),
    "vs_top": Recipe("vs", True, True, True, "top"),
    "nsr_soft": Recipe("nsr", True, True, True, "soft"),
    "mona_soft": Recipe("mona", True, True, True, "soft"),
    "rho_depth": Recipe(rho=True, depth=True),
}


class CoreUpdate(torch.optim.Optimizer):
    """Pre-orthogonalization variants. Retain outer32's shape scaling and cautious decay."""

    def __init__(self, params, method, lr):
        if method not in ("vs", "nsr", "mona"):
            raise ValueError("Invalid Core optimizer")
        super().__init__(params, dict(lr=lr, method=method, beta=0.95))

    @staticmethod
    def proxy(g, state, method, beta):
        if not state:
            state.update(step=0, m=torch.zeros_like(g), v=torch.zeros_like(g))
            if method == "mona":
                state["previous"] = torch.zeros_like(g)
        state["step"] += 1
        m, v = state["m"], state["v"]
        if method == "mona":
            v.lerp_(g - state["previous"], 0.1)
            state["previous"].copy_(g)
            return m.mul_(beta).add_(g + v)
        diff = m - g
        v.mul_(beta).addcmul_(diff, diff, value=beta * (1 - beta))
        m.lerp_(g, 1 - beta)
        correction = 1 - beta ** state["step"]
        look = g + m * (beta / ((1 - beta) * correction))
        var = v / correction
        denom = var if method == "vs" else look.square() + 1000 * var
        return look * torch.rsqrt(denom + 1e-8)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                update = self.proxy(p.grad, self.state[p], group["method"], group["beta"])
                u = _zeropower_via_newtonschulz(update)
                _apply_decoupled_wd(p, u, lr=lr, weight_decay=0.1, use_cautious_wd=True)
                p.add_(u.float(), alpha=-_adjust_muon_lr(lr, "match_rms_adamw", p.shape))


def make_optimizer(model, recipe, lr):
    opt = optimizer(model, lr, columns=True, scope="outer")
    if recipe.core != "normuon":
        (group,) = opt.muon.param_groups
        opt.muon = CoreUpdate(group["params"], recipe.core, lr)
    return opt


class DepthMixer(nn.Module):
    """Add a token-local query to the learned headwise depth query. Start at exact baseline."""

    def __init__(self, width=256, rank=16):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, states, norm, query):
        # B x time x depth x channels. Keys and values never cross time or rows.
        keys = norm(states).float()
        delta = self.up(F.silu(self.down(keys[:, :, -1]))).float()
        q = (query.float().flatten() + delta / 8).unflatten(-1, (-1, 64))
        scores = (keys.unflatten(-1, (-1, 64)) * q.unsqueeze(2)).sum(-1)
        mixed = states.float().unflatten(-1, (-1, 64)) * scores.softmax(2).unsqueeze(-1)
        return mixed.sum(2).flatten(-2).to(states.dtype)


def top_loss(logits, labels, width=4):
    """ListNet over next distinct occurrences. Shorten windows at story ends."""
    future = F.pad(labels, (0, width - 1), value=-1).unfold(1, width, 1)
    repeated = (future[..., None] == future.unsqueeze(-2)).tril(-1).any(-1)
    scores = -torch.arange(width, device=labels.device, dtype=torch.float32)
    target = scores.expand_as(future).masked_fill(repeated | (future < 0), -torch.inf).softmax(-1)
    logp = F.log_softmax(logits.float(), -1).gather(-1, future.clamp_min(0))
    return -(target * logp).sum(-1).mean()


def auxiliary_loss(kind, head, embedder, hidden, labels):
    # Share detached lexical rows. Only the predictor and earlier hidden states get auxiliary gradients.
    x = hidden if kind == "top" else hidden[:, :-1]
    logits = F.linear(head(x), embedder.emb.weight.detach()).float()
    if kind == "top":
        return top_loss(logits, labels)
    if kind == "mtp":
        return F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten())
    if kind != "soft":
        raise ValueError("Unknown auxiliary")
    with torch.no_grad():
        teacher = embedder.project_logits(hidden[:, 1:]).float().softmax(-1)
    return F.kl_div(logits.log_softmax(-1), teacher, reduction="none").sum(-1).mean()


class Curriculum:
    """Four queues ordered by parent surprisal. Use each row exactly once."""

    def __init__(self, ref, batch):
        if ref.shape[0] % (4 * batch):
            raise ValueError("Need four equal queues of whole batches")
        order = ref.mean(-1).argsort(stable=True).view(4, -1, batch)
        self.queues = [list(reversed(q.unbind())) for q in order]
        self.means = ref.mean(-1)[order].mean((1, 2)).tolist()
        self.progress = [0.0] * 4
        self.steps = len(ref) // batch

    def next(self, step):
        # Start easy, move to harder material. Prioritize levels where recent gain is positive.
        target = 3 * step / (self.steps - 1)
        choices = [j for j, q in enumerate(self.queues) if q]
        j = min(choices, key=lambda k: abs(k - target) - self.progress[k])
        return j, self.queues[j].pop()

    def observe(self, j, loss):
        gain = self.means[j] - loss
        self.progress[j] = 0.5 * self.progress[j] + 0.5 * math.tanh(gain)
        self.means[j] = 0.75 * self.means[j] + 0.25 * loss
