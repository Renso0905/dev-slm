"""BACA v3. Scoped delta memory and call-local token steering."""

from copy import copy
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .architecture import Architecture
from .liquid import Liquid


@dataclass(frozen=True)
class V3(Architecture):
    """A: vector + roles. B: matrix + residual. C: matrix + roles. D: C + memory query."""

    variant: str = "D"
    learned_pool: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.variant not in ("A", "B", "C", "D") or type(self.learned_pool) is not bool:
            raise ValueError("Expected a v3 variant and boolean pooling flag")
        if self.sensory_only or self.condition_anchor or (self.learned_pool and not self.matrix):
            raise ValueError("Incompatible v3 control")

    @property
    def matrix(self):
        return self.variant != "A"

    @property
    def parameters(self):
        return (
            15456
            + (4352 if self.matrix else 0)
            + (256 if self.learned_pool else 0)
            + (8192 if self.variant == "B" else 1024)
            + (4096 if self.variant == "D" else 0)
        )


class RelationalLiquid(Liquid):
    """The cell still computes one 32-channel update per event, independent of Core depth."""

    def __init__(self, design):
        super().__init__("BACA", design=design)
        self.matrix = design.matrix
        if self.matrix:
            self.W_k = nn.Linear(256, 16, bias=False)
            self.query_adapter = nn.Linear(16, 16, bias=False)
            nn.init.eye_(self.query_adapter.weight)
            if design.learned_pool:
                self.key_pool = nn.Parameter(torch.zeros(256))
        if design.variant != "B":
            del self.O
            self.O_rel = nn.Linear(32, 32, bias=False)
            nn.init.zeros_(self.O_rel.weight)
        if design.variant == "D":
            self.O_mem = nn.Linear(32, 128, bias=False)
            nn.init.zeros_(self.O_mem.weight)

    def address(self, features, span, action_span=None):
        """Write address from visible subject features, separate from action/outcome pooling."""
        with torch.autocast(features.device.type, enabled=False):
            x = features.float()
            if self.design.learned_pool:
                subject = (x @ self.key_pool).softmax(0) @ x
            elif span:
                start, end = span
                if not 0 <= start < end <= len(x):
                    raise ValueError("Subject outside observation")
                subject = x[start:end].mean(0)
                mode = getattr(self.design, "addressing", "device")
                if action_span and mode != "device":
                    left, right = action_span
                    if not end <= left < right <= len(x):
                        raise ValueError("Invalid action span")
                    action = x[left:right].mean(0)
                    compound = getattr(self.design, "compound", "sum")
                    if compound == "sum":
                        subject = action if mode == "action" else subject + action
                    else:
                        # Equalize span scales before a multiplicative conjunction.
                        u = F.rms_norm(subject, (256,), eps=1e-6)
                        v = F.rms_norm(action, (256,), eps=1e-6)
                        if compound == "normalized":
                            subject = u + v
                        else:
                            subject = u * v if compound == "product" else u + v + u * v
            else:
                subject = x.mean(0)
            return F.normalize(self.W_k(subject), dim=-1)

    def forward(self, x, h, *, address=None, **kwargs):
        if not self.matrix:
            return super().forward(x, h, **kwargs)
        if address is None or h.shape[-2:] != (32, 16) or address.shape[-1:] != (16,):
            raise ValueError("Expected a 32x16 slot and a 16-dimensional address")
        with torch.autocast(x.device.type, enabled=False):
            k = F.normalize(address.float(), dim=-1)
            matrix = h.float()
            old = (matrix @ k.unsqueeze(-1)).squeeze(-1)
            step = super().forward(x, old, **kwargs)
            # step.h already includes the candidate, learned clock and regulated write.
            delta = (step.h - old).unsqueeze(-1) * k.unsqueeze(-2)
            return replace(step, h=matrix + delta)

    def recall(self, state, x):
        """Read a frozen slot or causal [batch, time, ...] slot sequence without writing."""
        with torch.autocast(x.device.type, enabled=False):
            if not self.matrix:
                return state.float()[:, None] if state.ndim == 2 else state.float()
            if state.shape[-2:] != (32, 16):
                raise ValueError("Expected 32x16 relational memory")
            if state.ndim == 3:
                state = state[:, None]
            q = F.normalize(self.query_adapter(self.W_k(x.float())), dim=-1)
            return (state.float() @ q.unsqueeze(-1)).squeeze(-1)

    def memory_delta(self, state, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.O_mem(self.recall(state, x))


def address_penalty(keys):
    """Optional diagnostic for distinct addresses only. Never repel repeated instances of one subject."""
    if keys.ndim != 2 or keys.size(1) != 16:
        raise ValueError("Expected one 16-dimensional key per distinct subject")
    if len(keys) < 2:
        return keys.sum() * 0
    unit = F.normalize(keys.float(), dim=-1)
    off = ~torch.eye(len(keys), device=keys.device, dtype=torch.bool)
    return (unit @ unit.T)[off].square().mean()


def routed_bias(model, x, memory, delta):
    """Preserve the Unified chunk layout, validity mask and null score for a steered query."""
    query = F.normalize(model.w_q_mem(x.float()).float() + delta, dim=-1)
    if memory.n_chunks > 1:
        padding = memory.n_chunks * memory.chunk_size - x.size(1)
        if padding < 0:
            raise ValueError("Insufficient evidence chunks")
        query = F.pad(query, (0, 0, 0, padding)).reshape(-1, memory.chunk_size, query.size(-1))
    keys = memory.k_tok_live
    if keys is None:
        keys = memory.k_ep_live[memory.chunk_tok_ep_idx]
    scores = torch.bmm(query, keys.transpose(1, 2)) * model.mem_temperature()
    scores = scores.masked_fill(~memory.chunk_tok_valid[:, None, :], float("-inf"))
    null = scores.new_zeros((*scores.shape[:2], 1))
    if model.null_mem_bias is not None:
        null = null + model.null_mem_bias.float()
    return torch.cat((scores, null), dim=-1).unsqueeze(1).to(x.dtype)


def routed_read(manager, scope, prompt, adjustment, *, calls=4, budget=96):
    """Bind ranking to this read only. The catalog retains scope, expansion and budget checks."""
    if adjustment is None:
        return manager.read(scope, prompt, calls=calls, budget=budget)
    view = copy(manager)

    def rank(scope, terms, links):
        candidates = manager._rank(scope, terms, links)
        scores = adjustment(tuple(candidates))
        if len(scores) != len(candidates):
            raise ValueError("Expected one score per candidate")
        priority = [1 / (i + 1) + delta for i, delta in enumerate(scores)]
        order = sorted(range(len(candidates)), key=priority.__getitem__, reverse=True)
        return [candidates[i] for i in order]

    view._rank = rank
    return view.read(scope, prompt, calls=calls, budget=budget)


@torch.no_grad()
def rank_adjustment(model, tok, prompt):
    """Change in cosine similarity from the liquid query. Zero routing preserves BM25 order."""
    device = model.cell.P.weight.device
    ids = tok.encode(prompt)
    if not ids or len(ids) + len(tok.reg_ids) + 16 > model.cfg.max_seq_len:
        raise ValueError("Invalid memory query length")
    base, steered = model.retrieval_queries(torch.tensor([ids], device=device))
    change = (steered - base)[0]
    if not change.any():
        return None

    @torch.no_grad()
    def score(hits):
        # One bounded set per search. No hidden catalog entries or answer alternatives.
        weights = []
        for hit in hits:
            if len(hit.ids) > 96:
                weights.append(0.0)
                continue
            tokens = torch.tensor([hit.ids], device=device)
            allow = torch.ones(len(hit.ids), len(hit.ids), device=device, dtype=torch.bool)
            features = model.forward_prelude_hidden(tokens, attention_allow_mask=allow)
            key = F.normalize(model.w_k_mem(features.float().mean(1)), dim=-1)[0]
            weights.append(float(key @ change))
        return weights

    return score
