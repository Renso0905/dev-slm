"""BACA v4. Transient evidence, soft directional reads and a depth-local entity pointer."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dev_slm.model.recursive import EncodedEpisodicMemory

from .relational import V3
from .trajectory import PassSelector
from .walk import RelationWalk


@dataclass(frozen=True)
class V4(V3):
    """D plus evidence binding. Controls change computation without changing capacity."""

    bridge: bool = True
    reverse: bool = True
    support: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.variant != "D" or any(type(x) is not bool for x in (self.bridge, self.reverse, self.support)):
            raise ValueError("Expected D and boolean v4 controls")

    @property
    def parameters(self):
        return super().parameters + 32 * 32 + 32 + 32 * 48 + 32 * 32 + 16 * 32 + 17 * 5


@dataclass(frozen=True)
class V41(V4):
    """Use only completed causal action spans. Unstructured records retain v4 addressing."""

    addressing: str = "combined"
    path_copy: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.addressing not in ("device", "action", "combined") or self.learned_pool:
            raise ValueError("Expected device, action or combined span addressing")
        if type(self.path_copy) is not bool:
            raise ValueError("Expected a boolean path control")

    @property
    def parameters(self):
        return super().parameters + (257 if self.path_copy else 0)


@dataclass(frozen=True)
class V412(V41):
    """Independent controls, all off the legacy initialization path."""

    compound: str = "hybrid"
    routing: str = "query"
    controlled: bool = True
    fixed_gate: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.compound not in ("sum", "normalized", "product", "hybrid") or self.routing not in (
            "none",
            "query",
            "record",
        ):
            raise ValueError("Unknown binding or routing control")
        if self.addressing != "combined" or not self.path_copy:
            raise ValueError("4.1.2 requires structured combined keys and path copying")
        if type(self.controlled) is not bool or type(self.fixed_gate) is not bool:
            raise ValueError("Expected boolean controls")

    @property
    def parameters(self):
        return super().parameters + (1025 if self.routing != "none" else 0) - (257 if self.fixed_gate else 0)


@dataclass(frozen=True)
class V413(V412):
    """Two gated evidence factors. No task-specific token IDs or relation labels."""

    def __post_init__(self):
        super().__post_init__()
        if self.routing != "query" or self.fixed_gate:
            raise ValueError("v4.1.3 requires query routing and a learned pointer gate")

    @property
    def parameters(self):
        return super().parameters + 64 * 32 + (64 + 32) * 2 * 16 + 2


@dataclass(frozen=True)
class V414(V413):
    """Retain the evidence router and isolate recognized subjects in each liquid slot."""

    subject_capacity: int = 16

    def __post_init__(self):
        super().__post_init__()
        if type(self.subject_capacity) is not int or not 1 <= self.subject_capacity <= 16:
            raise ValueError("Expected between 1 and 16 subject states per context")


@dataclass(frozen=True)
class V415(V414):
    """One directed hop per Core pass, with an optional unaligned initialization."""

    aligned: bool = True

    def __post_init__(self):
        super().__post_init__()
        if type(self.aligned) is not bool or not self.bridge:
            raise ValueError("Expected an enabled bridge and boolean alignment")

    @property
    def parameters(self):
        return super().parameters + 64 * 32 + 64 + 32 * 32


@dataclass(frozen=True)
class V416(V415):
    """Shared trajectory selector, optional latent relation codes and dual-pass loss."""

    readout: str = "A"

    def __post_init__(self):
        super().__post_init__()
        if self.readout not in ("A", "B", "C") or not self.aligned:
            raise ValueError("Expected an aligned A, B or C reader")

    @property
    def parameters(self):
        return super().parameters + 2 * 32 * 32 + (64 * 32 + 32 * 16 if self.readout != "A" else 0)


@dataclass(frozen=True)
class V417(V416):
    """Selected evidence competes directly with all ordinary decoder actions."""

    def __post_init__(self):
        super().__post_init__()
        if self.readout != "A":
            raise ValueError("v4.1.7 uses the A trajectory reader")


@dataclass(frozen=True)
class V418(V417):
    """Local revision of private subject matrices. Reuses all v4.1.7 weights."""

    adaptive_revision: bool = True

    def __post_init__(self):
        super().__post_init__()
        if type(self.adaptive_revision) is not bool:
            raise ValueError("Expected boolean revision policy")


class FactorRouter(nn.Module):
    """A content-addressed conjunction over the visible history and each individual record."""

    def __init__(self):
        super().__init__()
        self.metric = nn.Linear(64, 32, bias=False)
        self.stimulus = nn.Linear(64, 32, bias=False)
        self.context = nn.Linear(32, 32, bias=False)
        self.threshold = nn.Parameter(torch.zeros(2))

    def forward(self, memory, ids, embedding, request, mask, *, control=None):
        if control is not None and (self.training or control not in ("off", "fixed", "identity", "metric")):
            raise ValueError("Expected a frozen routing control")
        # [B,T,H] visibility, where H includes cached tokens. Never pool a future suffix.
        b, t, _ = request.shape
        h = ids.size(1)
        if mask is None:
            visible = torch.ones(t, h, device=ids.device, dtype=torch.bool).tril(h - t)
            visible = visible.expand(b, -1, -1)
        else:
            visible = (mask[:, 0] == 0).expand(b, t, h)
        chunks = memory.n_chunks
        width = memory.chunk_size if chunks > 1 else t
        rows = b * chunks
        src = memory.sources
        valid = memory.evidence.valid
        ep = memory.chunk_tok_ep_idx
        fact = src.origins[..., 1]
        same = (ep[:, :, None] == ep[:, None, :]) & (fact[:, :, None] == fact[:, None, :])
        within = (same & valid[:, :, None] & valid[:, None, :]).float()

        # Basal branches match token identity and a learned metric in parallel.
        token = F.rms_norm(embedding(ids).float(), (64,), eps=1e-5)
        keys = F.normalize(self.metric(embedding(src.ids).float()), dim=-1)
        query = F.normalize(self.metric(token), dim=-1).repeat_interleave(chunks, 0)
        exact = ids.repeat_interleave(chunks, 0)[:, :, None] == src.ids[:, None, :]
        identity = (exact.float() @ within).clamp_max(1)
        affinity = (12 * (query @ keys.transpose(1, 2) - 0.60)).sigmoid()
        association = (affinity @ within).clamp_max(1)
        support = torch.stack((identity, association), dim=1)
        # Each branch penalizes missing evidence relative to the best visible record.
        # Unrepresented words cannot veto every record. No normalization across chunks.
        deficit = support - support.amax(-1, keepdim=True)
        stimulus = self.stimulus(token).view(b, h, 2, 16).transpose(1, 2)
        live = self.context(F.rms_norm(request, (32,), eps=1e-5)).view(b, t, 2, 16).transpose(1, 2)
        gates = (live @ stimulus.transpose(2, 3) / 4 + self.threshold[None, :, None, None]).sigmoid()
        if control == "off":
            gates = torch.zeros_like(gates)
        elif control == "fixed":
            gates = torch.full_like(gates, 0.5)
        elif control in ("identity", "metric"):
            selected = (1, 0) if control == "identity" else (0, 1)
            gates = gates * gates.new_tensor(selected)[None, :, None, None]
        gates = gates * visible[:, None]
        gates = F.pad(gates, (0, 0, 0, width * chunks - t))
        gates = gates.reshape(b, 2, chunks, width, h).transpose(1, 2).reshape(rows, 2, width, h)
        # Summing log gains multiplies the two local vetoes before the start softmax.
        return 8 * (gates @ deficit).sum(1)


@dataclass(frozen=True)
class Evidence:
    valid: Tensor
    keys: Tensor
    values: Tensor
    matrix: Tensor
    forward: Tensor
    reverse: Tensor
    links: Tensor
    summary: Tensor

    def expand_batch(self, size):
        return Evidence(**{k: x.expand(size, *x.shape[1:]) for k, x in vars(self).items()})


@dataclass(kw_only=True)
class BoundMemory(EncodedEpisodicMemory):
    evidence: Evidence

    def expand_batch(self, batch_size):
        base = super().expand_batch(batch_size)
        return BoundMemory(**vars(base), evidence=self.evidence.expand_batch(batch_size))


def _with_null(scores, allowed):
    """A row can decline all edges, including when the complete row is masked."""
    return F.pad(scores.masked_fill(~allowed, -torch.inf), (0, 1)).softmax(-1)[..., :-1]


class Binding(nn.Module):
    def __init__(self, design):
        super().__init__()
        self.design = design
        # Reuse the two contextual pointer projections. No ID-dependent trainable table.
        self.roles = nn.Linear(32, 32, bias=False)
        self.pool = nn.Linear(32, 1, bias=False)
        self.write = nn.Linear(32, 48, bias=False)
        self.transform = nn.Linear(32, 32, bias=False)
        self.context = nn.Linear(16, 32, bias=False)
        self.controls = nn.Linear(16, 5)
        nn.init.zeros_(self.controls.bias)
        if isinstance(design, V412) and design.routing != "none":
            self.request = nn.Linear(32, 16, bias=False)
            self.record = nn.Linear(32, 16, bias=False)
            self.strength = nn.Parameter(torch.zeros(()))
        if isinstance(design, V413):
            self.factors = FactorRouter()
        if isinstance(design, V415):
            self.walk = RelationWalk(aligned=design.aligned)
        if isinstance(design, V416):
            self.selector = PassSelector()
            if isinstance(design, V417):
                self.walk.specific = True
            if design.readout != "A":
                self.walk.enable_codes()

    def encode(self, memory):
        src = memory.sources
        if src is None:
            return memory
        with torch.autocast(src.start.device.type, enabled=False):
            valid = src.valid & memory.chunk_tok_valid
            pair = valid.unsqueeze(2) & valid.unsqueeze(1)
            ep = memory.chunk_tok_ep_idx
            fact = src.origins[..., 1]
            same = (ep[:, :, None] == ep[:, None, :]) & (fact[:, :, None] == fact[:, None, :])
            within = same & pair
            equal = src.ids[:, :, None] == src.ids[:, None, :]
            # Exact, local identity joins survive a bijective renaming of visible IDs.
            links = F.normalize((equal & ~same & pair).float(), p=1, dim=-1)
            features = torch.cat((src.start, src.end), -1).float().masked_fill(~valid[..., None], 0)
            features = F.rms_norm(features, (32,), eps=1e-5)
            left, right = self.roles(features).chunk(2, dim=-1)
            affinity = 6 * (F.normalize(left, dim=-1) @ F.normalize(right, dim=-1).transpose(1, 2))
            allowed = within & ~equal
            forward = _with_null(affinity, allowed)
            reverse = _with_null(affinity.transpose(1, 2), allowed)

            # One pooled key/value per visible record. Each row of a record repeats its
            # summary, so divide by its token count. Parallel delta writes from zero
            # avoid assigning meaning to catalog order or changing the persistent bank.
            logits = self.pool(features).transpose(1, 2).masked_fill(~within, -1e9)
            weights = logits.softmax(-1) * within
            summary = weights @ features
            address, payload = self.write(summary).split((16, 32), dim=-1)
            mass = valid.float() / within.sum(-1).clamp_min(1)
            scale = mass / mass.sum(-1, keepdim=True).clamp_min(1).sqrt()
            matrix = payload.tanh().transpose(1, 2) @ (F.normalize(address, dim=-1) * scale[..., None])
            evidence = Evidence(valid, F.normalize(left, dim=-1), features, matrix, forward, reverse, links, summary)
            return BoundMemory(**vars(memory), evidence=evidence)

    def step(self, memory, query, previous, request=None, factors=None, walk_inputs=None):
        """All state is per token and per chunk. Carry it only between Core passes."""
        with torch.autocast(query.device.type, enabled=False):
            ev = memory.evidence
            batch, length, _ = query.shape
            width = memory.chunk_size if memory.n_chunks > 1 else length
            rows = batch * memory.n_chunks

            def pack(x):
                extra = width * memory.n_chunks - length
                if extra < 0:
                    raise ValueError("Insufficient v4 evidence chunks")
                return F.pad(x.float(), (0, 0, 0, extra)).reshape(rows, width, -1)

            def unpack(x):
                return x.reshape(batch, -1, x.size(-1))[:, :length]

            q = F.normalize(pack(query), dim=-1)
            direction, carry, strength, support, mix = self.controls(q).sigmoid().split(1, dim=-1)
            scores = 6 * (q @ ev.keys.transpose(1, 2))
            if hasattr(self, "request"):
                # One score per record, broadcast to its eligible positions. The
                # capacity control sees the record alone with identical projections.
                keys = F.normalize(self.record(ev.summary), dim=-1)
                if self.design.routing == "query":
                    live = F.normalize(self.request(pack(request)), dim=-1)
                    relevance = live @ keys.transpose(1, 2)
                else:
                    local = F.normalize(self.request(ev.summary), dim=-1)
                    relevance = (local * keys).sum(-1)[:, None]
                scores = scores + 6 * self.strength.sigmoid() * relevance
            if hasattr(self, "factors"):
                if factors is None:
                    raise ValueError("Missing causal evidence factors")
                scores = scores + factors
            start = _with_null(scores, ev.valid[:, None])
            history = pointer = None
            if previous is not None and self.design.bridge:
                history, pointer = pack(previous).split((32, ev.valid.size(1)), dim=-1)
                start = torch.lerp(start, pointer @ ev.links, carry)
            target = start @ ev.forward
            if self.design.reverse:
                target = torch.lerp(target, start @ ev.reverse, direction)
            if hasattr(self, "walk"):
                if walk_inputs is None:
                    raise ValueError("Missing causal walk inputs")
                ids, embedding, mask, *progress = walk_inputs
                target = self.walk(memory, ids, embedding, length, mask, pointer, target, *progress)
            # Unmatched or diffuse paths can steer attention toward the existing null
            # value. The language model still decides whether to emit an abstention.
            confidence = target.square().sum(-1, keepdim=True).clamp(0, 1)
            null = 2 * support * (1 - 2 * confidence) if self.design.support else torch.zeros_like(support)
            null = null * ev.valid.any(-1)[:, None, None]
            bias = torch.cat((6 * strength * target, null), dim=-1)
            value = target @ ev.values
            if history is not None:
                value = value + self.transform(history).tanh() * self.context(q).tanh() * target.sum(-1, keepdim=True)
            state = value.tanh()
            read = torch.lerp(q @ ev.matrix.transpose(1, 2), state, mix)
            return unpack(read), unpack(torch.cat((state, target), -1)), bias.unsqueeze(1)
