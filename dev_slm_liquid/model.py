"""Call-local adapters keep the historical Unified implementation and release hashes intact."""

import sys
from copy import copy
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dev_slm.config import RECURSIVE_M3_TIERS, estimate_recursive_params
from dev_slm.eval.generalization import _fingerprint
from dev_slm.model.cooperation import ReadState
from dev_slm.model.initialize import TIER
from dev_slm.model.layers import TiedFactorizedEmbedding
from dev_slm.model.pointer import MAX_SPAN, PointerCoda, sequence_logp
from dev_slm.model.recursive import RecursiveKVCache, RecursiveSLM, _depth_attn_mix
from dev_slm.train.development_runtime import TENSORS

from .architecture import DEFAULT, Architecture, GuardedCore
from .binding import V4, V41, V412, V413, V415, V416, V417, Binding, BoundMemory
from .contexts import Bank
from .copy_path import PathSources
from .evidence_output import evidence_mixture
from .liquid import EXTRA, Liquid
from .relational import V3, RelationalLiquid, routed_bias
from .scale6_arch import BALANCED_6M, balanced_counts, initialize_balanced
from .scan import Cursor, EventCache, scan
from .trajectory import dual_pass_loss


@dataclass
class RoutingCache(RecursiveKVCache):
    routing_ids: torch.Tensor | None = None

    def expand_batch(self, batch_size):
        ids = self.routing_ids.expand(batch_size, -1)
        return RoutingCache(**vars(super().expand_batch(batch_size)), routing_ids=ids)


def pristine_reference(seed):
    """Fingerprint the unmodified backbone on this PyTorch build without advancing the caller's RNG."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return _fingerprint(RecursiveSLM(RECURSIVE_M3_TIERS[TIER]))


# The existing reviewed artifact pin is specific to the native Windows runtime.
BASE_HASH = TENSORS if sys.platform == "win32" else pristine_reference(1701)


class RotatedEmbedding(TiedFactorizedEmbedding):
    """Optional readout control. Orthogonal to the input direction before the tied projection."""

    def project_logits(self, hidden, proj_weight=None):
        if proj_weight is None:
            left, right = hidden.chunk(2, -1)
            hidden = torch.cat((-right, left), dim=-1)
        return super().project_logits(hidden, proj_weight)


class _PointerVocabulary:
    """The original Coda scores spans and tokens. Only hidden channels feed the vocabulary."""

    def __init__(self, embedder, width):
        self.embedder = embedder
        self.width = width

    def project_logits(self, hidden):
        return self.embedder.project_logits(hidden[..., : self.width])


class EventPointer(PointerCoda):
    rows = ()
    capture_path = False
    last_read = None
    selection = None
    auxiliary = None
    evidence_output = False

    def _vocabulary(self, embedder):
        if hasattr(self, "path_gate"):
            return _PointerVocabulary(embedder, self.router.in_features)
        return embedder

    def _matches(self, h, targets, src, embedder):
        return super()._matches(h, targets, src, self._vocabulary(embedder))

    def choose(self, hidden, src, embedder, *args, **kwargs):
        return super().choose(hidden, src, self._vocabulary(embedder), *args, **kwargs)

    def read_features(self, hidden, read_state):
        if not hasattr(self, "path_gate"):
            return hidden
        # Backbone features followed by (binding state, token path) pairs, newest first.
        if read_state is None or read_state.size(-1) <= 64:
            raise ValueError("Missing final binding path")
        with torch.autocast(hidden.device.type, enabled=False):
            gate = 1.0 if self.path_gate is None else self.path_gate(hidden.float()).sigmoid()
            if self.selection is None:
                path = read_state[..., 64:].float()
            else:
                binding, mem, ids, embedding, mask, progress = self.selection
                passes = read_state[..., 32:].unflatten(-1, (-1, 32 + mem.sources.ids.size(-1)))
                path = binding.selector(passes, binding.walk, mem, ids, embedding, mask, progress=progress)
            if self.evidence_output:
                return torch.cat((hidden.float(), gate * path), -1)
            bias = gate * (path + 1e-6).log()
            return torch.cat((hidden.float(), bias), -1)

    def generation_features(self, hidden):
        return hidden[..., : self.router.in_features]

    def scores(self, hidden, src):
        route, token, span = super().scores(self.generation_features(hidden), src)
        if self.evidence_output:
            route, token = evidence_mixture(route, token, hidden[..., self.router.in_features :], src.valid)
        elif hasattr(self, "path_gate"):
            bias = hidden[..., self.router.in_features :]
            if bias.shape != token.shape:
                raise ValueError("Use pointer_features=True with the matching evidence pool")
            allowed = src.valid[:, None]
            adjusted = (token + bias).masked_fill(~allowed, torch.finfo(token.dtype).min)
            token = adjusted.log_softmax(-1).masked_fill(~allowed, -torch.inf)
        if isinstance(src, PathSources):
            if self.training:
                raise ValueError("The copy path is a frozen readout intervention")
            token = src.adjust(token)
        return route, token, span

    def log_likelihood(self, h, labels, memory, embedder, chunk_tokens=4096):
        if self.capture_path:
            if self.selection is not None and self.selection[0].design.readout == "C" and self.training:
                paths = self.last_read[..., 32:].unflatten(-1, (-1, 32 + memory.sources.ids.size(-1)))[..., 32:]
                self.auxiliary = dual_pass_loss(self, h, paths, labels, memory, embedder)
            h = self.read_features(h, self.last_read)
        if not self.rows:
            return super().log_likelihood(h, labels, memory, embedder, chunk_tokens)
        batch, width = labels.shape
        # Position t predicts ID t+1. No action starting earlier may include a target after closure.
        boundary = torch.zeros_like(labels)
        for i, row in enumerate(self.rows):
            for e in row.events:
                for cut in (e.start, e.end):
                    if cut:
                        boundary[i, cut - 1] = 1
        segment = boundary.cumsum(1)
        windows = F.pad(segment, (0, MAX_SPAN - 1), value=-1).unfold(1, MAX_SPAN, 1)
        targets = F.pad(labels, (0, MAX_SPAN - 1), value=-100).unfold(1, MAX_SPAN, 1)
        targets = targets.masked_fill(windows != segment.unsqueeze(-1), -100)
        pools = memory.n_chunks
        step = memory.chunk_size if pools > 1 else width
        if (width + step - 1) // step != pools:
            raise ValueError("Incorrect memory pool count")
        actions = []
        stride = max(1, chunk_tokens // batch)
        for start in range(0, width, step):
            src = memory.sources.select(slice(start // step, None, pools))
            for t in range(start, min(start + step, width), stride):
                end = min(t + stride, start + step)
                args = h[:, t:end], targets[:, t:end], src, embedder
                if self.training and h.requires_grad:
                    actions.append(checkpoint(self._matches, *args, use_reentrant=False))
                else:
                    actions.append(self._matches(*args))
        return sequence_logp(torch.cat(actions, 1))


class ObservedPrelude(nn.Module):
    """Tap only the main token path, before loop checkpointing. Episode encodes never request V0."""

    def __init__(self, block, model, ids, cursors):
        super().__init__()
        self.block = block
        self.model = model
        self.ids = ids
        self.cursors = cursors
        self.delta = None

    def forward_cached(self, *args, **kwargs):
        result = self.block.forward_cached(*args, **kwargs)
        if kwargs.get("return_v0"):
            self.delta, self.cursors = scan(self.model, result[0], self.ids, self.cursors)
        return result

    def forward(self, *args, **kwargs):
        return self.forward_cached(*args, **kwargs)[:3]


class Unified(RecursiveSLM):
    pointer_output = False
    frozen_h = None
    calibration = None
    training_rows = ()

    def __init__(self, arm, seed, design=DEFAULT, *, size="2M"):
        if design is not None and not isinstance(design, Architecture):
            raise ValueError("Unknown architecture")
        self.design = design
        if arm not in EXTRA:
            raise ValueError("Unknown Unified arm")
        if size not in ("2M", "6M") or (size == "6M" and (arm != "BACA" or design != DEFAULT)):
            raise ValueError("6M supports only the original Unified BACA design")
        cfg = BALANCED_6M if size == "6M" else RECURSIVE_M3_TIERS[TIER]
        cfg = replace(cfg, tier=cfg.tier + "-" + arm)
        if size == "6M":
            initialize_balanced(self, cfg)
        else:
            super().__init__(cfg)
        self.arm = arm
        self.size = size
        self.seed = seed
        self.base_hash = _fingerprint(self)
        if size == "2M" and self.base_hash != (BASE_HASH if seed == 1701 else pristine_reference(seed)):
            raise ValueError("Pristine Unified initialization drift")
        # Keep the exact initialized pointer weights, including the router bias.
        pointer = EventPointer(cfg.d_model)
        pointer.load_state_dict(self.pointer.state_dict())
        self.pointer = pointer
        if design is not None and size == "2M":
            if design.sensory_only:
                self.cfg = replace(self.cfg, relational_kv_heads=0)
                self.cfg.validate()
                self.g_alpha = nn.Parameter(self.g_alpha.detach().repeat(2))
            self.core = GuardedCore(self.cfg, self.core, design)
        torch.random.default_generator.manual_seed(seed + 1)
        if isinstance(design, V3):
            if arm != "BACA":
                raise ValueError("V3 requires BACA")
            self.cell = RelationalLiquid(design)
            if isinstance(design, V4):
                # The comparison uses only next-token likelihood. Remove unused
                # training auxiliaries after pristine backbone initialization.
                self.cfg = replace(self.cfg, mtp_aux_heads=0, use_reg_jepa=False)
                self.mtp_heads = nn.ModuleList()
                self.jepa_pred = None
                self.cell.binding = Binding(design)
                if isinstance(design, V41) and design.path_copy:
                    self.pointer.evidence_output = isinstance(design, V417)
                    self.pointer.path_gate = nn.Linear(cfg.d_model, 1)
                    nn.init.zeros_(self.pointer.path_gate.weight)
                    nn.init.zeros_(self.pointer.path_gate.bias)
                    if isinstance(design, V412) and design.fixed_gate:
                        self.pointer.path_gate = None
        else:
            self.cell = (
                None if arm == "U" else Liquid(arm, design=design, d_model=cfg.d_model, channels=cfg.d_model // 8)
            )

    def encode_episodic_memory(self, *args, **kwargs):
        memory = super().encode_episodic_memory(*args, **kwargs)
        if isinstance(self.design, V4):
            return self.cell.binding.encode(memory)
        return memory

    def counts(self):
        counts = balanced_counts(self) if self.size == "6M" else estimate_recursive_params(self.cfg)
        counts["liquid"] = self.design.parameters if isinstance(self.design, V3) else EXTRA[self.arm]
        if self.size == "6M":
            # Input/output projections, two product maps, H/L, norm, clock bias and Walsh gate.
            h = self.cfg.d_model // 8
            counts["liquid"] = 2 * self.cfg.d_model * h + 6 * h * h + 3 * h + 32 * h
        extra_gate = self.cfg.d_model if self.design and self.design.channel_gate else 0
        if extra_gate:
            counts["channel_gate"] = extra_gate
        if hasattr(self, "depth_mixer"):
            counts["depth_mixer"] = sum(p.numel() for p in self.depth_mixer.parameters())
        for key in ("inference_total", "train_total"):
            counts[key] += counts["liquid"] + extra_gate + counts.get("depth_mixer", 0)
        return counts

    def parameter_groups_for_optim(self):
        if getattr(self, "mesu_owned", False):
            raise RuntimeError("MESU owns the continual branch")
        muon, decay, other = super().parameter_groups_for_optim()
        if hasattr(self, "depth_mixer"):
            decay.extend(self.depth_mixer.parameters())
        if self.cell is not None:
            for p in self.cell.parameters():
                (decay if p.ndim == 2 else other).append(p)
        return muon, decay, other

    def _view(self, ids, rows, cache=None):
        # A view shares parameters but binds the scan to this forward and its checkpoint closures.
        view = copy(self)
        view._modules = self._modules.copy()
        if isinstance(self.design, V413):
            past = getattr(cache, "routing_ids", None)
            if cache is not None and past is None:
                raise ValueError("Missing v4.1.3 routing history")
            view.routing_ids = ids if past is None else torch.cat((past, ids), dim=1)
        if rows or hasattr(self.pointer, "path_gate"):
            view.pointer = copy(self.pointer)
            view.pointer.capture_path = hasattr(self.pointer, "path_gate")
        if rows:
            if len(rows) != len(ids) or cache is not None:
                raise ValueError("Expected one fresh plan per row")
            view.pointer.rows = rows
        if self.cell is not None and (rows or isinstance(cache, EventCache)):
            cursors = (
                cache.cursors
                if cache
                else tuple(
                    Cursor(row, Bank(row.scope, calibration=self.calibration), self.cell.initial_state())
                    for row in rows
                )
            )
            view.prelude = ObservedPrelude(self.prelude, self, ids, cursors)
        return view

    def _compute_loop_input(self, x_pre, recent_states, loop_idx=1):
        if recent_states and hasattr(self, "depth_mixer"):
            states = [x_pre, *recent_states[-self.cfg.loop_attn_res_window :]]
            query = self.w_depth_q[min(loop_idx, self.cfg.r_train_max - 1) - 1]
            return self.depth_mixer(torch.stack(states, dim=2), self.depth_norm, query)
        if self.design and self.design.shared_depth and recent_states:
            sources = [x_pre, *recent_states[-self.cfg.loop_attn_res_window :]]
            query = self.w_depth_q[min(loop_idx, self.cfg.r_train_max - 1) - 1]
            return _depth_attn_mix(torch.stack(sources, dim=2), self.depth_norm, query)
        return super()._compute_loop_input(x_pre, recent_states, loop_idx)

    @torch.no_grad()
    def retrieval_queries(self, input_ids, attention_allow_mask=None, tail_tokens=16):
        """Paired dense queries for authorized candidate ranking. No observation writes."""
        hidden = self.forward_prelude_hidden(input_ids, attention_allow_mask=attention_allow_mask)
        tail = hidden[:, -tail_tokens:].float()
        with torch.autocast(hidden.device.type, enabled=False):
            query = self.w_q_mem(tail.mean(1))
            base = F.normalize(query, dim=-1)
            if self.frozen_h is None or not hasattr(self.cell, "O_mem"):
                return base, base
            delta = self.cell.memory_delta(self.frozen_h, tail).mean(1)
            return base, F.normalize(query + delta, dim=-1)

    @torch.no_grad()
    def encode_query_vector(self, input_ids, *, attention_allow_mask=None, tail_tokens=16):
        if not isinstance(self.design, V3):
            return super().encode_query_vector(
                input_ids, attention_allow_mask=attention_allow_mask, tail_tokens=tail_tokens
            )
        return self.retrieval_queries(input_ids, attention_allow_mask, tail_tokens)[1]

    def _core_loop_step_cached(self, h, x_pre, v0, add_mask, *, loop_idx, **kwargs):
        delta = self.prelude.delta if isinstance(self.prelude, ObservedPrelude) else None
        relational = None
        if isinstance(self.design, V3):
            relational = self.frozen_h if self.frozen_h is not None else delta
            delta = None
        elif self.frozen_h is not None:
            delta = self.cell.residual(self.frozen_h)
            if delta.ndim == 1:
                delta = delta.view(1, 1, -1)
        if self.design is None and (loop_idx or delta is None):
            return super()._core_loop_step_cached(h, x_pre, v0, add_mask, loop_idx=loop_idx, **kwargs)
        slot = min(loop_idx, self.cfg.r_train_max - 1)
        x = self.loop_norm(x_pre)
        if loop_idx:
            if self.design.condition_anchor and delta is not None:
                x = x + delta.to(x.dtype)
            states = kwargs.get("recent_states")
            x = self._compute_loop_input(x, states if states is not None else (h,), loop_idx)
        x = x + self.loop_embedding[slot].to(x.dtype)
        core = self.core
        query_delta = None
        mem = kwargs.get("enc_mem")
        read_state = kwargs.get("read_state")
        local_state = read_state
        extra_bias = None
        if isinstance(self.design, V4) and isinstance(mem, BoundMemory):
            # Pack both depth states into the existing checkpoint return value.
            # The backbone reader sees only its original 32 channels.
            previous = read_state.value
            local_state = ReadState(None if previous is None else previous[..., :32])
            # v4.1.6 carries earlier candidates after the current binding. Only
            # the live one is ever used for another step of the relation walk.
            prior = None if previous is None else previous[..., 32 : 64 + mem.sources.ids.size(-1)]
            with torch.autocast(x.device.type, enabled=False):
                query = self.cell.query_adapter(self.cell.W_k(x.float()))
                request = None
                if getattr(self.design, "routing", None) == "query":
                    request = torch.cat((self.pointer.q_start(x.float()), self.pointer.q_end(x.float())), -1)
                factors = ()
                if isinstance(self.design, V413):
                    score = self.cell.binding.factors(mem, self.routing_ids, self.embedder.emb, request, add_mask)
                    factors = (score,)
                    if isinstance(self.design, V415):
                        if not loop_idx and hasattr(self, "cursor"):
                            self.progress = self.cursor.plan(
                                self.cell.binding.walk, mem, self.routing_ids, x.size(1), add_mask
                            )
                        progress = getattr(self, "progress", None)
                        factors += ((self.routing_ids, self.embedder.emb, add_mask, progress, loop_idx),)
            read, next_binding, extra_bias = self.cell.binding.step(mem, query, prior, request, *factors)
            if relational is not None:
                read = read + self.cell.recall(relational, x)
            core = copy(self.core)
            core.role_bias = self.cell.O_rel(read)
            query_delta = self.cell.O_mem(read).float()
        elif relational is not None:
            if self.design.variant == "B":
                if not loop_idx:
                    delta = self.cell.residual(self.cell.recall(relational, x))
            else:
                read = self.cell.recall(relational, x)
                # A call-local view prevents writes to the shared Core during cache
                # reuse, episode projection or gradient checkpoint replay.
                core = copy(self.core)
                core.role_bias = self.cell.O_rel(read)
                if kwargs.get("enc_mem") is not None and hasattr(self.cell, "O_mem"):
                    query_delta = self.cell.O_mem(read).float()
        if not loop_idx and delta is not None:
            x = x + delta.to(x.dtype)
        bias = None
        if mem is not None:
            keys, values = (mem.k_mem_core, mem.v_mem_core) if loop_idx else (mem.k_mem_entry, mem.v_mem_entry)
            scores = self._compute_mem_bias(x, mem) if query_delta is None else routed_bias(self, x, mem, query_delta)
            if extra_bias is not None:
                scores = scores + extra_bias.to(scores.dtype)
            bias = keys, values, scores, mem.chunk_size
        out, _, kv, conv = core.forward_cached(
            x,
            self.rope,
            attn_mask=add_mask,
            is_causal=add_mask is None,
            use_entry_lora=loop_idx == 0,
            v0=v0,
            v0_alpha=self.value_residual_alpha(x.dtype),
            past_kv=kwargs.get("past_kv"),
            past_conv=kwargs.get("past_conv"),
            use_cache=kwargs.get("use_cache", False),
            mem_kv_bias=bias,
            read_state=local_state,
        )
        if extra_bias is not None:
            read_state.value = torch.cat((local_state.value, next_binding), dim=-1)
            if isinstance(self.design, V416):
                if previous is not None:
                    read_state.value = torch.cat((read_state.value, previous[..., 32:]), dim=-1)
                if self.pointer.capture_path:
                    self.pointer.selection = (
                        self.cell.binding,
                        mem,
                        self.routing_ids,
                        self.embedder.emb,
                        add_mask,
                        getattr(self, "progress", None),
                    )
            if self.pointer.capture_path:
                # The pointer belongs to this call, including its checkpoint replay.
                # Only the final pass is consumed, before any backward recomputation.
                self.pointer.last_read = read_state.value
        gate = self.exit_gate[slot]
        if self.design:
            gate = gate.clamp(0.0, 1.0)
        return torch.lerp(x, out, gate.to(x.dtype)), kv, conv

    def forward_hidden(self, input_ids, *, rows=(), pointer_features=False, **kwargs):
        cache = kwargs.get("past_cache")
        capture = (pointer_features or self.pointer_output) and hasattr(self.pointer, "path_gate")
        if not capture and not rows and not isinstance(cache, EventCache) and not isinstance(self.design, V413):
            return super().forward_hidden(input_ids, **kwargs)
        view = self._view(input_ids, rows, cache)
        h, next_cache, depth = RecursiveSLM.forward_hidden(view, input_ids, **kwargs)
        if capture and view.pointer.last_read is not None:
            h = view.pointer.read_features(h, view.pointer.last_read)
        if next_cache and isinstance(view.prelude, ObservedPrelude):
            next_cache = EventCache(**vars(next_cache), cursors=view.prelude.cursors)
        if next_cache and isinstance(self.design, V413):
            if isinstance(next_cache, EventCache):
                next_cache.routing_ids = view.routing_ids.clone()
            else:
                next_cache = RoutingCache(**vars(next_cache), routing_ids=view.routing_ids.clone())
        return h, next_cache, depth

    def forward_logits(self, input_ids, **kwargs):
        h, cache, depth = self.forward_hidden(input_ids, **kwargs)
        return self.embedder.project_logits(self.pointer.generation_features(h)), cache, depth

    def compute_loss(self, input_ids, ntp_labels, mtp_labels=None, *, rows=(), **kwargs):
        if isinstance(self.design, V4) and (mtp_labels is not None or kwargs.get("jepa_weight", 0) > 0):
            raise ValueError("BACA v4 uses next-token training without MTP or JEPA heads")
        rows = rows or self.training_rows
        if self.training_rows:
            self.training_rows = ()
        if any(
            r.scope.split != "train"
            or r.scope.session
            or r.scope.grants != ("public",)
            or r.prefix != (kwargs.get("prefix_len") or 0)
            or any(e.end > input_ids.size(1) for e in r.events)
            for r in rows
        ):
            raise ValueError("Invalid training plan")
        view = self._view(input_ids, rows) if rows or hasattr(self.pointer, "path_gate") else self
        loss, metrics = RecursiveSLM.compute_loss(view, input_ids, ntp_labels, mtp_labels, **kwargs)
        if getattr(view.pointer, "auxiliary", None) is not None:
            metrics["dual_pass"] = view.pointer.auxiliary.detach()
            loss = loss + 0.25 * view.pointer.auxiliary
        if isinstance(view.prelude, ObservedPrelude):
            tap = view.prelude
            metrics["completed_events"] = sum(c.bank.cursor for c in tap.cursors)
            metric = "slot_rms" if isinstance(self.design, V3) else "liquid_rms"
            metrics[metric] = float(tap.delta.detach().square().mean().sqrt())
            metrics["ambiguous"] = sum(
                len(c.bank.unresolved) + (len(c.bank.probe.pending) if c.bank.probe else 0) for c in tap.cursors
            )
        return loss, metrics


def scratch(arm="BACA", seed=1701, gain=1.0, *, rotate=False, design=DEFAULT, size="2M"):
    if gain not in (1.0, 0.125):
        raise ValueError("Unknown initialization")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = Unified(arm, seed, design, size=size)
        if rotate:
            cfg = model.cfg
            model.cfg = replace(cfg, tier=cfg.tier + "-ROT")
            embedding = RotatedEmbedding(cfg.vocab_size, cfg.d_emb, cfg.d_model)
            embedding.load_state_dict(model.embedder.state_dict())
            model.embedder = embedding
        model.initial_gain = gain
        with torch.no_grad():
            model.embedder.logit_gain.fill_(gain)
    counts = model.counts()
    limit = 6_000_000 if size == "6M" else 2_500_000 if isinstance(design, V413) else 2_000_000
    if not (
        sum(p.numel() for p in model.inference_parameters()) == counts["inference_total"] < limit
        and sum(p.numel() for p in model.parameters()) == counts["train_total"]
    ):
        raise ValueError("Unified variant budget mismatch")
    return model.eval()
