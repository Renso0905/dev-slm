"""M7 streaming KV field for one frozen RecursiveSLM at a fixed depth."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from dev_slm.model.layers import apply_rope
from dev_slm.model.recursive import RecursiveKVCache, RecursiveSLM


@dataclass(frozen=True)
class FieldConfig:
    anchor: int = 8
    wells: int = 64
    recent: int = 384
    block: int = 128

    @property
    def capacity(self):
        return self.anchor + self.wells + self.recent + self.block


class ContextField:
    """Accumulate exact causal states until overflow, then merge per head in pre-RoPE space.

    Each stream (Prelude, each Core iteration, Coda) has independent centroids.
    Mass is the count of original positions represented by a centroid.
    """

    def __init__(self, model: RecursiveSLM, loops: int, config: FieldConfig = FieldConfig()):
        if model.training or loops < 1:
            raise ValueError("Use a frozen evaluation model at positive depth")
        if (
            min(config.wells, config.recent, config.block) < 1
            or config.anchor < 0
            or config.capacity > model.cfg.max_seq_len
        ):
            raise ValueError("Invalid field dimensions or capacity beyond trained positions")
        self.model = model
        self.loops = loops
        self.config = config
        self.cache: RecursiveKVCache | None = None
        self.mass = None
        self.keys = None
        self.values = None
        self.tokens = 0
        self.compactions = 0

    @property
    def positions(self):
        return 0 if self.cache is None else self.cache.prelude_kv[0].shape[2]

    @property
    def state_bytes(self):
        """Logical field tensor bytes, excluding model weights and transient workspaces."""
        if self.cache is None:
            return 0
        c = self.cache
        arrays = [self.keys, self.values, self.mass]
        for pair in [c.prelude_kv, *c.core_kvs, c.coda_kv, c.prelude_conv, *(c.core_convs or []), c.coda_conv]:
            if pair is not None:
                arrays.extend(pair)
        return sum(x.numel() * x.element_size() for x in arrays if x is not None)

    @torch.no_grad()
    def ingest(self, ids):
        """Stream tokens with a bounded bridge. Call under the same autocast policy as decoding."""
        self.ingest_batch(torch.as_tensor(ids, dtype=torch.long, device=self.model.embedder.emb.weight.device)[None])

    @torch.no_grad()
    def ingest_batch(self, ids: torch.Tensor):
        """B independent, equal-length histories. No mixing between samples or heads."""
        if ids.ndim != 2 or (self.cache is not None and ids.shape[0] != self.cache.prelude_kv[0].shape[0]):
            raise ValueError("Expected [B,T] history with constant batch size")
        pos = 0
        while pos < ids.shape[1]:
            if self.positions == self.config.capacity:
                self._compress()
            count = min(ids.shape[1] - pos, self.config.capacity - self.positions)
            chunk = ids[:, pos : pos + count]
            _, self.cache, _ = self.model.forward_hidden(
                chunk, num_loops=self.loops, past_cache=self.cache, use_cache=True
            )
            self.tokens += count
            pos += count

    def _compress(self):
        cfg = self.config
        c = self.cache
        assert c is not None
        streams = [c.prelude_kv, *c.core_kvs, c.coda_kv]
        # Fold the stream axis into batch. No averaging across heads or recurrent depths.
        k = torch.cat([pair[0] for pair in streams], dim=0)
        v = torch.cat([pair[1] for pair in streams], dim=0)
        a, w, r = cfg.anchor, cfg.wells, cfg.recent
        cos, sin = self.model.rope.get_cos_sin(self.positions)
        raw = apply_rope(k.float(), cos, -sin)
        if self.mass is None:
            self.keys = raw[:, :, a : a + w].clone()
            self.values = v[:, :, a : a + w].float().clone()
            self.mass = torch.ones_like(self.keys[..., :1])
        incoming = raw[:, :, a + w : -r]
        fresh = v[:, :, a + w : -r].float()
        # Similarity and weighted accumulation stay in FP32 under CUDA autocast.
        with torch.autocast(device_type=k.device.type, enabled=False):
            similarity = F.normalize(incoming, dim=-1) @ F.normalize(self.keys, dim=-1).transpose(-1, -2)
            index = similarity.argmax(-1, keepdim=True)
            total = self.mass.scatter_add(2, index, torch.ones_like(index, dtype=self.mass.dtype))
            ix = index.expand_as(incoming)
            self.keys = (self.keys * self.mass).scatter_add_(2, ix, incoming) / total
            self.values = (self.values * self.mass).scatter_add_(2, ix, fresh) / total
            self.mass = total
        # Rephase only the rotary channels into the original trained range.
        rebased = apply_rope(torch.cat((self.keys, raw[:, :, -r:]), 2), cos[a : a + w + r], sin[a : a + w + r])
        compact_k = torch.cat((k[:, :, :a], rebased.to(k.dtype)), 2)
        compact_v = torch.cat((v[:, :, :a], self.values.to(v.dtype), v[:, :, -r:]), 2)
        batch = c.prelude_kv[0].shape[0]
        pairs = list(zip(compact_k.split(batch), compact_v.split(batch), strict=True))
        # Preserve all rolling convolution states exactly.
        self.cache = replace(c, prelude_kv=pairs[0], core_kvs=pairs[1:-1], coda_kv=pairs[-1])
        self.compactions += 1
