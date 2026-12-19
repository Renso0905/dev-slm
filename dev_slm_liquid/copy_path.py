"""Optional, parameter-free evidence prior for v4's frozen single-token copy distribution."""

from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from dev_slm.model.pointer import Sources
from dev_slm_readout.reader import LibraryReader

from .binding import BoundMemory


@dataclass
class PathSources(Sources):
    bias: torch.Tensor

    def select(self, index):
        return PathSources(**vars(self._base().select(index)), bias=self.bias[index])

    def expand_batch(self, size):
        return PathSources(**vars(self._base().expand_batch(size)), bias=self.bias.expand(size, -1))

    def _base(self):
        return Sources(self.ids, self.origins, self.valid, self.pairs, self.start, self.end)

    def adjust(self, logp):
        # Preserve all-masked rows without a log_softmax(-inf,...,-inf).
        allowed = self.valid[:, None]
        logits = (logp + self.bias[:, None]).masked_fill(~allowed, torch.finfo(logp.dtype).min)
        return logits.log_softmax(-1).masked_fill(~allowed, -torch.inf)


@dataclass(frozen=True)
class CopyPath:
    """Max-product routing over visible occurrences. Flags isolate the two evidence cues."""

    direct: bool = True
    join: bool = True
    suffix: bool = True
    endpoint: bool = False

    def bind(self, memory, prompt):
        if memory is None or memory.sources is None:
            return memory
        if not isinstance(memory, BoundMemory) or memory.n_chunks != 1:
            raise ValueError("CopyPath needs one frozen v4 evidence pool per prompt")
        src = memory.sources
        if prompt.ndim != 2 or prompt.size(0) != src.ids.size(0) or isinstance(src, PathSources):
            raise ValueError("Bind each visible prompt to its own fresh pool once")
        if not prompt.size(1):
            return memory
        ev = memory.evidence
        ids, valid = src.ids, ev.valid
        ep = memory.chunk_tok_ep_idx
        fact = src.origins[..., 1]
        same = (ep[:, :, None] == ep[:, None, :]) & (fact[:, :, None] == fact[:, None, :])
        within = same & valid.unsqueeze(1) & valid.unsqueeze(2)

        # A rare prompt match is a more selective address than a word on every page.
        # Never read the generated continuation, page order, answer ID or query type.
        hits = (ids[:, :, None] == prompt[:, None]).any(-1) & valid
        degree = (ev.links > 0).sum(-1)
        anchor = hits.float() / (1 + degree)
        anchor = anchor / anchor.amax(-1, keepdim=True).clamp_min(1e-8)
        reachable = (within * anchor[:, None]).amax(-1)
        support = reachable if self.direct else torch.zeros_like(reachable)
        if self.join:
            # Follow an exact identity link into a second record. The existing
            # v4 link normalization discounts tokens shared by many records.
            crossing = (ev.links * reachable[:, None]).amax(-1)
            second = (within * crossing[:, None]).amax(-1)
            support = torch.maximum(support, second)
        bias = 8 * support
        last = (ids == prompt[:, -1:]) & valid
        if self.endpoint:
            # A distinct final prompt term can itself be the anchor. In this case
            # prefer supported, unseen terminal IDs over repeated bridge tokens.
            shared_cue = (last & (degree > 0)).any(-1, keepdim=True)
            terminal = valid & ~hits & (degree == 0)
            bias = bias + 8 * support * terminal * ~shared_cue
            last = last & shared_cue
        if self.suffix:
            # Induction cue only across adjacent, authorized tokens of one record.
            follows = last[:, :-1] & src.pairs[:, :-1, 0] & within.diagonal(offset=1, dim1=1, dim2=2)
            bias = bias + 4 * F.pad(follows, (1, 0))
        return replace(memory, sources=PathSources(**vars(src), bias=bias.masked_fill(~valid, 0)))


class PathLibraryReader(LibraryReader):
    """Use the identical prompt-bound prior in free decoding and candidate scoring."""

    def __init__(self, model, tokenizer, *, loops, copy_path):
        super().__init__(model, tokenizer, loops=loops)
        self.copy_path = copy_path

    def _encode_prompt_episodic_memory(self, prompt_ids, prompt_text=None):
        memory = super()._encode_prompt_episodic_memory(prompt_ids, prompt_text)
        ids, _ = self._build_prefix_ids_and_mask(prompt_ids)
        return self.copy_path.bind(memory, ids[:, : ids.size(1) - len(self.tokenizer.reg_ids)])
