"""Opt-in, inference-only query progress for the frozen v4.1.9 reader (#60)."""

from dataclasses import dataclass

import torch

from . import bundle_v419

ARMS = ("v419", "count", "ordered", "both")


@dataclass(frozen=True)
class Progress:
    """A question-local schedule of literal record predicates, never answer IDs."""

    active: torch.Tensor  # [batch, current positions], only the answer boundary
    eligible: torch.Tensor  # [batch, passes, source positions]
    depth: torch.Tensor
    repeated: torch.Tensor
    arm: str

    def restrict(self, allowed, step):
        # Beyond the last cue leave the original walk running as a control.
        # This keeps passage selection independent of ordered transitions.
        if self.arm == "count" or step >= self.eligible.size(1):
            return allowed
        use = self.active & (self.depth[:, None] > step)
        return torch.where(use[..., None], self.eligible[:, step, None], allowed)

    def select(self, selected, paths):
        if self.arm == "ordered":
            return selected
        # Keep the category reader for distinct cues ("the item ... has is"
        # may request an intermediate entity). A lone cue can also overrun.
        depth = paths.size(2)
        use = (self.depth <= depth) & ((self.depth == 1) | self.repeated)
        index = (depth - self.depth).clamp(0, depth - 1)
        chosen = paths.gather(2, index[:, None, None, None].expand_as(paths[:, :, :1])).squeeze(2)
        return torch.where((self.active & use[:, None])[..., None], chosen, selected)


@dataclass(frozen=True)
class Cursor:
    arm: str
    registers: tuple[int, ...]
    passes: int = 4

    def plan(self, walk, memory, ids, length, mask):
        if walk.training:
            raise ValueError("Query progress requires a frozen reader")
        b, history = ids.shape
        n = len(self.registers)
        if memory.n_chunks != 1 or history <= n:
            return None
        # Only the first complete register boundary in the current view can
        # participate. The generated suffix cannot extend the query.
        regs = ids.new_tensor(self.registers)
        matches = (ids.unfold(1, n, 1) == regs).all(-1)
        stop = matches.long().argmax(1)
        boundary = stop + n - 1
        pos = torch.arange(history, device=ids.device)
        current = pos[-length:] == boundary[:, None]
        valid = matches.any(1) & current.any(1)
        if mask is not None:
            allow = mask[:, 0].expand(b, length, history) == 0
            visible = (current[:, :, None] & allow).any(1)
            valid &= (visible | (pos > boundary[:, None])).all(1)

        within, source, _, _ = walk.roles(memory)
        src = memory.sources.ids
        table = walk.predicates
        starts = torch.arange(1, src.size(1) + 1, device=ids.device).expand_as(src)
        record = table.words(src, starts, within)
        before = pos < stop[:, None]
        mentioned = ((ids[:, :, None] == src[:, None]) & source[:, None]).any(-1) & before
        anchor = mentioned.long().argmax(1)
        suffix = (pos > anchor[:, None]) & before
        onset = suffix & ~table.continuation[ids]
        depth = onset.sum(1)
        valid &= (mentioned.sum(1) == 1) & (depth > 0) & (depth <= self.passes)
        valid &= onset.gather(1, (anchor + 1).clamp_max(history - 1)[:, None]).squeeze(1)
        rank = torch.arange(1, self.passes + 1, device=ids.device)
        offsets = (onset[:, None] & (onset.cumsum(1)[:, None] == rank[:, None])).long().argmax(-1)
        visible = (pos <= stop[:, None])[:, None].expand(-1, self.passes, -1)
        words = table.words(ids, offsets, visible)
        live = rank <= depth[:, None]
        eligible = source[:, None] & (words[..., None] == record[:, None]) & (words[..., None] != 0)
        first = eligible[:, 0] & (src == ids.gather(1, anchor[:, None]))
        valid &= first.any(1) & (eligible.any(2) | ~live).all(1)
        repeated = ((words[:, :, None] == words[:, None]) & live[:, :, None] & live[:, None]).tril(-1)
        return Progress(current & valid[:, None], eligible, depth, repeated.any((1, 2)), self.arm)


def load_bundle(path, tok, *, arm="both", device="cpu"):
    """Reuse exactly the v4.1.9 tensors. The cursor has no persistent state."""
    if arm not in ARMS:
        raise ValueError("Unknown progress arm")
    model = bundle_v419.load_bundle(path, device=device)
    if arm != "v419":
        model.cursor = Cursor(arm, tok.reg_ids)
    return model
