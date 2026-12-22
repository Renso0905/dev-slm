"""Check the observed path and a proposed answer, independently of model confidence."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Support:
    sufficient: bool
    reason: str
    tokens: tuple = ()
    sources: tuple = ()

    def accepts(self, proposed):
        return bool(self.sufficient and self.tokens and tuple(proposed) == self.tokens)


def inspect_path(path):
    if path is None or not path.hops:
        return Support(False, "no anchored path")
    target = path.selected
    if target is None or (path.remaining and path.options.target_hop is None):
        return Support(False, "incomplete path")
    hops = path.hops[: path.hops.index(target) + 1]
    if any(h.tentative for h in hops):
        return Support(False, "unconfirmed evidence")
    if any(h.ambiguous for h in hops):
        return Support(False, "ambiguous evidence")
    if any(t < 16 or t == 272 for t in target.tokens):
        return Support(False, "unsafe span")
    return Support(True, "supported", target.tokens, tuple(h.source for h in hops))
