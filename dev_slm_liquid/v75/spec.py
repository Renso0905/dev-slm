"""Same inference ledger as v7.4. All policy controls are checkpoint independent."""

from dataclasses import dataclass

from dev_slm_liquid.v74.spec import Options as Prior
from dev_slm_liquid.v74.spec import Spec as Spec

SCHEMA = "baca-v7.5.0"


@dataclass(frozen=True)
class Options(Prior):
    # All other predicates are single-valued for observations. Semantic facts remain sets.
    multiple: tuple = ("likes", "owns", "contains", "supports")
    coupled: tuple = ()
    history: int = 64
    # Disable discrete traversal while retaining soft binding and page attention.
    traversal: bool = True

    def __post_init__(self):
        super().__post_init__()
        names = [*self.multiple, *(name for group in self.coupled for name in group)]
        if not isinstance(self.history, int) or not 1 <= self.history <= 1024:
            raise ValueError("Expected a bounded history")
        if len(set(names)) != len(names) or any(not isinstance(g, tuple) or len(g) < 2 for g in self.coupled):
            raise ValueError("Predicate classes must be disjoint and groups nontrivial")
        if any(not name or (isinstance(name, str) and name != name.strip().casefold()) for name in names):
            raise ValueError("Use nonempty canonical predicate names")
