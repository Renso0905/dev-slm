from dataclasses import dataclass

from dev_slm_liquid.v71.spec import Options as PriorOptions
from dev_slm_liquid.v71.spec import Spec as PriorSpec

SCHEMA = "baca-v7.2.0"


@dataclass(frozen=True)
class Backbone(PriorSpec):
    @property
    def refine_ff(self):
        return super().refine_ff - 64


@dataclass(frozen=True)
class Spec(Backbone):
    def ledger(self):
        return dict(**super().ledger(), roles=64 * self.width, verification=128 * self.width)


@dataclass(frozen=True)
class Options(PriorOptions):
    grounded: bool = False
    target_hop: int | None = None
    verify: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.target_hop is not None and not 1 <= self.target_hop <= self.rounds:
            raise ValueError("Hop must fit in the reasoning budget")
        if self.grounded and not self.verify:
            raise ValueError("Grounded replies require verification")
