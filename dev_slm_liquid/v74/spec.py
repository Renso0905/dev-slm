from dataclasses import dataclass

from dev_slm_liquid.v73.spec import Options as Previous
from dev_slm_liquid.v73.spec import Spec as Prior

SCHEMA = "baca-v7.4.0"


@dataclass(frozen=True)
class Spec(Prior):
    @property
    def refine_ff(self):
        return max(16, super().refine_ff - 128)

    def ledger(self):
        d = self.width
        return dict(
            **super().ledger(),
            depth=64 * d,
            cooperation=128 * d,
            adapter=96 * d,
            liquid_feedback=64 * d,
            path_gate=32 * d,
        )


@dataclass(frozen=True)
class Options(Previous):
    depth: bool = True
    cooperation: bool = True
    adapter: bool = True
    liquid_search: bool = True
    liquid_relation: bool = True
    neural_binding: bool = True
    path_copy: bool = True
    persistent: bool = True
    protect_keys: bool = True
    complementary: bool = True
    families: bool = True
    late_interaction: bool = True
    branches: int = 8
    # Continuous prior can be annealed independently of candidate generation.
    coverage_scale: float = 0.5
    directions: tuple[str, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        if not 1 <= self.branches <= 32 or not 0 <= self.coverage_scale <= 1:
            raise ValueError("Invalid branch or lexical budget")
        if len(self.directions) > self.rounds or any(v not in ("forward", "reverse") for v in self.directions):
            raise ValueError("Invalid direction sequence")
        if self.directions and self.direction != "learned":
            raise ValueError("Provide a sequence or a global direction")
