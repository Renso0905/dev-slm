from dataclasses import dataclass

from dev_slm_liquid.v7.model import Options as BaseOptions
from dev_slm_liquid.v7.spec import Spec as BaseSpec

SCHEMA = "baca-v7.1.0"


@dataclass(frozen=True)
class Spec(BaseSpec):
    layers: int = 4

    @property
    def refine_ff(self):
        return self.width + 52

    def ledger(self):
        d, r, b, u = self.width, self.width // 2, self.width // 4, self.width // 8
        attention = 2 * r * r + 2 * r * (r // 4) + 2 * min(self.head, d // 8)
        block = attention + 2 * r + 3 * r * self.refine_ff
        return dict(
            **super().ledger(),
            refiners=2 * (2 * d * r + 5 * d + d * (d // self.head) + block),
            local=d * u + 8 * u * b + 24 * b * b + b + b * d + u + b,
            binding=5 * d * b + 2 * d,
            private=96 * d + 64,
            controller=12 * d,
            spans=513 * d,
        )


@dataclass(frozen=True)
class Options(BaseOptions):
    adaptive: bool = False
    search: bool = True
    evidence: bool = True
    episodic: bool = True
    working: bool = True
    direction: str = "learned"
    spans: bool = True
    local: bool = True
    refine: bool = True
    separator: int = 365
    select_pass: str = "soft"

    def __post_init__(self):
        super().__post_init__()
        if (
            self.direction not in ("learned", "forward", "reverse", "off")
            or self.select_pass not in ("last", "soft", "best")
            or self.separator < 16
        ):
            raise ValueError("Invalid routing controls")
