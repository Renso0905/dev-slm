from dataclasses import dataclass

from dev_slm_liquid.v72.spec import Options as Previous
from dev_slm_liquid.v72.spec import Spec as Spec

SCHEMA = "baca-v7.3.0"


@dataclass(frozen=True)
class Options(Previous):
    liquid_write: bool = True
    habituation: bool = True
    desensitization: bool = True
    surprise: bool = True
    discovery: bool = True
    speculation: bool = True
    restoration: bool = True
    retention: bool = True
    prototypes: bool = True
    soft_context: bool = True
    lexical: bool = True
    retrieval_grad: bool = True
    explore: bool = False
    cursor: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.cursor < 0:
            raise ValueError("Invalid exploration cursor")
