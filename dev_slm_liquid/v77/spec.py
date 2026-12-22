"""All v7.6 parameters retained. Alternative policies share the same initialization."""

from dataclasses import dataclass

from dev_slm_liquid.v76.spec import Options as Previous
from dev_slm_liquid.v76.spec import Spec as Spec

SCHEMA = "baca-v7.7.0"


@dataclass(frozen=True)
class Options(Previous):
    recurrent: bool = True
    expanded_query: bool = True
    challenge: bool = True
    neural_plans: bool = True
    generate_conclusions: bool = True
    premise_credit: bool = True
    proposal_credit: bool = True
    explain: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.explain and not (self.generate_conclusions and self.composition and self.verify):
            raise ValueError("Explanations require a verified generative program")
