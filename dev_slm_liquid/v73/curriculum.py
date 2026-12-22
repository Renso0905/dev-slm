"""Upgrade the original schedules without dropping v7.3 controls."""

from dataclasses import asdict, replace

from dev_slm_liquid.v71.curriculum import acquisition_groups as acquisition_groups
from dev_slm_liquid.v71.curriculum import apply_pairs as apply_pairs
from dev_slm_liquid.v71.curriculum import schedule as original

from .spec import Options


def schedule(seed, steps=2304, *, variable=True, remap=True, assist=True, options=Options(explore=True)):
    for cursor, phase in enumerate(original(seed, steps, variable=variable, remap=remap, assist=assist)):
        policy = phase.options
        settings = replace(options, rounds=policy.rounds, policy=policy.policy, blend=policy.blend, cursor=cursor)
        yield replace(phase, options=settings)


def upgrade(options):
    return options if isinstance(options, Options) else Options(**asdict(options))
