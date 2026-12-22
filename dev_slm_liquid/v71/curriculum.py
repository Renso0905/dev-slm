"""Opt-in development schedules. No corpus access, optimization or implicit eval assistance."""

from dataclasses import dataclass
from random import Random

from .spec import Options


@dataclass(frozen=True)
class Phase:
    options: Options
    remap_pairs: tuple
    readiness: bool


def schedule(seed, steps=2304, *, variable=True, remap=True, assist=True):
    """One-based rehearsal steps. A batch contains eight opposite pairs on game-bearing steps."""
    if steps < 24 or steps % 24:
        raise ValueError("Use a complete 24-step cycle")
    depths = [2, 4, 6] * (steps // 3) if variable else [4] * steps
    Random(seed + 6200).shuffle(depths)
    rng = Random(seed + 6700)
    for step, depth in enumerate(depths, 1):
        alpha = 0.75 * min(1, max(0, 5 - 6 * step / steps)) if assist else 0
        pairs = ()
        if remap and step <= steps // 8 and (step - 1) % 6 < 4:
            pairs = tuple(sorted(rng.sample(range(8), 4)))
        yield Phase(
            Options(rounds=depth, policy="rows" if alpha else "learned", blend=alpha),
            pairs,
            14 * steps <= 24 * step <= 15 * steps and step % 4 == 0,
        )


def apply_pairs(phase, original, remapped):
    """Caller supplies two aligned [8,2,...] tensors. Keep both directions of every game together."""
    if original.shape != remapped.shape or original.shape[:2] != (8, 2):
        raise ValueError("Expected eight aligned pairs")
    result = original.clone()
    rows = list(phase.remap_pairs)
    result[rows] = remapped[rows]
    return result


def acquisition_groups(model, lr, *, boost=False, protect_reader=False):
    """Describe an optional v6.3 matcher intervention without creating an optimizer.

    Protected continuation freezes the shared reader and tied table. Call before an experiment.
    """
    if lr <= 0:
        raise ValueError("Expected a positive learning rate")
    adapted = ("input_block.", "output_block.", "core.", "matcher.", "local.", "scalar.", "control.")
    ordinary, special = [], []
    for name, param in model.named_parameters():
        param.requires_grad_(not protect_reader or name.startswith(adapted))
        if param.requires_grad:
            (special if boost and name.startswith("matcher.") else ordinary).append(param)
    groups = [dict(params=ordinary, lr=lr, weight_decay=0.01)]
    if special:
        groups.append(dict(params=special, lr=2 * lr, weight_decay=0.0))
    return groups
