"""Prospective analysis of summary indicators only. No item generation or checkpoint interface."""

from itertools import combinations, product

import numpy as np

from challenge5n.probes import require


# The first three columns are all-six supported search, raw search and supported supply.
# Each additional column is one shortcut's all-six raw indicator for exactly that sibling set.
def measures(rates):
    domain = rates.mean(axis=2)
    macro = domain.mean(axis=1)
    best = macro[:, 3:].max(axis=1)
    return np.column_stack(
        (
            macro[:, 0],
            domain[:, :, 0].min(axis=1),
            macro[:, 1],
            macro[:, 2],
            macro[:, 0] - macro[:, 2],
            best,
            macro[:, 1] - best,
        )
    )


def paired(values, ancestors, design):
    d, c, n = (design[k] for k in ("domains", "cells_per_domain", "families_per_cell"))
    require(
        (d, c, n) == (4, 16, 8) and values.shape == (d, c, n, 3 + design["control_count"]), "Invalid V2 denominators"
    )
    require(values.dtype == np.bool_ and not np.any(values[..., 0] & ~values[..., 1]), "Invalid paired outcomes")
    require(
        ancestors.shape == (d, c, n)
        and ancestors.dtype.kind in ("U", "i", "u")
        and len(np.unique(ancestors)) == d * c * n
        and np.all(np.char.str_len(ancestors.astype(str)) > 0),
        "Missing or clustered family ids. Redesign sampling before analysis.",
    )
    require(design["draws"] == 10000 and design["confidence"] == 0.95, "Invalid resampling plan")
    rng = np.random.default_rng(design["seed"])

    def draw():
        # Each member of a sibling set receives the same integer multiplicity across policies and controls.
        indices = rng.integers(0, n, size=(200, d, c, n))
        sample = values[np.arange(d)[:, None, None], np.arange(c)[:, None], indices]
        return measures(sample.mean(axis=3))

    point = measures(values.mean(axis=2)[None])[0]
    samples = np.concatenate([draw() for _ in range(design["draws"] // 200)])
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0, method="linear")
    names = ("supported", "worst_domain", "raw", "supplied", "supported_minus_supplied", "strongest", "raw_gap")
    return {k: dict(estimate=float(point[i]), lower=float(lo[i]), upper=float(hi[i])) for i, k in enumerate(names)}


def balance():
    # Six binary nuisance factors, represented as contrasts of the three replication bits.
    # Rotate the sign of each contrast across four domains and four depth/surface combinations.
    masks = (1, 2, 4, 3, 5, 6)
    patterns = []
    for cell in range(16):
        rows = [
            tuple(((k & m).bit_count() + (cell >> i if i < 3 else cell >> 3)) % 2 for i, m in enumerate(masks))
            for k in range(8)
        ]
        for i, j in combinations(range(6), 2):
            require(
                all(sum((row[i], row[j]) == pair for row in rows) == 2 for pair in product((0, 1), repeat=2)),
                "Pairwise imbalance",
            )
        patterns.extend(rows)
    return dict(
        factors=["first_voice", "second_voice", "first_argument", "second_argument", "answer_branch", "edit_type"],
        pairwise_checks_per_cell=15,
        replicates=8,
        full_crossing_per_cell=False,
        pooled_patterns=len(set(patterns)),
        possible_patterns=64,
    )


def simulate(design):
    require(design["control_count"] == 14, "Include all locked raw controls")
    shape = (4, 16, 8)
    ids = np.arange(512).reshape(shape)
    outcomes = np.zeros(shape + (17,), dtype=bool)
    # Artificial rates for exercising estimates, not learner measurements.
    outcomes[..., 0] = ids % 8 < 4
    outcomes[..., 1] = ids % 8 < 5
    outcomes[..., 2] = ids % 8 < 6
    outcomes[..., 3] = ids % 8 < 4
    outcomes[..., 4] = ~outcomes[..., 3]
    result = paired(outcomes, ids, design)
    require(
        result["raw_gap"]["estimate"] == 0.125 and result["supported_minus_supplied"]["estimate"] == -0.25,
        "Paired statistic drift",
    )
    require(
        result["strongest"]["lower"] >= 0.5 and result["strongest"]["upper"] > 0.5,
        "Must reselect strongest control per draw",
    )
    return dict(
        synthetic_only=True,
        example=result,
        design=balance(),
        public_intervals=None,
        public_intervals_reason="One family per cell and confounded setting",
    )
