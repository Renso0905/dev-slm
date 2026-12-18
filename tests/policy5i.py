"""Paired retention sensitivity study, entirely synthetic. No live policy selection."""

import json
import sys
from pathlib import Path

import numpy as np

from dev_slm.train.development import DEPS, RETENTION_N, REVIEWS, SCREEN_N, SKILLS, selected

B, S = RETENTION_N, SCREEN_N
K = len(SKILLS)
N = 1024
SEED = 461905
START = 2300


def closure():
    reach = np.eye(K, dtype=bool)
    for i, parents in enumerate(DEPS):
        for j in parents:
            reach[j, i] = True
    for j in range(K):
        reach |= reach[:, j, None] & reach[None, j, :]
    return reach


REACH = closure()


def blocks(gaps):
    """Input shape [panel,skill,level], pooled gaps in successes. Unsampled levels have zero gap."""
    flagged = (20 * gaps > B).any(axis=2)
    global_block = flagged.any(axis=1, keepdims=True)
    escalate = (flagged.sum(axis=1) >= 3) | (10 * gaps.max(axis=(1, 2)) >= B)
    local = (flagged @ REACH) | escalate[:, None]
    return np.broadcast_to(global_block, local.shape), local


def sample(rng, n, p, share):
    common = int(n * share)
    # One shared binomial per panel, nested for differing rates.
    lo = float(p.min())
    hi = float(p.max())
    shared = rng.binomial(common, lo, (N, 1, 1))
    if hi > lo:
        shared = shared + (p == hi) * rng.binomial(common - shared, (hi - lo) / (1 - lo))
    return shared + rng.binomial(n - common, p, (N, K, 3))


def stats(x):
    return round(float(np.mean(x)), 6)


def paired(a, b):
    delta = b.astype(float) - a
    mean = delta.mean()
    margin = 1.96 * delta.std(ddof=1) / np.sqrt(len(a))
    return dict(
        global_rule=stats(a), dependency=stats(b), delta_ci95=[round(mean - margin, 6), round(mean + margin, 6)]
    )


def simulate(share, pp, scope, duration):
    rng = np.random.default_rng(SEED)
    # Skill 5 is Inverse, whose transitive dependents include Composition and Function.
    hit = np.full((1, K, 1), scope == "all")
    hit[:, 5] = True
    stationary = np.full_like(hit, 0.95, dtype=float)
    level = np.zeros((2, N, K), int)
    streak = np.zeros_like(level)
    base = np.full((2, N, K, 3), -1, int)
    at = np.zeros((2, N), int)
    metrics = {
        k: np.zeros_like(at)
        for k in (
            "unrelated_blocks",
            "affected_advances",
            "unrelated_advances",
            "resets",
            "retest_families",
            "baseline_families",
            "expansions",
            "missed_flags",
            "flagged",
            "after_dip_clear",
        )
    }
    idx = np.arange(N)
    arms = np.arange(2)[:, None]
    onset = None
    for u in REVIEWS:
        active = (u >= START and (duration == "persistent" or u == START)) and pp > 0
        q = stationary - hit * (pp / 100 if active else 0)
        # Both arms consume identical per-address draws even when their schedules diverge.
        screen = sample(rng, S, q, share)
        extra = sample(rng, B - S, q, share)
        refs = sample(rng, B, stationary, share)
        fresh = sample(rng, S, stationary, share)
        present = base >= 0
        expand = present & (20 * (base - screen * (B // S)) > B)
        gaps = np.where(expand, base - screen - extra, 0)
        stop = np.stack((blocks(gaps[0])[0], blocks(gaps[1])[1]))
        metrics["retest_families"] += (present * S + expand * (B - S)).sum(axis=(2, 3))
        metrics["expansions"] += expand.sum(axis=(2, 3))
        metrics["flagged"] += stop.any(axis=2)
        if active and pp > 5:
            metrics["missed_flags"] += (present & hit & (20 * gaps <= B)).sum(axis=(2, 3))
        if u == START:
            assert np.array_equal(base[0], base[1])
            onset = dict(
                mean_levels=stats(present[0].sum(axis=(1, 2))),
                any_veto=stats(stop[0].any(axis=1)),
                mean_blocked_skills=paired(stop[0].sum(axis=1), stop[1].sum(axis=1)),
            )
        if u == 2400 and duration == "dip":
            metrics["after_dip_clear"] += ~stop.any(axis=2)
        before = level.copy()
        for i in selected(u):
            d = before[:, :, i]
            eligible = fresh[idx, i, d] >= 52
            needed = (before[:, :, list(DEPS[i])] > 0).all(axis=2)
            new = base[arms, idx, i, d] < 0
            stage = eligible & (streak[:, :, i] > 0) & needed & new
            metrics["baseline_families"] += stage * B
            blocked = stop[:, :, i]
            affected = bool(active and (scope == "all" or REACH[5, i]))
            if not affected:
                metrics["unrelated_blocks"] += blocked & eligible
            metrics["resets"] += blocked & (streak[:, :, i] > 0)
            passed = eligible & ~blocked
            promote = passed & (streak[:, :, i] > 0) & needed
            metrics["affected_advances" if affected else "unrelated_advances"] += promote & (d < 2)
            for arm in range(2):
                take = promote[arm] & new[arm]
                base[arm, idx[take], i, d[arm, take]] = refs[idx[take], i, d[arm, take]]
            level[:, :, i] = np.minimum(2, d + promote.astype(int))
            streak[:, :, i] = (passed & ~promote).astype(int)
        at[(at == 0) & (level[:, :, 12] > 0)] = u
    return dict(
        shared=share,
        decline_pp=pp,
        scope=scope,
        duration=duration,
        onset=onset,
        reached=paired(*(at > 0)),
        first_median=[float(np.median(z[z > 0])) if z.any() else None for z in at],
        **{k: paired(*v) for k, v in metrics.items()},
    )


def fixed():
    # Reference panels at fixed sizes, baseline held for all three retests.
    out = []
    for share in (0, 0.5, 1):
        for pp in (0, 4, 5, 6, 10, 15):
            rng = np.random.default_rng(SEED + 1)
            p = np.array([[[0.95]]])
            base = sample(rng, B, p, share)
            seen = np.zeros_like(base, bool)
            for t in range(3):
                s = sample(rng, S, p - pp / 100, share)
                e = sample(rng, B - S, p - pp / 100, share)
                seen |= (20 * (base - 16 * s) > B) & (20 * (base - s - e) > B)
                if t in (0, 2):
                    out.append(
                        dict(
                            shared=share,
                            decline_pp=pp,
                            review=t + 1,
                            single=stats(seen[:, 0, 0]),
                            any13=stats(seen[:, :, 0].any(axis=1)),
                            any32=stats(seen.reshape(N, -1)[:, :32].any(axis=1)),
                        )
                    )
    return out


if __name__ == "__main__":
    results = []
    for share in (0, 0.5, 1):
        results.append(simulate(share, 0, "all", "persistent"))
        for scope in ("inverse", "all"):
            for duration in ("dip", "persistent"):
                for pp in (4, 5, 6, 10, 15):
                    row = simulate(share, pp, scope, duration)
                    print(share, scope, duration, pp, row["unrelated_blocks"], flush=True)
                    results.append(row)
    Path(sys.argv[1]).write_text(
        json.dumps(
            dict(
                seed=SEED, panels=N, reviews=REVIEWS, onset=START, exploratory=True, trajectories=results, fixed=fixed()
            ),
            indent=2,
        )
    )
