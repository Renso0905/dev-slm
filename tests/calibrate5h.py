"""Pre-training sensitivity analysis. Synthetic Bernoulli families only."""

import json
import sys
from pathlib import Path

import numpy as np

from dev_slm.train.development import (
    DEPS,
    RETENTION_N,
    REVIEWS,
    SCREEN_N,
    SKILLS,
    apply_review,
    initial,
    selected,
    ticket,
)

N = 4096
B = RETENTION_N
S = SCREEN_N


def trajectory(p, rng, extra_rng):
    # Preserve the 5G random stream for all fresh scores, screens, and first 64 baseline outcomes.
    levels = np.zeros((N, 13), int)
    passes = np.zeros_like(levels)
    base = np.full((N, 13, 3), -1, int)
    index = np.arange(N)
    blocked = np.zeros(N, int)
    at = np.zeros(N, int)
    refs = [initial() for _ in range(6)]
    expansions = tests = 0
    for u in REVIEWS:
        before = levels.copy()
        screen = rng.binomial(S, p, base.shape)
        active = base >= 0
        flag = 20 * (base - screen * (B // S)) > B
        extra = np.zeros_like(base)
        extra[flag] = extra_rng.binomial(B - S, p, int(flag.sum()))
        expansions += int(flag.sum())
        tests += int(active.sum())
        miss = (flag & (20 * (base - screen - extra) > B)).any(axis=(1, 2))
        blocked += miss
        results = [{} for _ in refs]
        for i in selected(u):
            fresh = rng.binomial(S, p, N)
            baseline = rng.binomial(S, p, N) + extra_rng.binomial(B - S, p, N)
            for z, record in enumerate(results):
                pair = [int(fresh[z]), S]
                record[SKILLS[i]] = dict(families=S, difficulty=int(levels[z, i]), names=pair, wording=pair)
                if passes[z, i]:
                    record[SKILLS[i]]["baseline"] = [int(baseline[z]), B]
            passes[:, i] = np.where((fresh >= 52) & ~miss, passes[:, i] + 1, 0)
            promote = (passes[:, i] >= 2) & (before[:, DEPS[i]] > 0).all(axis=1)
            take = promote & (base[index, i, levels[:, i]] < 0)
            base[index[take], i, levels[take, i]] = baseline[take]
            levels[promote, i] = np.minimum(2, levels[promote, i] + 1)
            passes[:, i] = np.where(promote, 0, np.minimum(1, passes[:, i]))
        at[(at == 0) & (levels[:, 12] > 0)] = u
        for z, state in enumerate(refs):
            state["update"] = u
            retention = {}
            for i, k in enumerate(state["skills"]):
                for b in k["baselines"]:
                    d = b["difficulty"]
                    item = dict(screen=[int(screen[z, i, d]), S])
                    if flag[z, i, d]:
                        item["extra"] = [int(extra[z, i, d]), B - S]
                    retention[f"{i}/{d}"] = item
            summary = dict(**ticket(state, "fixture"), results=results[z], retention=retention)
            # Round-trip the entire prior state and repeat the review in a separate replica.
            twin = json.loads(json.dumps(state))
            for cursor in (state, twin):
                apply_review(cursor, summary, "fixture")
            assert state == twin
            assert [k["difficulty"] for k in state["skills"]] == levels[z].tolist()
            assert [k["passes"] for k in state["skills"]] == passes[z].tolist()
    return dict(
        acquisition=int(sum(at > 0)),
        median_first_if_reached=float(np.median(at[at > 0])) if at.any() else None,
        median_caps=float(np.median((levels == 2).sum(axis=1))),
        all_caps=int((levels == 2).all(axis=1).sum()),
        mean_vetoed_reviews=float(blocked.mean()),
        ever_blocked=int((blocked > 0).sum()),
        expansion_rate=expansions / tests,
        mean_families_per_retest=S + (B - S) * expansions / tests,
    )


def pressure(p, drop, rng, n=100000):
    # A shared latent uniform draw for 75% of paired items, independent redraw for the rest.
    # No fixed panel is used by the candidate. Repeated screens share the original baseline.
    q = p - drop
    x = rng.binomial(S, p, n)
    full = x + rng.binomial(B - S, p, n)
    stats = {}
    for j in range(3):
        y = rng.binomial(S, q, n)
        more = rng.binomial(B - S, q, n)
        paired = rng.binomial(x, 0.75 * q / p + 0.25 * q) + rng.binomial(S - x, 0.25 * q)
        screen = 20 * (full - y * (B // S)) > B
        old = 20 * (x - y) > S
        large = 20 * (full - y - more) > B
        for method, mask, cost in (
            ("5g", old, S),
            ("confirm64", old & (20 * (x - rng.binomial(S, q, n)) > S), S * (1 + old.mean())),
            ("paired64", 20 * (x - paired) > S, S),
            ("always1024", large, B),
            ("staged", screen & large, S + (B - S) * screen.mean()),
        ):
            if not j:
                rate = float(mask.mean())
                stats[method] = dict(one=rate, any_of_13=1 - (1 - rate) ** 13, families=float(cost), ever=mask)
            else:
                stats[method]["ever"] |= mask
    for r in stats.values():
        r["within_three"] = float(r.pop("ever").mean())
    return stats


def run():
    rng = np.random.default_rng(18062026)
    extra = np.random.default_rng(51024)
    stable = {str(p): trajectory(p, rng, extra) for p in (1.0, 0.99, 0.95, 0.90)}
    pressure_rng = np.random.default_rng(514)
    results = {str(d): pressure(0.95, d / 100, pressure_rng) for d in (0, 4, 5, 6, 10, 15, 20)}
    assert stable["0.95"]["acquisition"] > 4000 and results["10"]["staged"]["one"] > 0.8
    return dict(
        baseline=B,
        screen=S,
        trajectories=N,
        reviews=len(REVIEWS),
        replicated=6 * 4 * len(REVIEWS),
        stable=stable,
        pressure_n=100000,
        pressure_at_95=results,
    )


if __name__ == "__main__":
    report = run()
    print(report["stable"])
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2))
