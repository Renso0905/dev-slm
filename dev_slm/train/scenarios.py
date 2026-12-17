"""Deterministic synthetic feedback, without model or optimizer calls."""

import argparse
from collections import Counter
from pathlib import Path

from dev_slm.train.development import (
    MEM,
    REVIEWS,
    SKILLS,
    Pilot,
    apply_review,
    atomic,
    digest,
    initial,
    plan_update,
    restore,
    selected,
    ticket,
)

CASES = ("none", "miss", "pass", "alternating", "stalled", "regression", "provisional")
BREAKS = (47, 99, 304, 305, 2442, 2443, 3051)


def advance_plan(state, case):
    plan = plan_update(state)
    u = plan["update"]
    if u in REVIEWS:
        r = {}
        for i in selected(u):
            n = 20 if case == "provisional" else 64
            hit = (
                case not in ("miss", "none")
                and not (case == "stalled" and i == 0)
                and not (case == "alternating" and len(state["skills"][i]["history"]) % 2)
            )
            pair = [n if hit else 0, n]
            if case != "none":
                r[SKILLS[i]] = dict(families=n, names=pair, wording=pair, baseline=[1024 if hit else 0, 1024])
        retention = {
            f"{i}/{b['difficulty']}": (
                {"screen": [0, 64], "extra": [0, 960]} if case == "regression" else {"screen": [64, 64]}
            )
            for i, k in enumerate(state["skills"])
            for b in k["baselines"]
        }
        apply_review(state, dict(**ticket(state, "fixture"), results=r, retention=retention), "fixture")
    return plan


def simulate(case):
    state = initial()
    trace = []
    snapshots = {}
    slots = Counter()
    cells = Counter()
    exposure = Counter()
    from dev_slm.data.events import channel

    config = Pilot()
    for u in range(1, 3053):
        plan = advance_plan(state, case)
        if sum(w["layout"] == "prefix_lm" for w in plan["windows"]) != 8:
            raise ValueError("Prefix drift")
        for w in plan["windows"]:
            if w["skill"] is None:
                continue
            slots[str(w["skill"])] += 1
            if w["delivered"] == "recovery":
                exposure[f"recovery_{w['skill']}_{w['difficulty']}"] += 1
                if w["practice"] is not None or w["fallback"] or w["requested"] != w["skill"]:
                    raise ValueError("Misreported recovery lesson")
            if w["preview"]:
                if w["fallback"] or w["delivered"] != "guided" or w["difficulty"] != 0:
                    raise ValueError("Misreported preview")
                exposure[w["preview"]] += 1
            if w["skill"] in (7, 8) and w["memory"] and channel(w) == "mixed":
                exposure["action_" + str(w["links"])] += 1
            if w["skill"] == 6 and channel(w) != "missing":
                exposure["route_" + str(w["links"])] += 1
            if w["skill"] == 12 and not w["fallback"]:
                exposure["two_operators"] += 1
            cells[
                f"{plan['phase']}/{w['source']}/{w['skill']}/{w['difficulty']}/{w['layout']}/{int(w['memory'])}/{w['delivered']}"
            ] += 1
            if (w["delivered"] == "prerequisite") != bool(w["fallback"]) or w["difficulty"] > 2:
                raise ValueError("Unattributed practice")
        trace.append(digest(plan))
        if u in BREAKS:
            snapshots[u] = restore(state)
    restore(state)
    if (
        state["used"] != list(config.sources.values())
        or state["memory"] != MEM
        or sum(slots.values()) != 61528
        or sum(state["delivered"].values()) != 61528
    ):
        raise ValueError("Budget drift")
    if (
        state["delivered"]["stretch"] != state["buckets"]["stretch"]
        or exposure["route_3"] < 500
        or exposure["two_operators"] < 1200
        or min(exposure["action_2"], exposure["action_3"]) < 800
    ):
        raise ValueError("Practice vanished")
    restarted = {}
    for u, cursor in snapshots.items():
        end = min(u + 100, 3052)
        if [digest(advance_plan(cursor, case)) for _ in range(u, end)] != trace[u:end]:
            raise ValueError("Resume drift")
        restarted[str(u)] = end - u
    levels = [s["difficulty"] for s in state["skills"]]
    if case in ("none", "miss", "provisional", "alternating") and any(levels):
        raise ValueError("False promotion")
    if case == "stalled" and (levels[0] or exposure["recovery_0_0"] < 64):
        raise ValueError("Stall ignored")
    return dict(
        sources=state["used"],
        reads=state["memory"],
        positions=3052 * 32768,
        requested=state["buckets"],
        realized=state["delivered"],
        fallback=state["fallbacks"],
        skills=slots,
        exposure=exposure,
        levels=levels,
        trace=digest(trace),
        resume=restarted,
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False, parents=True)
    for case in CASES:
        result = simulate(case)
        print(case, result["realized"], result["levels"], flush=True)
        atomic(folder / (case + ".json"), result)
