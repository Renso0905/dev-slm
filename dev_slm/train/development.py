"""One-based, metadata-only developmental planning. No model or optimizer imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA = "dev-slm-development-v1"
SKILLS = (
    "symbols discrimination naming observable arbitrary inverse composition function "
    "context network analogy perspective acquisition"
).split()
DEPS = [(), (0,), (0,), (0,), (1, 2, 3), (4,), (5,), (5,), (4, 7), (6, 7, 8), (6, 9), (2, 8, 9), (9, 10, 11)]
SOURCES = "english dialogue naming relations evidence actions conventions abstraction replay".split()
POOL = [(), (), (0, 1, 2), (3, 4, 5, 6, 9), (1, 2, 4, 7, 8, 9, 12), (7, 8), (4, 12), (10, 11), ()]
ENDS = [305, 763, 1526, 2289, 3052]
MEM = [1952, 5130, 12208, 15870, 17091]
REVIEWS = sorted({*ENDS, *range(100, 3053, 100)})
SAVES = sorted({0, 31, *REVIEWS})
BUCKETS = "emerging maintenance transfer difficult stretch".split()
RETENTION_N = 1024
SCREEN_N = 64
DEFAULT = Path("configs/unified_2m_pilot.json")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def seed(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str, (1701, *parts))).encode()).digest()[:8], "big")


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        f.write(data if isinstance(data, str) else json.dumps(data, indent=2, allow_nan=False))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


@dataclass(frozen=True)
class Pilot:
    schema: str = SCHEMA
    tier: str = "M3-2M-UNIFIED"
    seed: int = 1701
    updates: int = 3052
    windows: int = 32
    context: int = 1024
    prefix: int = 24416
    sources: dict = field(
        default_factory=lambda: dict(zip(SOURCES, [24416, 9767, 9766, 14650, 14650, 9766, 7813, 4883, 1953]))
    )
    memory: list = field(default_factory=lambda: list(zip(ENDS, MEM)))
    batches: list = field(default_factory=lambda: [[8, 4], [4, 8]])
    loops: list = field(default_factory=lambda: [2, 8])
    wsd: list = field(default_factory=lambda: [153, 2289, 610, 0.05])
    lr: float = 0.001
    decay: float = 0.1
    clip: float = 1.0
    ema: float = 0.995
    losses: dict = field(default_factory=lambda: dict(mtp=0.2, midpoint=0.3, jepa=0.02, infonce=0.1))
    disabled: list = field(
        default_factory=lambda: "self_rho frequency_floor fixed_point fim sleep copy_override".split()
    )

    @property
    def identity(self):
        return digest(asdict(self))

    @classmethod
    def load(cls, path=DEFAULT):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if digest(data) != cls().identity:
            raise ValueError("Unknown or changed pilot contract")
        return cls(**data)


def initial():
    skills = [
        dict(
            difficulty=0, capped=False, passes=0, misses=0, history=[], baselines=[], exposures={}, reason="unreviewed"
        )
        for _ in SKILLS
    ]
    return dict(
        schema=SCHEMA,
        config=Pilot().identity,
        update=0,
        used=[0] * 9,
        deficits=[0] * 9,
        memory=[0] * 5,
        prefix=0,
        replay_left=1953,
        skills=skills,
        reviews=[],
        redistributed={},
        buckets={},
        delivered={},
        fallbacks={},
        depths={},
    )


def phase(u):
    return next(i for i, end in enumerate(ENDS) if u <= end)


def restore(snapshot):
    s = json.loads(json.dumps(snapshot))
    validate_baselines(s)
    n = s["update"] * 32
    if (
        s["schema"] != SCHEMA
        or s["config"] != Pilot().identity
        or not 0 <= n <= 97664
        or sum(s["used"]) != n
        or s["prefix"] * 4 != n
        or s["replay_left"] != 1953 - s["used"][-1]
        or s["deficits"] != [n * q - 97664 * v for q, v in zip(Pilot().sources.values(), s["used"])]
        or [r["update"] for r in s["reviews"]] != [u for u in REVIEWS if u <= s["update"]]
    ):
        raise ValueError("Corrupt or uncommitted cursor")
    actual = []
    for i, end in enumerate(ENDS):
        start = ([0] + ENDS)[i]
        actual.append(MEM[i] * max(0, min(s["update"], end) - start) // (end - start))
    if (
        actual != s["memory"]
        or sum(s["depths"].values()) != s["update"]
        or any(not 0 <= v <= q for q, v in zip(Pilot().sources.values(), s["used"]))
        or s["used"][-1] * 50 > n
        or len(s["used"]) != 9
        or len(s["skills"]) != 13
        or any(k["difficulty"] not in (0, 1, 2) or k["capped"] != (k["difficulty"] == 2) for k in s["skills"])
        or sum(s["delivered"].values()) != sum(s["buckets"].values())
        or s["delivered"].get("prerequisite", 0) != sum(s["fallbacks"].values())
    ):
        raise ValueError("Schedule drift")
    return s


def selected(u):
    if u not in REVIEWS:
        raise ValueError("No review due")
    if u in ENDS:
        return list(range(13))
    i = u // 100 - 1
    # Preserve the rotation and leave two full late pairs for smaller doses.
    extra = [12] if u in (2700, 2800, 2900, 3000) else []
    return [i % 13, (i + 1) % 13, *extra]


def ticket(s, snapshot):
    u = s["update"]
    if not snapshot or len(s["reviews"]) >= len(REVIEWS) or u != REVIEWS[len(s["reviews"])]:
        raise ValueError("Stale or out-of-order review")
    return dict(update=u, review_id=digest([u, snapshot, SCHEMA]), snapshot=snapshot, seed=seed("evaluation", u))


def count(wins, total):
    if type(wins) is not int or type(total) is not int or not 0 <= wins <= total:
        raise ValueError("Bad complete-set counts")
    if not total:
        return dict(complete=0, families=0, rate=None, interval=None)
    p = wins / total
    a = 1.96**2 / total
    d = math.sqrt(a * (p * (1 - p) + a / 4))
    return dict(complete=wins, families=total, rate=p, interval=[(p + a / 2 + x) / (1 + a) for x in (-d, d)])


def checked(pair):
    if pair is None:
        return count(0, 0)
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("Malformed measurement")
    return count(*pair)


def validate_baselines(state):
    for skill in state["skills"]:
        seen = set()
        for baseline in skill["baselines"]:
            level = baseline["difficulty"]
            score = baseline["score"]
            if (
                type(level) is not int
                or level not in range(3)
                or level in seen
                or score.get("families") != RETENTION_N
                or score != count(score.get("complete"), RETENTION_N)
            ):
                raise ValueError("Invalid or duplicate retention baseline")
            seen.add(level)


def flagged(base, now):
    # Compare integer ratios. Exactly five percentage points is acceptable.
    a, n = base
    b, m = now
    return 20 * (a * m - b * n) > n * m


def retention_total(base, result):
    """Keep both stages auditable. Partial or missing required stages are provisional."""
    if base.get("families") != RETENTION_N:
        raise ValueError("Invalid baseline size")
    if result is None:
        return checked(None)
    if not isinstance(result, dict) or set(result) - {"screen", "extra"}:
        raise ValueError("Expected staged retention data")
    screen = checked(result.get("screen"))
    if screen["families"] > SCREEN_N:
        raise ValueError("Oversized screen")
    if screen["families"] != SCREEN_N:
        if "extra" in result:
            raise ValueError("Expansion without completed screen")
        return checked(None)
    if not flagged([base["complete"], RETENTION_N], result["screen"]):
        if "extra" in result:
            raise ValueError("Unexpected retention expansion")
        return screen
    extra = checked(result.get("extra"))
    if extra["families"] > RETENTION_N - SCREEN_N:
        raise ValueError("Oversized expansion")
    if extra["families"] != RETENTION_N - SCREEN_N:
        return checked(None)
    return count(screen["complete"] + extra["complete"], RETENTION_N)


def apply_review(s, summary, snapshot):
    """Validate all feedback before committing any change. Only aggregate pairs cross this boundary."""
    t = ticket(s, snapshot)
    if set(summary) != set(t) | {"results", "retention"} or any(summary[k] != v for k, v in t.items()):
        raise ValueError("Wrong snapshot or review")
    validate_baselines(s)
    skills = json.loads(json.dumps(s["skills"]))
    required = {f"{i}/{b['difficulty']}": b for i, k in enumerate(skills) for b in k["baselines"]}
    if set(summary["retention"]) - set(required):
        raise ValueError("Unexpected retention probe")
    drops = []
    for tag, b in required.items():
        now = retention_total(b["score"], summary["retention"].get(tag))
        if now["families"] >= 64:
            drops.append(round(100 * (b["score"]["rate"] - now["rate"]), 8))
    drop = max(drops, default=0) if len(drops) == len(required) else None
    ids = selected(t["update"])
    if set(summary["results"]) - {SKILLS[i] for i in ids}:
        raise ValueError("Unexpected skill")
    for i in ids:
        k = skills[i]
        r = summary["results"].get(SKILLS[i], {})
        d = k["difficulty"]
        if set(r) - {"families", "names", "wording", "baseline", "slices", "difficulty"} or r.get("difficulty", d) != d:
            raise ValueError("Wrong difficulty or private field")
        n = r.get("families", 0)
        names, words, base = (checked(r.get(k)) for k in ("names", "wording", "baseline"))
        if type(n) is not int or not 0 <= n <= 10000 or max(names["families"], words["families"]) > n:
            raise ValueError("Inflated independent count")
        slices = {}
        for key, pair in r.get("slices", {}).items():
            axis, idx = key.split("/")
            if (
                axis not in ("domain", "frame", "length", "wording", "channel", "distractors", "depth")
                or not idx.isdigit()
            ):
                raise ValueError("Unsafe breakdown")
            slices[key] = checked(pair)
        eligible = min(n, names["families"], words["families"]) >= 64 and drop is not None
        reason = "provisional" if r else "unknown"
        if base["families"] > RETENTION_N:
            raise ValueError("Oversized baseline")
        if eligible:
            passed = names["rate"] >= 0.8 and words["rate"] >= 0.7 and drop <= 5
            # An incomplete new baseline must not count a second pass or erase a streak.
            if (
                passed
                and k["passes"]
                and all(s["skills"][j]["difficulty"] for j in DEPS[i])
                and not any(b["difficulty"] == d for b in k["baselines"])
                and base["families"] != RETENTION_N
            ):
                eligible = False
        if eligible:
            if passed:
                k["passes"] += 1
                k["misses"] = 0
                k.pop("remediation", None)
                reason = "first_pass"
                if k["passes"] >= 2:
                    if not all(s["skills"][j]["difficulty"] for j in DEPS[i]):
                        # Keep the latest eligible pass. A blocked pair must never
                        # make the next review less useful than a previous miss.
                        k["passes"] = 1
                        reason = "prerequisite_practice"
                    else:
                        if not any(b["difficulty"] == d for b in k["baselines"]):
                            k["baselines"].append(dict(difficulty=d, review=t["review_id"], score=base))
                        k.update(difficulty=min(2, d + 1), passes=0, capped=d >= 1)
                        reason = "maintenance" if d == 2 else "advance_one_level"
            else:
                k["passes"] = 0
                k["misses"] += 1
                reason = "prerequisite_practice" if k["misses"] >= 2 else "below_threshold"
        k["reason"] = reason
        k["history"].append(
            dict(
                **t,
                difficulty=d,
                reason=reason,
                families=n,
                names=names,
                wording=words,
                retention_drop_pp=drop if required else None,
                slices=slices,
                eligible=eligible,
                passes=k["passes"],
                misses=k["misses"],
            )
        )
    s["skills"] = skills
    s["reviews"].append(dict(**t, retention=summary["retention"]))


def increment(mapping, key):
    mapping[key] = mapping.get(key, 0) + 1


def lesson(s, source, rng):
    pool = POOL[source]
    if not pool:
        return None, 0, "fixed", None
    # Weighted deficit scheduling within the adaptive allocation.
    total = sum(s["buckets"].values()) + 1
    bucket = max(zip(BUCKETS, (40, 25, 20, 10, 5)), key=lambda p: total * p[1] - 100 * s["buckets"].get(p[0], 0))[0]
    increment(s["buckets"], bucket)
    skills = s["skills"]
    ready = [i for i in pool if all(skills[j]["difficulty"] for j in DEPS[i])]
    mastered = [i for i in pool if skills[i]["difficulty"]]
    candidates = {
        "emerging": [i for i in ready if not skills[i]["difficulty"]],
        "maintenance": mastered,
        "transfer": ready,
        "difficult": [i for i in ready if len(DEPS[i]) >= 2],
        "stretch": pool,
    }[bucket]
    if not candidates:
        increment(s["redistributed"], bucket)
    i = rng.choice(candidates or ready or pool)
    k = skills[i]
    prerequisite = None
    if not candidates or k["misses"] >= 2:
        prerequisite = rng.choice(DEPS[i] or (0,))
    difficulty = 0 if prerequisite is not None else k["difficulty"]
    return i, difficulty, bucket, prerequisite


def recovery_due(state, skill):
    learner = state["skills"][skill]
    if learner["misses"] < 2 or not all(state["skills"][j]["difficulty"] for j in DEPS[skill]):
        return False
    learner["remediation"] = learner.get("remediation", 0) + 1
    return learner["remediation"] % 3 == 0


def preview_slot(source, skill, n, p, prefix, memory, bucket):
    """Deterministic practice within purpose. Never writes a mastery field."""
    if bucket == "stretch":
        return None
    roll = seed("guided", n) % 100
    if source == "naming" and roll < (82 if memory and prefix else 19):
        return "label", 2
    if source == "relations" and roll < 24:
        return "route", 6
    if source == "conventions" and roll < 36:
        return "convention", 12
    if source == "evidence" and skill not in (7, 8) and roll < 10:
        return "chain", 7 + seed("consequence", n) % 2
    if skill in (7, 8) and roll >= (42, 30, 20, 14, 12)[p]:
        return "chain", None
    return None


def plan_update(s, budget=32):
    """Advance a tentative cursor. Discard it on failure. Commit after any review."""
    u = s["update"] + 1
    if budget != 32 or u > 3052 or len(s["reviews"]) != sum(x < u for x in REVIEWS):
        raise ValueError("Budget exhausted or feedback pending")
    p = phase(u)
    start = ([0] + ENDS)[p]
    target = MEM[p] * (u - start) // (ENDS[p] - start)
    enabled = set(random.Random(seed("retrieval", u)).sample(range(32), target - s["memory"][p]))
    s["memory"][p] = target
    prefix = random.Random(seed("layout", u)).randrange(4)
    depth = random.Random(seed("loops", u)).randint(2, 8)
    increment(s["depths"], str(depth))
    weights = list(Pilot().sources.values())
    rng = random.Random(seed("source", u))
    windows = []
    for j in range(32):
        n = 32 * (u - 1) + j + 1
        # The replay cap holds even on the first few windows.
        due = [n * q - 97664 * v for q, v in zip(weights, s["used"])]
        allowed = [i for i, q in enumerate(weights) if s["used"][i] < q and (i != 8 or (s["used"][i] + 1) * 50 <= n)]
        i = max(allowed, key=due.__getitem__)
        skill, difficulty, bucket, practice = lesson(s, i, rng)
        requested = skill
        fallback = None
        layout = "prefix_lm" if j // 8 == prefix else "causal_ntp"
        guided = preview_slot(SOURCES[i], skill, n, p, layout == "prefix_lm", j in enabled, bucket)
        preview = None
        links = 0
        if guided:
            preview, choice = guided
            skill = skill if choice is None else choice
            difficulty = 0
            practice = None
            delivered = "guided"
        elif bucket == "stretch":
            practice = None
            difficulty = min(2, s["skills"][skill]["difficulty"] + 1)
            delivered = bucket
        elif practice is not None and recovery_due(s, skill):
            # Keep two scaffolded slots per full retry. Never promote without a review.
            practice = None
            difficulty = s["skills"][skill]["difficulty"]
            delivered = "recovery"
        elif practice is not None:
            fallback = "two_misses" if s["skills"][skill]["misses"] >= 2 else "empty_bucket"
            if fallback == "two_misses" and practice in POOL[i]:
                skill = practice
            increment(s["fallbacks"], fallback)
            delivered = "prerequisite"
        else:
            delivered = bucket
        if skill in (7, 8):
            if preview == "chain":
                links = 3 if seed("relay", n) % 100 < (18, 27, 39, 49, 56)[p] else 2
            else:
                links = 1 if fallback else (2 if not difficulty else 3)
        if skill == 6:
            links = (
                2 + int(seed("trail", n) % 100 < (24, 32, 42, 53, 60)[p])
                if preview == "route"
                else 1
                if fallback
                else 2
                if not difficulty
                else 3
            )
        if skill is not None:
            increment(s["skills"][skill]["exposures"], str(difficulty))
            increment(s["delivered"], delivered)
        windows.append(
            dict(
                id=n,
                source=SOURCES[i],
                cursor=s["used"][i],
                world=seed("world", n),
                retrieval=seed("lookup", n),
                layout=layout,
                memory=j in enabled,
                skill=skill,
                difficulty=difficulty,
                bucket=bucket,
                practice=practice,
                requested=requested,
                preview=preview,
                links=links,
                delivered=delivered,
                fallback=fallback,
                register_at=96,
                masks="prefix96-reg4-eos" if layout == "prefix_lm" else "causal-reg4-eos",
            )
        )
        s["used"][i] += 1
        s["replay_left"] -= int(i == 8)
    s.update(update=u, prefix=s["prefix"] + 8, deficits=[n * q - 97664 * v for q, v in zip(weights, s["used"])])
    return dict(
        update=u,
        phase=p + 1,
        positions=n * 1024,
        loops=depth,
        windows=windows,
        review_seed=seed("evaluation", u) if u in REVIEWS else None,
        save=u in SAVES,
        metrics=u % 25 == 0,
    )


def simulate(out=None):
    s = initial()
    edges = []
    h = hashlib.sha256()
    for u in range(1, 3053):
        plan = plan_update(s)
        if u in REVIEWS:
            snap = f"simulation-{u}"
            apply_review(s, dict(**ticket(s, snap), results={}, retention={}), snap)
        h.update(digest(plan).encode())
        if u in SAVES:
            edges.append(
                dict(
                    update=u,
                    positions=plan["positions"],
                    phase=plan["phase"],
                    memory=sum(s["memory"]),
                    prefix=s["prefix"],
                    used=s["used"][:],
                    review=plan["review_seed"],
                )
            )
    if (
        s["memory"] != MEM
        or s["prefix"] != 24416
        or any(s["deficits"])
        or s["replay_left"]
        or edges[-1]["positions"] != 100007936
        or sum(s["used"]) != 97664
    ):
        raise ValueError("Schedule drift")
    result = dict(
        schema=SCHEMA,
        mode="simulation",
        config=s["config"],
        real_optimizer_steps=0,
        sources=dict(zip(SOURCES, s["used"])),
        memory=s["memory"],
        enabled=sum(s["memory"]),
        prefix=s["prefix"],
        causal=sum(s["used"]) - s["prefix"],
        windows=sum(s["used"]),
        positions=plan["positions"],
        buckets=s["buckets"],
        delivered=s["delivered"],
        fallbacks=s["fallbacks"],
        redistributed=s["redistributed"],
        depths=s["depths"],
        milestones=edges,
        sha256=h.hexdigest(),
    )
    if out:
        atomic(out / "plan.json", result)
        atomic(out / "controller.json", s)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan"])
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    Pilot.load(args.config)
    args.out.mkdir(parents=True, exist_ok=False)
    print({k: v for k, v in simulate(args.out).items() if k != "milestones"})
