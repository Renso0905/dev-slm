"""Construct a candidate manifest. Never writes review credentials or invokes confirmation."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from dev_slm.data import replay5j
from dev_slm.data.corpus import SCHEMA, lines, sha
from dev_slm.data.phase5b import PARENT
from dev_slm.eval.generalization import protocol
from dev_slm.train.development import Pilot


def coverage(checks, criteria):
    t = checks["totals"]
    if not (
        t["windows"] == t["scored"] == 64459
        and t["validation"] == 1318
        and t["scheduled"] == 65777
        and t["dependent"] == t["matched"] == t["sufficient"] == t["discriminating_supported"]
        and t["supported_events"] == t["dependent_events"]
        and not t["prior"]
        and t["copied"] == t["required_names"]
        and t["memory_actions"] >= criteria["min_actions"]
        and t["names"] >= criteria["min_names"]
        and t["challenge_correct"] == t["remaps"] == t["remap_flips"]
        and 2 * t["remaps"] == t["challenge_total"]
        and t["challenge_complete"] == 0
        and t["all_remaps"] >= t["all_later"] * criteria["remap"]
    ):
        raise ValueError("Coverage or shortcut regression")
    if min(t[k] for k in ("remaps", "required_names", "composition", "revision", "missing")) < 64:
        raise ValueError("Missing production challenge")
    for p in range(1, 6):
        for mode in ("causal_ntp", "prefix_lm"):
            cell = checks["slices"][f"{p}/{mode}"]
            if (
                not cell["memory_actions"]
                or not cell["names"]
                or cell["timely"] / cell["memory_actions"] < criteria["timely"]
                or cell["required_names"] / cell["names"] < criteria["naming"]
            ):
                raise ValueError("Missing or unsupported phase cell")


def freeze(root, proof, *, inventory_sha256, review_only=False):
    if (root / "manifest.json").exists():
        raise FileExistsError(root)
    checks = json.loads((root / "audit/events.json").read_bytes())
    if checks["rejected"] or checks["totals"]["windows"] != 64459:
        raise ValueError("Partial build")
    if json.loads((root / "audit/cross.json").read_bytes())["flags"]:
        raise ValueError("Review split collisions before freezing")
    coverage(checks, json.loads(Path("configs/phase5b.json").read_bytes())["thresholds"])
    c = json.loads(Path("configs/phase5c.json").read_bytes())
    t = checks["totals"]
    n = t["memory_actions"]
    if (
        sum(t[f"links_{i}"] for i in range(1, 4)) != n
        or t["links_1"] / n < c["action_one_min"]
        or (t["links_2"] + t["links_3"]) / n < c["action_multi_min"]
        or t["links_3"] / n < c["action_three_min"]
        or t["tab_edits"] != 2 * n
        or t["manual_edits"] != 2 * (t["links_2"] + t["links_3"])
        or t["bridge_edits"] != 2 * t["links_3"]
        or t["two_operators"] < c["min_two_operator"]
        or t["operator_edits"] != t["two_operators"]
        or t["first_assignment"] != t["two_operators"]
        or t["assignment"] != t["two_operators"]
        or not 0.20 <= t.get("same_operator", 0) / t["two_operators"] <= 0.30
        or t["route_3"] < c["min_three_routes"]
    ):
        raise ValueError("Insufficient effective depth or intervention coverage")
    from dev_slm.data.forward_replay import verify_replay
    from dev_slm.data.validation import reference
    from dev_slm.tokenizer import DevelopmentalTokenizer

    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    verify = replay5j.verify_review if review_only else verify_replay
    verify(root, tok, inventory_sha256)
    monitor = reference(root, tok)
    plan = root / "audit/confirmation-final.json"
    with plan.open("x") as f:
        json.dump(protocol(), f, indent=2, sort_keys=True)
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    code = {p.as_posix(): sha(p) for p in Path("dev_slm").rglob("*.py")}
    if review_only:
        replay5j.inherited(files)
    release = dict(
        schema=replay5j.REVIEW if review_only else SCHEMA,
        monitor=monitor,
        inventory=inventory_sha256,
        parent=replay5j.PARENT if review_only else PARENT,
        review="candidate",
        config=Pilot().identity,
        files=files,
        implementation=code,
        generator=sha("dev_slm/data/workshop.py"),
        config_file=sha("configs/unified_2m_pilot.json"),
        criteria=sha("configs/phase5b.json"),
        refinement=sha("configs/phase5c.json"),
        protocol=sha(plan),
        windows=97664,
        training=False,
    )
    with (root / "manifest.json").open("x") as f:
        json.dump(release, f, indent=2, sort_keys=True)
    proof.mkdir(exist_ok=True, parents=True)
    (proof / "pins.json").write_text(
        json.dumps(
            dict(
                manifest=sha(root / "manifest.json"),
                protocol=sha(plan),
                criteria=release["criteria"],
                refinement=release["refinement"],
            ),
            indent=2,
        )
    )
    accounting(root, proof)


def accounting(root, proof):
    audit = root / "audit"
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert json.loads((audit / "confirmation-final.json").read_bytes()) == protocol()
    assert all(sha(p) == digest for p, digest in manifest["implementation"].items())
    assert not list(audit.glob("*.used"))
    review = [
        "# Review material for " + manifest["schema"],
        "",
        "Release "
        + sha(root / "manifest.json")
        + ". The following 30 examples per published source are from the training partition. "
        "Each identifier refers to the original source and row. "
        "Training does not use the surrounding metadata.",
        "",
    ]
    parts = {}
    plans = list(lines(root / "schedule.jsonl"))
    documents = {}
    pools = defaultdict(list)
    for d in lines(root / "index/documents.jsonl"):
        if d["split"] == "train":
            pools[d["provider"]].append(d)
            documents[d["id"]] = d["n"]
    rng = random.Random(271)
    for k, p in pools.items():
        for d in rng.sample(p, 30):
            review.extend(
                [
                    "## " + k + " · " + d["document"] + " · " + str(d["row"]),
                    "",
                    *["> " + ln for ln in d["text"].splitlines()],
                    "",
                ]
            )
    for w in lines(root / "index/windows.jsonl"):
        parts[w["id"]] = [documents[j] for j in w["parts"]]
    rep = json.loads((root / "replay/forward.json").read_bytes())
    for w in json.loads((root / "replay/schedule.json").read_bytes()):
        assert w["id"] not in parts
        parts[w["id"]] = [rep[j]["n"] for j in w["records"]]
    sample = set()
    for i in range(6):
        for d in lines(root / f"worlds/{i}.jsonl"):
            if d["split"] == "validation":
                continue
            w = d["window"]
            assert w["id"] not in parts
            parts[w["id"]] = [d["n"]]
            if w["skill"] not in sample:
                review.extend(["## Workshop · " + str(w["skill"]) + " · " + str(w["id"]), "", d["text"], ""])
                sample.add(w["skill"])
    assert len(sample) == 14
    (proof / "samples.md").write_text("\n".join(review), encoding="utf8")
    assert len(parts) == len(plans) == 97664
    by = defaultdict(Counter)
    count = Counter()
    warnings = Counter()
    for w in plans:
        bucket = by[w["source"]]
        group = parts[w["id"]]
        n = sum(group)
        assert n <= 1020 and min(group) > 0 and group[0] >= 129
        bucket["windows"] += 1
        bucket["content"] += n
        bucket["prefix"] += w["prefix"]
        bucket["memory"] += w["memory"]
        bucket["padding"] += 1020 - n
        bucket["registers"] += 4
        bucket["segments"] += len(group)
        bucket["over_15pct_padding"] += 1020 - n > 1024 * 0.15
        for a in range(1, 5):
            bucket["head" + str(a)] += (
                group[0] - 94 - a + (0 if w["prefix"] else 96 - a) + sum(max(0, x + 1 - a) for x in group[1:])
            )
    for k, v in by.items():
        assert v["windows"] == Pilot().sources[k]
        count.update(v)
    assert count["padding"] + count["registers"] + count["content"] == 100007936
    assert count["memory"] == 52251 and count["prefix"] == 24416
    for width in [4, 8]:
        compute = 0
        warn = 0
        for j in range(0, len(plans), width):
            tails = defaultdict(list)
            missing = 0
            for w in plans[j : j + width]:
                missing += 1020 - sum(parts[w["id"]])
                for seg in parts[w["id"]][1:]:
                    tails[(seg - 1) // 128].append(seg)
            compute += sum(len(lst) * max(lst) for lst in tails.values())
            warn += missing > 1024 * width * 0.15
        warnings[str(width)] = dict(
            extra_tensor_positions=compute, over15pct_padding_batches=warn, total_batches=len(plans) // width
        )
    print(count, warnings)
    out = dict(release=sha(root / "manifest.json"), overall=count, by_source=by, extra=warnings, protocol_verified=True)
    (proof / "accounting.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("proof", type=Path)
    p.add_argument("--inventory-sha256", required=True)
    p.add_argument("--review-only", action="store_true")
    args = p.parse_args()
    freeze(args.root, args.proof, inventory_sha256=args.inventory_sha256, review_only=args.review_only)
