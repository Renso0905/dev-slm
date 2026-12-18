"""Review-only delivery ledger over the original controller. No learner or launch path."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from dev_slm.data.corpus import lines
from dev_slm.data.development_sources import sha
from dev_slm.train.development import POOL, SOURCES, Pilot, digest
from tools.check5l import verify_files
from tools.experience5l.generator import Address, seed_for

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase5q_allocation.json"
PIN = "8c6a880e78121c36efeaa096488c7dde290c9113aa9d5c909a60fd22e9eaee60"


def check(value, reason):
    if not value:
        raise ValueError(reason)


def spec():
    check(sha(CONFIG) == PIN, "Allocation contract changed")
    cfg = json.loads(CONFIG.read_bytes())
    check(
        Pilot().identity == cfg["pilot"] and not cfg["training_authorized"] and cfg["phase6"] == "hold", "Pilot drift"
    )
    return cfg


def address(r):
    return Address(r["skill"], r["level"], r["index"], r["variant"])


def catalog(folder):
    manifest = verify_files(folder, spec()["workshop_sha256"])
    check(manifest["use"] == "review_only" and not manifest["legacy_replay"], "Wrong workshop")
    chosen = {}
    for r in lines(folder / "lineage.jsonl"):
        if r["split"] == "validation":
            continue
        a = address(r)
        check(r["split"] == "train" and a.world == r["world"] and a.family == r["family"], "Lineage mismatch")
        if a.variant == seed_for("packing", a.family) % 2:
            check(a.family not in chosen, "Repeated family")
            chosen[a.family] = r
    check(len(chosen) == 20000, "Incomplete workshop supply")
    return chosen


def replay(root):
    """Retime the verified packer's balanced prefix. No samples are appended or substituted."""
    cfg = spec()
    check(sha(root / "manifest.json") == cfg["corpus_sha256"], "Unexpected corpus")
    m = json.loads((root / "manifest.json").read_bytes())
    check(m["training"] is False and m["review"] == "candidate", "Expected held corpus")
    for k in ("schedule.jsonl", "replay/forward.json", "replay/schedule.json"):
        check(sha(root / k) == m["files"][k], "Changed input schedule")
    groups = json.loads((root / "replay/forward.json").read_bytes())
    original = json.loads((root / "replay/schedule.json").read_bytes())
    slots = [w for w in lines(root / "schedule.jsonl") if w["source"] == "replay"]
    check(len(slots) == 1953 and [w["id"] for w in slots] == [r["id"] for r in original], "Replay addresses")
    retained = {}
    counts = Counter()
    last = {}
    for i, w in enumerate(slots[::2]):
        row = original[i]
        n = w["id"]
        check(w["cursor"] == 2 * i and n >= 50 * (i + 1) and row["id"] <= n, "Rolling replay limit")
        indices = row["records"]
        check(indices and len(set(indices)) == len(indices), "Repeated group in window")
        records = [groups[k] for k in indices]
        check(records[0]["n"] >= 129 and sum(r["n"] for r in records) == row["used"] <= 1020, "Replay lengths")
        for k, r in zip(indices, records, strict=True):
            check(r["split"] == "train" and len(r["ids"]) == r["n"], "Reserved group")
            chain = r["chain"]
            if chain:
                start = (n - 1) * 1024
                check(start - last.get(chain, -1536) >= 1536, "Chain spacing")
                last[chain] = start + 1023
            counts[k] += 1
        retained[n] = dict(parent=row["id"], records=indices, used=row["used"])
    check(
        set(counts) == {i for i, g in enumerate(groups) if g["split"] == "train"}
        and max(counts.values()) - min(counts.values()) <= 1,
        "Unbalanced replay",
    )
    return retained, groups


@dataclass(frozen=True)
class Cursor:
    update: int = 0
    used: tuple = ()

    def record(self):
        return dict(update=self.update, used=self.used)


class Allocation:
    def __init__(self, root, workshop):
        self.cfg = spec()
        self.catalog = catalog(workshop)
        self.retained, self.groups = replay(root)
        self.pools = defaultdict(list)
        for k, r in self.catalog.items():
            self.pools[r["skill"], r["level"], bool(r["book_ids"])].append((r["token_count"], k))
        for pool in self.pools.values():
            pool.sort(reverse=True)
        self.slots = {w["id"]: w for w in lines(root / "schedule.jsonl")}
        self.fingerprint = digest(
            [
                PIN,
                self.retained,
                {k: r["world"] for k, r in self.catalog.items()},
                {
                    p.name: sha(p)
                    for p in sorted((ROOT / "curriculum5q").glob("*.py"))
                    if p.name in ("allocation.py", "delivery.py")
                },
            ]
        )

    def restore(self, snapshot, pin):
        check(digest([self.fingerprint, snapshot]) == pin, "Untrusted allocator cursor")
        c = Cursor(snapshot["update"], tuple(snapshot["used"]))
        check(
            type(c.update) is int
            and 0 <= c.update <= 3052
            and len(set(c.used)) == len(c.used)
            and all(f in self.catalog for f in c.used),
            "Invalid family history",
        )
        return c

    def choose(self, windows, slot, prior):
        # An extra observation must reinforce a delivered skill and level, without altering its lesson.
        anchors = {}
        for w in windows:
            if w["skill"] is not None:
                key = (w["skill"], w["difficulty"])
                check(key[0] in POOL[SOURCES.index(w["source"])] and key[1] in range(3), "Bad anchor")
                anchors.setdefault(key, w["id"])
        consumed = set(prior)
        usage = Counter((self.catalog[k]["skill"], self.catalog[k]["level"]) for k in prior)
        free = 1020
        chosen = []
        count = 3 if slot["memory"] else 4
        for pos in range(count):
            book = bool(slot["memory"] and pos == 0)
            candidates = []
            ideal = 400 if book else free // (count - pos)
            for key, anchor in anchors.items():
                available = self.pools[(*key, book)]
                best = None
                for size, k in available:
                    if k in consumed or size > free:
                        continue
                    item = (abs(ideal - size), -size, k)
                    if best is None or item < best:
                        best = item
                    if size <= ideal:
                        break
                if best is not None:
                    distance, negative, k = best
                    priority = int(pos == count - 1 and free + negative > 149)
                    candidates.append((priority, usage[key], distance, negative, k, anchor, key))
            if not candidates:
                check(pos > 0, "Exhausted matched training supply")
                break
            _, _, _, neg, k, anchor, key = min(candidates)
            chosen.append((k, anchor))
            consumed.add(k)
            usage[key] += 1
            free += neg
        return tuple(chosen)

    def route(self, plan, cursor):
        u = plan["update"]
        windows = plan["windows"]
        check(u == cursor.update + 1 and 1 <= u <= 3052 and len(windows) == 32, "Wrong update boundary")
        for i, w in enumerate(windows, 32 * (u - 1) + 1):
            check(
                w["id"] == i
                and all(
                    w[k] == self.slots[i][k]
                    for k in ("source", "cursor", "memory", "layout", "retrieval", "world", "masks", "register_at")
                ),
                "Slot drift",
            )
        replay_slots = [w for w in windows if w["source"] == "replay"]
        check(len(replay_slots) <= 1, "Replay density")
        extra = {}
        used = cursor.used
        if replay_slots:
            slot = replay_slots[0]
            if slot["cursor"] % 2:
                picks = self.choose(windows, slot, used)
                extra[slot["id"]] = picks
                used += tuple(k for k, _ in picks)
            else:
                check(slot["id"] in self.retained, "Missing replay mapping")
        return Cursor(u, used), extra
