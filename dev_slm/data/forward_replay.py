"""Forward-only replay from local, externally pinned word-prediction units. Never imports a suite."""

import hashlib
import json
from collections import Counter

from dev_slm.data.development_sources import FILTER, chains, normalize
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS
from dev_slm.train.development import Pilot, digest

ORIGIN = "a7dd79e2bf09bd1ab5987b7a672fb8886d88b904"
LEGACY = "f44001bd8cc77864957099cb3196e5df1fde630b652f23d9c2be66a319c737e6"
SUITES = {"vp", "sort", "lrffc", "intraverbal", "reading", "entailment"}
# Original unit IDs, independent of the ordering of groups in the file.
EXCLUDED = frozenset(
    i for start, end in ((0, 6), (24, 36), (56, 68), (88, 100), (116, 136), (160, 180)) for i in range(start, end)
)
QUARANTINED_GROUPS = "10ac4c5813c33a22b3fd1309430a55c4a0c4f66c69aa79d637eb6dd539083f89"
INPUT_SCHEMA = "forward-units-v1"


def text_hash(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def allowed_edges():
    edges = {}
    for spec in HELD_OUT_CHAIN_SPECS:
        relation = {
            "coordination": "means the same as",
            "opposition": "is the opposite of",
            "comparative": "is faster than" if spec.chain_id.startswith("speed_") else "is bigger than",
            "hierarchical": "contains",
            "temporal": "comes before",
        }[spec.frame]
        for a, b in zip(spec.nodes, spec.nodes[1:]):
            edges[f"{a} {relation} {b} ."] = spec.chain_id
    return edges


EDGES = allowed_edges()


def check_text(suite, chain, text):
    if suite not in SUITES or not FILTER.is_safe_document(text):
        raise ValueError("Unsafe replay")
    if suite == "entailment":
        if not chain or EDGES.get(text) != chain:
            raise ValueError("Expected a single directed adjacent edge")
    elif chain is not None or chains(text) or any(edge in normalize(text) for edge in EDGES):
        raise ValueError("Embedded replay chain")


def filtered(path, tok):
    """Only these exact legacy groups can be considered, never as evidence of provenance."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LEGACY:
        raise ValueError("Wrong replay ancestor")
    keep = []
    excluded = set()
    for row in json.loads(raw):
        if row["suite"] == "entailment" and EXCLUDED.intersection(row["original"]):
            excluded.update(row["original"])
            continue
        check_text(row["suite"], row["chain"], row["text"])
        keep.append(row)
    if excluded != EXCLUDED:
        raise ValueError("Incomplete quarantine")
    validate_groups(keep, tok)
    return keep


def validate_groups(rows, tok):
    seen = set()
    unique = set()
    owners = {}
    total = Counter()
    reserved = Counter()
    for row in rows:
        suite, chain, text = row["suite"], row["chain"], row["text"]
        check_text(suite, chain, text)
        ids = tok.encode(text)
        family = row["family"]
        split = row["split"]
        origin = row["original"]
        if (
            not origin
            or not family
            or split not in ("train", "validation")
            or owners.setdefault(family, split) != split
            or chain
            and (len(origin) != 1 or chain != family)
            or row["sha256"] != text_hash(text)
            or ids != row["ids"]
            or len(ids) != row["n"]
            or not ids
            or tok.encode(tok.decode(ids)) != ids
            or any(i < 16 and i != 11 or i >= 8192 for i in ids)
            or normalize(text) in unique
        ):
            raise ValueError("Invalid replay content or split")
        unique.add(normalize(text))
        for number in origin:
            key = suite, number
            if type(number) is not int or number < 0 or key in seen or suite == "entailment" and number in EXCLUDED:
                raise ValueError("Duplicated or quarantined unit")
            seen.add(key)
        total[suite] += 1
        if split == "validation":
            reserved[suite] += 1
    if set(total) != SUITES or any(50 * reserved[s] < n for s, n in total.items()):
        raise ValueError("Insufficient family reservation")
    return seen


def verify_units(rows, tok, raw, pin):
    if not pin or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Independent unit inventory digest required")
    data = json.loads(raw)
    if (
        data.get("schema") != INPUT_SCHEMA
        or data.get("revision") != ORIGIN
        or data.get("field") != "word_prediction_corpus"
    ):
        raise ValueError("Wrong source revision or field")
    expected = validate_groups(rows, tok)
    units = {}
    for v in data["units"]:
        key = v["suite"], v["id"]
        if key in units or type(v["id"]) is not int or key not in expected:
            raise ValueError("Unexpected or duplicate original unit")
        text = v["text"]
        check_text(v["suite"], v["chain"], text)
        if (
            not text.strip()
            or v["use"] != "forward_only"
            or text_hash(text) != v["sha256"]
            or len(tok.encode(text)) != v["n"]
        ):
            raise ValueError("Unverified unit")
        units[key] = v
    if set(units) != expected:
        raise ValueError("Incomplete source inventory")
    for r in rows:
        group = [units[r["suite"], i] for i in r["original"]]
        if (
            any(v[k] != r[k] for v in group for k in ("chain", "family", "split"))
            or " ".join(v["text"].strip() for v in group) != r["text"]
        ):
            raise ValueError("Unapproved grouping or split")


def pack(rows, slots):
    """Balance use per record and break ties by relative suite token cost."""
    if len(slots) != Pilot().sources["replay"] or slots != sorted(set(slots)):
        raise ValueError("Unexpected replay slots")
    pool = {i: (r["n"], r["suite"], r["chain"]) for i, r in enumerate(rows) if r["split"] == "train"}
    supply = Counter()
    usage = Counter()
    cost = Counter()
    last = {}
    plan = []
    for n, s, _ in pool.values():
        supply[s] += n
    for z, w in enumerate(slots, 1):
        if w < 50 * z or w > 97664:
            raise ValueError("Rolling replay cap")
        selected = []
        left = 1020
        pos = (w - 1) * 1024
        while left >= 1:
            item = min(
                (
                    (usage[i], cost[s] / supply[s], -n, i)
                    for i, (n, s, c) in pool.items()
                    if n <= left
                    and (selected or n >= 129)
                    and i not in selected
                    and (not c or pos - last.get(c, -1536) >= 1536)
                ),
                default=None,
            )
            if item is None:
                break
            i = item[-1]
            n, s, c = pool[i]
            if c:
                last[c] = pos + 1023
            selected.append(i)
            usage[i] += 1
            cost[s] += n
            left -= n
        if not selected or left >= 210:
            raise ValueError("Replay shortfall")
        plan.append(dict(id=w, records=selected, used=1020 - left))
    if set(usage) != set(pool) or max(usage.values()) - min(usage.values()) > 1:
        raise ValueError("Unbalanced replay")
    report = dict(
        eligible=len(pool),
        reserved=len(rows) - len(pool),
        unique_tokens=supply,
        tokens=cost,
        exposures={str(i): n for i, n in usage.items()},
        range=[min(usage.values()), max(usage.values())],
        commit=ORIGIN,
        groups=digest(rows),
        schedule=digest(plan),
    )
    return plan, report


def replay_slots(root):
    with (root / "schedule.jsonl").open(encoding="utf8") as stream:
        return [w["id"] for w in map(json.loads, stream) if w["source"] == "replay"]


def build_replay(old, root, tok, inventory, pin):
    rows = filtered(old / "replay/forward.json", tok)
    raw = inventory.read_bytes()
    verify_units(rows, tok, raw, pin)
    plan, report = pack(rows, replay_slots(root))
    folder = root / "replay"
    folder.mkdir()
    (folder / "units.json").write_bytes(raw)
    for name, value in (("forward", rows), ("schedule", plan), ("exposure", report)):
        (folder / f"{name}.json").write_text(json.dumps(value, sort_keys=True), encoding="utf8")


def verify_replay(root, tok, pin):
    folder = root / "replay"
    rows = json.loads((folder / "forward.json").read_bytes())
    if digest(rows) != QUARANTINED_GROUPS:
        raise ValueError("Group identity differs from the quarantine plan")
    verify_units(rows, tok, (folder / "units.json").read_bytes(), pin)
    plan, report = pack(rows, replay_slots(root))
    if plan != json.loads((folder / "schedule.json").read_bytes()) or report != json.loads(
        (folder / "exposure.json").read_bytes()
    ):
        raise ValueError("Replay exposure or schedule drift")
    return report
