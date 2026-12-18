"""Count active and passive role-alignment frames without releasing any training examples."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .exposure import INDEX, WORKSHOP, read
from .probes import require

LOAN = re.compile(r"\b([a-z]+) (lent|borrowed) (?:the|a) [a-z]+ (?:to|from) ([a-z]+)\.")
QUERY = re.compile(r"\bthe same role as ([a-z]+) went to ([a-z]+)\b")


def compare(text):
    """Require two related statements with identifiable subject and object roles and a correct mapped conclusion."""
    out = Counter()
    for m in QUERY.finditer(text):
        out["role_statements"] += 1
        loans = LOAN.findall(text[max(0, m.start() - 230) : m.start()])[-2:]
        if len(loans) != 2:
            continue
        a, b = [(s, o) if v == "lent" else (o, s) for s, v, o in loans]
        if m[1] in a and m[2] == b[a.index(m[1])]:
            out["consistent_loan_roles"] += 1
            out["opposite_voices"] += int(loans[0][1] != loans[1][1])
    return out


def investigate(screen_dir, j, workshop):
    alerts = json.loads((screen_dir / "flags.json").read_bytes())
    expected = {entry["sha256"] for entry in alerts.get("5j_worlds_train", [])}
    seen = set()
    counters = {}
    for root, pin in ((j, INDEX), (workshop, WORKSHOP)):
        files = json.loads(read(root / "manifest.json", pin))["files"]
        names = [f"worlds/{i}.jsonl" for i in range(6)] if pin == INDEX else ["train.jsonl", "validation.jsonl"]
        for path in names:
            for row in map(json.loads, read(root / path, files[path]).splitlines()):
                bucket = "5j_" + row["split"] if pin == INDEX else "5l_" + path[:-6]
                c = counters.setdefault(bucket, Counter())
                text = row["text"]
                s = text.lower()
                if "same role as" not in s:
                    continue
                c["texts_with_phrase"] += 1
                found = compare(s)
                c.update(found)
                h = sha256(text.encode()).hexdigest()
                if h in expected:
                    require("the same role as ben" in s and "second loan" in s, "Unexpected excerpt match")
                    c["verified_phrase_flags"] += 1
                    c["flagged_texts_with_loan_structure"] += int(found["consistent_loan_roles"] > 0)
                    seen.add(h)
    require(seen == expected, "Unresolved flags")
    return dict(
        counts=counters, verified_unique_texts=len(seen), remaining_flags=sum(map(len, alerts.values())) - len(seen)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("screen_dir", "j", "workshop"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    result = investigate(**vars(args))
    print(result)
    with (args.screen_dir / "structure.json").open("x") as f:
        json.dump(result, f, sort_keys=True)
