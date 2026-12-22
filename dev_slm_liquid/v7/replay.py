"""Recompute the H/I joint threshold directly from the pinned complete-group masks."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

DIGESTS = {
    "h": "2f114b6d5b0c53fc2082fa846869e98d5522d2550ba0d7ee80049fc9065133bd",
    "i": "df27addfa7731780b4521d0306f3d9c93a5269c14fc0cc350a3cd3d0e7b6c4b1",
}


def vote(panels, prefix):
    def count(row, policy):
        return int(row[prefix + policy]["mask"], 16).bit_count()

    def worst(panel, policy):
        return min(count(panel[k], policy) for k in ("411", "141", "114"))

    ordered = [(worst(v, "rows"), worst(v, "starts")) for v in panels.values()]
    before, after = map(min, zip(*ordered, strict=True))
    ok = after >= before + 5 and all(b >= a + 5 for a, b in ordered)
    balanced = all(count(v["222"], "starts") >= count(v["222"], "rows") - 2 for v in panels.values())
    return ok and balanced, before, after


def replay(root, study):
    data = (root / f"bi_liquid_v69{study}.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[study]:
        raise ValueError("Archive digest mismatch")
    votes = []
    mins = []
    for trajectory in json.loads(data)["records"].values():
        ok = True
        for age in ("2208", "2304"):
            for prefix in ("", "fixed_"):
                passed, a, b = vote(trajectory[age], prefix)
                ok &= passed
                if not prefix:
                    mins.append((a, b))
        votes.append(ok)
    return dict(study=study, passed=sum(votes), total=len(votes), minima=list(map(mean, zip(*mins, strict=True))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for key in DIGESTS:
        print(replay(args.archive, key))
