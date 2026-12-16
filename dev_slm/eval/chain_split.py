"""Fixed decide/confirm split of the 53 held-out entailment chains for the 2M pairwise test.

Development and arm selection use only the decide chains. The confirm chains are scored once, at
the end. The split is made here, on the dev-slm side: entailment-lab builds its suite unchanged and
the evaluation keeps only the episodes of the chosen chains. Example shots come from the MET
warm-up teaching episodes, so a filtered run scores each kept episode exactly as a full run does.

Regenerate (only if entailment-lab's chains change, which voids earlier decide scores):
    python -m dev_slm.eval.chain_split --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

SPLIT_PATH = Path(__file__).with_name("chain_split_2m.json")
SALT = "dev-slm 2M pairwise test (issue 32)"
CHOICES = ("all", "decide", "confirm")


def make_split(chains: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """Within each frame, order chains by a salted hash and alternate decide, confirm, decide..."""
    by_frame: dict[str, list[str]] = defaultdict(list)
    for chain_id, frame in chains:
        by_frame[frame].append(chain_id)
    decide: list[str] = []
    confirm: list[str] = []
    for frame in sorted(by_frame):
        ordered = sorted(by_frame[frame], key=lambda c: hashlib.sha256(f"{SALT}:{c}".encode()).hexdigest())
        decide.extend(ordered[0::2])
        confirm.extend(ordered[1::2])
    return {"decide": sorted(decide), "confirm": sorted(confirm)}


def held_out_chains() -> list[tuple[str, str]]:
    """(chain_id, frame) for every chain the entailment rungs evaluate."""
    sys.dont_write_bytecode = True
    from entailment_lab.entailment.relations import ALL_RELATIONAL_CHAINS

    return [(c.chain_id, c.frame.value) for c in ALL_RELATIONAL_CHAINS if not c.is_met_warmup]


def load_split(path: Path = SPLIT_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf8"))
    decide, confirm = set(data["decide"]), set(data["confirm"])
    if not decide or not confirm or decide & confirm:
        raise ValueError("The chain split needs two non-empty, disjoint halves")
    return data


def split_sha256(path: Path = SPLIT_PATH) -> str:
    """Hash of the two chain lists, independent of line endings and formatting."""
    data = load_split(path)
    canonical = json.dumps({k: sorted(data[k]) for k in ("decide", "confirm")}, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def filter_suite(suite: Any, which: str, split: dict[str, Any] | None = None) -> Any:
    """Keep only the episodes of the chosen chains. `which="all"` returns the suite unchanged."""
    if which not in CHOICES:
        raise ValueError(f"Unknown chain set {which!r}; choose from {CHOICES}")
    if which == "all":
        return suite
    split = split if split is not None else load_split()
    present = {ep.chain_id for episodes in suite.eval_rungs.values() for ep in episodes}
    if present != set(split["decide"]) | set(split["confirm"]):
        raise ValueError("The suite's chains no longer match the committed split")
    keep = set(split[which])
    rungs = {rung: tuple(ep for ep in eps if ep.chain_id in keep) for rung, eps in suite.eval_rungs.items()}
    empty = [getattr(rung, "value", rung) for rung, eps in rungs.items() if not eps]
    if empty:
        raise ValueError(f"No {which} episodes in rungs {empty}")
    return replace(suite, eval_rungs=rungs)


def describe(chains: list[tuple[str, str]], split: dict[str, list[str]]) -> dict[str, Any]:
    frame = dict(chains)
    counts = {
        half: {f: sum(frame[c] == f for c in split[half]) for f in sorted(set(frame.values()))}
        for half in ("decide", "confirm")
    }
    return {
        "salt": SALT,
        "rule": "Within each frame, sort chain ids by sha256(salt:chain_id); alternate decide, confirm.",
        "counts_by_frame": counts,
        **split,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help=f"Write {SPLIT_PATH.name} from entailment-lab's chains")
    args = parser.parse_args(argv)
    chains = held_out_chains()
    data = describe(chains, make_split(chains))
    text = json.dumps(data, indent=2) + "\n"
    if args.write:
        SPLIT_PATH.write_text(text, encoding="utf8", newline="\n")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
