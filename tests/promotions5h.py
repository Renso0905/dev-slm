"""Shared public reads for independent hypothetical controllers. No model or optimizer."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from diagnostic5d import cell

from dev_slm.data.corpus import sha
from dev_slm.eval.generalization import protocol
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import DEPS, RETENTION_N, REVIEWS, SKILLS, apply_review, initial, seed, selected, ticket


def check(args):
    index, i, d = args
    tok = DevelopmentalTokenizer.load(index / "index/tokenizer.json")
    controls = cell(tok, 64, i, d)
    # Counterfactual states start at the target level with prerequisites satisfied.
    states = {}
    checks = {}
    for name in controls:
        if name in ("shortcut", "first", "last", "frequent", "abstain"):
            continue
        state = initial()
        for dep in DEPS[i]:
            state["skills"][dep]["difficulty"] = 1
        state["skills"][i].update(difficulty=d, capped=d == 2)
        states[name] = state
        checks[name] = []
    if len(states) > 1:
        for u in REVIEWS:
            group = None
            for name, state in states.items():
                state["update"] = u
                t = ticket(state, "fixture")
                results = {}
                if i in selected(u):
                    if group is None:
                        group = cell(tok, 64, i, d, address=seed(t["seed"], i, "fresh"))
                    a, b = group[name]["names"], group[name]["wording"]
                    r = dict(families=64, names=a, wording=b, difficulty=d)
                    # Only the two fresh passes are under test. Use a synthetic perfect retention baseline.
                    if state["skills"][i]["passes"]:
                        r["baseline"] = [RETENTION_N, RETENTION_N]
                    results[SKILLS[i]] = r
                apply_review(state, dict(**t, results=results, retention={}), "fixture")
                if results:
                    checks[name].append([u, a, b, state["skills"][i]["reason"]])
            if len(checks["evidence"]) == 2:
                break
        for name, rows in checks.items():
            good = name == "evidence"
            assert all(a == b == [64 * good, 64] for _, a, b, _ in rows), (i, d, name, rows)
            assert rows[-1][-1] in (("advance_one_level", "maintenance") if good else ("prerequisite_practice",))
    else:
        checks = {}
    key = f"{SKILLS[i]}/{d}"
    print(key, len(checks), flush=True)
    return key, controls, {key + "/" + k: v for k, v in checks.items()}


def inputs(index):
    return dict(
        tokenizer=sha(index / "index/tokenizer.json"),
        protocol=protocol(),
        audit=sha(__file__),
        reader=sha(Path(__file__).with_name("diagnostic5d.py")),
    )


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    cache = out / "scheduled_controls.json"
    if not cache.exists():
        pins = inputs(root)
        controls, checks = {}, {}
        with ProcessPoolExecutor(3) as pool:
            for k, v, h in pool.map(check, [(root, i, d) for d in range(3) for i in range(13)]):
                controls[k] = v
                checks.update(h)
        assert inputs(root) == pins
        cache.write_text(json.dumps(dict(inputs=pins, controls=controls, checks=checks), indent=2))
    if (root / "manifest.json").exists():
        data = json.loads(cache.read_bytes())
        release = sha(root / "manifest.json")
        assert inputs(root) == data["inputs"]
        assert data["inputs"]["protocol"] == json.loads((root / "audit/confirmation-final.json").read_bytes())
        assert (
            data["inputs"]["tokenizer"]
            == json.loads((root / "manifest.json").read_bytes())["files"]["index/tokenizer.json"]
        )
        for file, field in (("controls", "controls"), ("promotions", "checks")):
            (out / (file + ".json")).write_text(json.dumps(dict(release=release, **{field: data[field]}), indent=2))
        print(len(data["checks"]))
