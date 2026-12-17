"""Public, development-only operational and joint primary controls."""

import json
import sys
from collections import Counter
from pathlib import Path

from diagnostic5d import Control

from dev_slm.data.corpus import sha
from dev_slm.data.worlds import DOMAINS, WorldGenerator
from dev_slm.eval.generalization import trial
from dev_slm.eval.transfer_metrics import summarize
from dev_slm.eval.world_probes import probes
from dev_slm.tokenizer import DevelopmentalTokenizer


class WithoutQuestion(Control):
    def respond(self, prompt, manager, read):
        # No access to the question, options, world, solver or scoring key.
        rows = [h.record.text.rstrip(".").split() for h in read.hits]
        trait = next(r[2] for r in rows if r[0] == "Use")
        kind = next(r[1] for r in rows if r[0] == "A" and r[-1] == trait)
        return next(r[0] for r in rows if r[1:3] == ["is", "a"] and r[3] == kind), []


def compare(index):
    gen = WorldGenerator(1701, "development")
    tok = DevelopmentalTokenizer.load(index / "index/tokenizer.json")
    result = {"release": sha(index / "manifest.json")}
    for name, cls in (("reference", Control), ("omitted", WithoutQuestion)):
        reader = cls(tok, False)
        rows = []
        counts = Counter()
        for d, domain in enumerate(DOMAINS["development"]):
            for j in range(128):
                for p in probes(gen, d, j, diagnostics=False):
                    r, _ = trial(reader, p, calls=4, rank=False)
                    assert r["support_at_decision"]
                    assert bool(r["search_calls"]) == (p.family == "primary")
                    counts["supported"] += 1
                    counts[p.family + "_actions"] += r["correct"]
                    rows.append(dict(r, domain=domain.noun, world=j))
            print(name, domain.noun, counts, flush=True)
        summary = summarize(rows)
        for key, field in (("normal", "operational_complete"), ("fixed", "goal_complete")):
            counts[key] = round(512 * summary[field]["rate"])
        counts["joint"] = round(512 * summary["macro_complete"])
        assert counts["normal"] == 512 and counts["joint"] == counts["fixed"] == 512 * (name == "reference")
        assert summary["development_criteria"]["primary"] == (name == "reference")
        assert summary["joint_decisions"] == 6144 and not max(summary["shortcut_complete"].values())
        result[name] = dict(
            counts,
            domains=summary["domain_complete"],
            ci=summary["complete_ci95"],
            shortcuts=summary["shortcut_complete"],
            metric=summary["metric_version"],
        )
    return result


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(compare(Path(sys.argv[1])), indent=2))
