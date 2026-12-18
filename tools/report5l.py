"""Reconcile the technical review packet for a separately pinned 5L catalog."""

import argparse
import json
from collections import Counter
from pathlib import Path

from dev_slm.data.development_sources import sha
from tools.check5l import verify_files
from tools.cross5l import PARENT
from tools.experience5l.catalog import ROOT


def reconcile(root, proof, pin):
    manifest = verify_files(root, pin)
    reports = {k: json.loads((proof / f"{k}.json").read_bytes()) for k in ("physical", "budget", "cross")}
    if any(r["manifest"] != pin for r in reports.values()):
        raise ValueError("Mixed evidence")
    summary = manifest["summary"]
    physical = reports["physical"]["physical"]
    cross = reports["cross"]
    rollout = reports["physical"]["controller"]
    estimate = reports["budget"]
    totals = summary["splits"]["train"]
    if (
        manifest["legacy_replay"] is not False
        or manifest["use"] != "review_only"
        or summary["cross_split_flags"]
        or cross["cross_flags"]
        or cross["prior"] != PARENT
        or cross["vs_current_and_prior"]["train_lesson"] != totals["rows"]
        or cross["vs_current_and_prior"]["train_book"] != summary["unique_book_texts"]
        or cross["vs_new"]["reserved_lesson"] != summary["splits"]["validation"]["rows"]
        or reports["physical"]["updates"] != 0
        or rollout["cells"] != 39
        or physical["locations"] != physical["visible_decoys"]
        or physical["locations"] != totals["books"]
        or any(totals[k] != physical[k] for k in ("head1", "head2", "head3", "head4", "rows"))
        or len(estimate["cells"]) != 39
        or estimate["schedule_emitted"] is not False
    ):
        raise ValueError("Review counts disagree")
    for k in ("lookup", "follow", "revision"):
        if summary["scenes"][k] != physical[k] or not 0 < physical[k + "_first"] < physical[k]:
            raise ValueError("Missing location contrast")
    sources = {"train": Counter(), "validation": Counter()}
    layouts = Counter()
    templates = set()
    with (root / "lineage.jsonl").open(encoding="utf8") as stream:
        for raw in stream:
            row = json.loads(raw)
            if row["variant"] == 0:
                sources[row["split"]][row["source"]] += 1
            if row["split"] == "train":
                layouts[row["layout"]] += 1
                templates.add(row["template"])
    if any(49 * sources["validation"][k] < n for k, n in sources["train"].items()):
        raise ValueError("Insufficient source reservation")
    if "Manifest " + pin not in (proof / "verify.log").read_text():
        raise ValueError("Missing repeat build")
    tests = (proof / "regression.log").read_text().strip().splitlines()[-1]
    if "passed" not in tests or "failed" in tests:
        raise ValueError("Missing CPU test results")
    return dict(
        issue=46,
        phase6="hold",
        training_authorized=False,
        optimizer_steps=0,
        mode="offline generator audit",
        version=manifest["schema"],
        specification=manifest["design"],
        manifest=pin,
        generator_files={k: v for k, v in manifest["code"].items() if k.startswith("tools/")},
        audit_files={p.name: sha(p) for p in sorted((ROOT / "tools").glob("*5l.py"))},
        evidence={
            k: sha(proof / k) for k in ("cross.json", "budget.json", "physical.json", "verify.log", "regression.log")
        },
        repeated_build=True,
        cpu_tests=tests.split(" in ")[0],
        catalog=summary,
        families_by_source=sources,
        train_layouts=layouts,
        training_template_ids=len(templates),
        **reports,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("proof", type=Path)
    p.add_argument("--manifest", required=True)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = reconcile(args.root, args.proof, args.manifest)
    out = ROOT / "reports/unified_2m_phase5l.json"
    if args.write:
        out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", newline="\n")
    elif json.loads(out.read_bytes()) != result:
        raise ValueError("Stale handoff")
    print("Reconciled", args.manifest, result["cpu_tests"])
