"""Resolve exact local review evidence without constructing a launch identity."""

import hashlib
import json
from pathlib import Path

from challenge5n.probes import require
from dev_slm.train.development import digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase5p_review.json"
SUBMISSION = "0a5d0a8e0f9c35d01ee547a7f76099700724c986a846acded163240b2a65fc93"
DETAIL = "a6855c7a07ebb4e7712930165890c1f6c3469207379c65d1ac06b1a9df089bdd"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pinned(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Changed input {path.name}")
    return json.loads(raw)


def check_files(root, table):
    root = root.resolve()
    require(bool(table), "Empty inventory")
    for name, expected in table.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file() and sha(path) == expected, f"Changed review file {name}")
    return len(table)


def check_boundary(spec):
    require(spec["schema"] == "unified-2m-5p-protocol-review.1" and spec["issue"] == 46, "Unknown protocol")
    require(
        spec["phase6"] == "hold"
        and spec["proposal_only"] is True
        and spec["training_authorized"] is False
        and spec["private_generation"] is False
        and spec["release_identity"] is None
        and spec["analysis"]["training_gate"] is False
        and spec["controller_feedback"] is False
        and spec["public_reuse"] is False
        and spec["role"] == "research_supplement"
        and spec["plan"]["approved_gpu_hours"] is None,
        "Not a held technical review",
    )


def incident(h, record, release):
    manifests = []
    for key, folder in (("preliminary_manifest", "corpus_5h"), ("final_manifest", "corpus_5h_final")):
        manifests.append(pinned(h / folder / "manifest.json", record[key]))
    a, b = manifests
    require(a["files"].keys() == b["files"].keys() and len(b["files"]) == 57, "Incident coverage drift")
    different = sorted(k for k in b["files"] if a["files"][k] != b["files"][k])
    require(
        different == record["changed_files"] == ["audit/confirmation-final.json"]
        and release["parent"] == record["final_manifest"]
        and record["review_granted"] is False,
        "Incident drift",
    )
    inherited = [k for k, d in release["files"].items() if b["files"].get(k) == d]
    return dict(
        preliminary=record["preliminary_manifest"],
        rebuilt=record["final_manifest"],
        changed=different,
        identical_manifest_entries=57 - len(different),
        identical_5j_entries=len(inherited),
        evidence="comparison of manifest digests",
        disposition="independent decision pending",
    )


def verify(root, j, lab, h, ck, tok):
    spec = read(CONFIG)
    check_boundary(spec)
    pins = spec["pins"]
    require(len(pins) == 10 and pins.get("reports/unified_2m_phase5o.json") == SUBMISSION, "Missing pins")
    check_files(ROOT, pins)

    def report(k):
        name = f"reports/unified_2m_phase5{k}.json"
        return pinned(ROOT / name, pins[name])

    i, r, k, w, o = map(report, ("i_source_review", "j", "k", "l", "o"))
    m = pinned(j / "manifest.json", r["pins"]["manifest"])
    workshop = pinned(lab / "manifest.json", w["manifest"])
    require(
        m["schema"] == "unified-corpus-v11-review"
        and m["training"] is False
        and m["review"] == "candidate"
        and r["authorized"] is False
        and r["review_only"] is True
        and r["optimizer_steps"] == 0,
        "Wrong review schema",
    )
    require(
        workshop["phase6"] == "hold"
        and workshop["training_authorized"] is False
        and workshop["use"] == "review_only"
        and not w["budget"]["schedule_emitted"],
        "Workshop boundary",
    )
    require(
        not o["training_authorized"]
        and not o["release_authority"]
        and o["optimizer_steps"] == 0
        and not o["confirmation"]
        and o["trained_behavior"] is None,
        "Unexpected 5O state",
    )
    proof = j.parent / "proof"
    decision = pinned(proof / "decision.json", r["evidence_sha256"])
    require(
        decision["reports"] == r["evidence_files"] and decision["updates"] == 0 and decision["pins"] == r["pins"],
        "Evidence chain mismatch",
    )
    code = {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / "dev_slm").rglob("*.py")}
    require(
        code == m["implementation"]
        and digest(code) == k["pins"]["package"]
        and k["pins"]["baseline"] == pins["reports/unified_2m_phase5j.json"]
        and k["manifest"] == r["pins"]["manifest"]
        and m["config_file"] == pins["configs/unified_2m_pilot.json"]
        and m["config"] == k["pins"]["pilot"]
        and k["pins"]["spec"] == workshop["design"] == digest(read(ROOT / "configs/phase5k.json")),
        "Package drift",
    )
    counts = dict(
        package=len(code),
        candidate=check_files(j, m["files"]),
        reports=check_files(proof, decision["reports"]),
        workshop=check_files(lab, workshop["files"]),
        workshop_code=check_files(ROOT, workshop["code"]),
        workshop_reports=check_files(lab.parent / "evidence_5l", w["evidence"]),
    )
    require(
        workshop["tokenizer"] == sha(tok) == m["files"]["index/tokenizer.json"] == o["initial"]["identity"]["tokenizer"]
        and sha(ck) == o["initial"]["identity"]["checkpoint"],
        "Wrong model or tokenizer",
    )
    require(
        r["inventory"] == m["inventory"] == m["files"]["replay/units.json"]
        and m["protocol"] == r["pins"]["protocol"] == m["files"]["audit/confirmation-final.json"],
        "Wrong inventory or plan",
    )
    request = read(proof / "unit_request.json")
    units = read(j / "replay/units.json")
    require(
        units["training_authorized"] is False
        and units["schema"] == "forward-review-only-v1"
        and request["candidate_inventory"] == m["inventory"]
        and request["revision"] == units["revision"]
        and request["units"] == [{k: v for k, v in row.items() if k != "text"} for row in units["units"]],
        "Request drift",
    )
    require(len(request["units"]) == len({(row["suite"], row["id"]) for row in request["units"]}) == 1049, "Duplicates")
    for name in ("packing", "monitor", "accounting"):
        require(read(root / f"source/{name}.json") == read(proof / f"{name}.json"), "Replay materialization drift")
    require(
        read(root / "source/monitor.json")["reference"] == m["monitor"] == r["validation"]["reference"], "Monitor drift"
    )
    require(
        workshop["design"] in (root / "capabilities.log").read_text()
        and w["manifest"] in (root / "workshop.log").read_text(),
        "Incomplete regeneration",
    )
    readiness = read(proof / "readiness/readiness.json")
    require(
        readiness["verdict"] == r["verdict"] == decision["verdict"] and readiness["real_optimizer_steps"] == 0,
        "Readiness mismatch",
    )
    evidence = root / "replay"
    require(
        sha(evidence / "results/audit.json") == SUBMISSION
        and sha(evidence / "results/review.md") == DETAIL
        and (root / "replay.log").read_text().splitlines()[-2:] == ["audit.json " + SUBMISSION, "review.md " + DETAIL],
        "Missing or different public replay",
    )
    check_files(evidence, o["supporting_sha256"])
    check_files(ROOT / "benchmark5o", o["implementation_sha256"])
    require(
        o["initial"]["complete_design"]["all_trials"] == o["reference"]["complete_design"]["correct"] == 436
        and o["challenge"]["header_only_pair_pass"] == 0
        and o["access"]["foreign_content_order_differences"] == 0
        and all(v["fixed_library"] == v["supplied"] == 0 for v in o["challenge"]["shortcuts"].values()),
        "Public challenge regression",
    )
    return dict(
        checked=counts,
        review_pins=r["pins"],
        decision=r["evidence_sha256"],
        inventory=r["inventory"],
        request=r["evidence_files"]["unit_request.json"],
        workshop=w["manifest"],
        checkpoint=sha(ck),
        tokenizer=sha(tok),
        replay_counts=r["replay"]["units"],
        monitor=m["monitor"],
        readiness=readiness["verdict"],
        provider_rows=r["provider_documents"],
        incident=incident(h, i["incident"], m),
        historical_authority=False,
        training_integration=False,
        workshop_schedule=w["budget"]["schedule_emitted"],
        public_review_sha256=DETAIL,
    )
