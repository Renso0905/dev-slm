"""Recompute the public 5O audit and compare it with the unchanged 5N baseline."""

import argparse
import json
from pathlib import Path

from benchmark_v2.access import tokenizer
from benchmark_v2.record import ROOT, sha
from challenge5n.probes import precision, require

from . import audit, factorial, failure, isolation, score

BASELINE = "cc66d8741ba01596ac8249bd5b8f7479611905e8eeee2f3d5419a91db704ab24"


def read(path):
    return json.loads(path.read_bytes())


def scans(root):
    for name in ("screen", "matches", "possible"):
        require(read(root / "full1" / (name + ".json")) == read(root / "full2" / (name + ".json")), "Scan mismatch")
    screen = read(root / "full1/screen.json")
    require(sum(v["units"] for v in screen["counts"].values()) == 360575, "Wrong training candidate inventory")
    require(sum(v["ids"] for v in screen["counts"].values()) == 111204185, "Incomplete tokens")
    known = screen["structures"]
    require(
        known["5j_worlds_train"]["consistent_loan_roles"] == 129
        and known["5j_index_train"]["explicit_equality_gate"] >= 1,
        "Known exposure missed",
    )
    require(screen["flags"] == 0 and not read(root / "full1/matches.json"), "Investigate new exposure")
    return dict(
        screen,
        possible_texts=sum(len(rows) for rows in read(root / "full1/possible.json").values()),
        independent_novelty_clearance=False,
    )


def run(root, tok_path, ref_pin, initial_pin, extra_pin):
    previous = ROOT / "reports/unified_2m_phase5n.json"
    require(
        sha(previous) == BASELINE and BASELINE in (root / "baseline.log").read_text(),
        "Reproduce the 5N challenge first",
    )
    old = read(previous)
    for name, pin in old["code"].items():
        require(sha(ROOT / "challenge5n" / name) == pin, "Historical audit changed")
    tok = tokenizer(tok_path)
    ref, observations, _, _ = score.verify(root / "reference", "reference", ref_pin, tok)
    initial, entries, rows, marks = score.verify(root / "initial", "initial", initial_pin, tok)
    require(ref["identity"]["assignment"] == initial["identity"]["assignment"], "Mixed panels")
    for (t, a), (s, b) in zip(observations, entries, strict=True):
        require(
            t == s
            and (
                a == b
                if t.variant != "restored"
                else (a.visible, a.view.local, a.view.records) == (b.visible, b.view.local, b.view.records)
            ),
            "Mismatched evidence",
        )
    challenge = audit.verify(entries, tok)
    access = isolation.run(tok)
    exposure = scans(root)
    require(
        challenge["metadata_matched_pairs"] == 64
        and challenge["header_only_pair_pass"] == 0
        and challenge["position_pass_wording"] == challenge["position_pass_role_cross"] == 0
        and all(c["fixed_library"] == c["supplied"] == 0 for c in challenge["shortcuts"].values()),
        "A challenge control completed a required set",
    )
    require(
        challenge["opposite_completions"] == 480
        and challenge["orientation_checks"] == 1152
        and challenge["perspective_triples"] == 4
        and challenge["ignoring_signal_pair_pass"] == 0,
        "Incomplete challenge",
    )
    supplement, additional = factorial.verify(root, tok, extra_pin)
    all_entries = entries + supplement
    all_rows = rows + additional["rows"]
    all_marks = marks + [
        score.mark(t, r["raw"], d.supported, r["status"])
        for (t, d), r in zip(supplement, additional["rows"], strict=True)
    ]
    initial["complete_design"] = score.balanced(all_entries, all_marks)
    ref_marks = [score.mark(t, score.reference(d.view), d.supported) for t, d in observations + supplement]
    ref["complete_design"] = score.balanced(observations + supplement, ref_marks)
    require(ref["complete_design"]["correct"] == 436, "Supplement control failed")
    initial["all_timing"] = score.cost(all_rows)
    initial["supplement"] = {k: v for k, v in additional.items() if k != "rows"}
    review = score.review(all_entries, all_rows, all_marks)
    files = [
        "factorial.json",
        "reference/complete.json",
        "initial/complete.json",
        "full1/possible.json",
        "full1/screen.json",
        "full1/matches.json",
    ]
    report = dict(
        version="5o-public-v3",
        phase6="hold",
        optimizer_steps=0,
        confirmation=False,
        independent_reviewer=False,
        training_authorized=False,
        release_authority=False,
        disposition="public_checks_reproduced_independent_review_pending",
        previous_commit="e0eb45c7c41fecb4f39221f82a7fb35e4e863eda",
        baseline_sha256=BASELINE,
        implementation_sha256={f.name: sha(f) for f in sorted((ROOT / "benchmark5o").glob("*.py"))},
        supporting_sha256={k: sha(root / k) for k in files},
        baseline=dict(
            position=old["public_text"]["by_access"]["fixed_library"]["position_shortcut_all_six"],
            heading=old["public_text"]["interventions"]["headers_only_correct"],
            order=old["access"]["counts"]["equal_row_count_topic_vs_neutral"],
            phrases=old["exposure"]["flags"],
        ),
        public_families=16,
        core_turns=320,
        additional_turns=116,
        interpretation="Use complete_design for all four light assignments. The first 404 captures are diagnostic.",
        trained_behavior=None,
        claims=dict(
            related_role_mapping="planned prior practice",
            other_core="unverified",
            signals="combination with a previously described equality operation",
            novel_reasoning=None,
            autonomous_search=None,
        ),
        reference=ref,
        initial=initial,
        challenge=challenge,
        access=access,
        exposure=exposure,
        failure_controls=failure.mutations(),
        recovery=failure.recovery(root, tok_path),
        precision=precision(),
    )
    return report, review


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("reference_pin")
    p.add_argument("initial_pin")
    p.add_argument("extra_pin")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report, review = run(a.root, a.tokenizer, a.reference_pin, a.initial_pin, a.extra_pin)
    data = json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    for name, content in (("audit.json", data), ("review.md", review)):
        f = a.root / "results" / name
        if a.write:
            with f.open("xb") as stream:
                stream.write(content.encode())
        require(f.read_bytes() == content.encode(), "Recomputed output differs")
        print(name, sha(f))
