"""Verify both public logs and score only complete 16 by 20 panels."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .access import inspect, tokenizer
from .audit import require, verify_panel
from .controls import edition, shortcuts
from .forms import SIX, TURNS, Trial, choices, panel, worlds
from .record import ROOT, digest, history, identity, read_prefix, sha
from .reference import parse, reference

FIXED = "fixed_library"
SUPPLIED = "supplied"
NEGATIVE = ("no_source", "scope", "decoy", "conflict")


@dataclass(frozen=True)
class Mark:
    trial: Trial
    answer: str
    correct: bool
    supported: bool | None

    @property
    def qualified(self):
        return self.correct and self.supported is not False


def mark(t, raw, support, status="ok"):
    require(status in ("ok", "timeout") and isinstance(raw, str), "Invalid response status")
    value = parse(raw) if status == "ok" else "timeout"
    # Validate response type and vocabulary without rewarding a correct substring.
    lexicon = {word.casefold() for word in t.world.names}
    lexicon.update(("unknown", "conflict", *("need " + h for h in t.world.fields)))
    if status == "ok" and value not in lexicon:
        value = "invalid"
    return Mark(t, value, value == t.expected.casefold(), support)


def summarize(marks):
    applicable = [m for m in marks if m.supported is not None]
    return dict(
        attempted=len(marks),
        valid=sum(m.answer not in ("invalid", "timeout") for m in marks),
        correct=sum(m.correct for m in marks),
        supported=sum(m.supported for m in applicable) if applicable else None,
        correct_with_support=sum(m.qualified for m in applicable) if applicable else None,
    )


def group(marks, attr):
    groups = defaultdict(list)
    for m in marks:
        groups[str(getattr(m.trial.world, attr))].append(m)
    return {k: summary_for_group(v) for k, v in groups.items()}


def summary_for_group(marks):
    families = {m.trial.world.number for m in marks}
    six = [m for m in marks if m.trial.access == FIXED and m.trial.variant in SIX]
    return dict(
        **summarize(marks),
        families=len(families),
        primary=sum(all(m.qualified for m in six if m.trial.world.number == i) for i in families),
    )


def results(marks):
    require(
        len(marks) == 320 and {m.trial.key for m in marks} == {t.key for t in panel()}, "Missing or duplicate trial"
    )
    conditions = defaultdict(list)
    by = {}
    for m in marks:
        t = m.trial
        conditions[t.access + "/" + t.variant].append(m)
        by[t.world.number, t.access, t.variant] = m
    matrix = dict(both=0, search_only=0, supplied_only=0, neither=0)
    pairs = Counter()
    counts = Counter()
    for w in worlds():
        passed = []
        for a in (FIXED, SUPPLIED):
            six = [by[w.number, a, v] for v in SIX]
            counts[a + "_raw"] += all(m.correct for m in six)
            passed.append(all(m.qualified for m in six))
            counts[a + "_supported"] += passed[-1]
            for m in six[1:]:
                pairs[a + "/" + m.trial.variant] += six[0].qualified and m.qualified
        matrix[("neither", "supplied_only", "search_only", "both")[2 * passed[0] + passed[1]]] += 1
        counts["all_twenty"] += all(by[w.number, a, v].qualified for a, v in TURNS)
        counts["repair_both"] += all(by[w.number, FIXED, v].qualified for v in ("missing", "restored"))
    answerable = [m for m in marks if m.trial.variant not in (*NEGATIVE, "missing")]
    withhold = [m for m in marks if m.trial.variant in NEGATIVE]
    return dict(
        families=16,
        primary=counts[FIXED + "_supported"],
        completions=dict(counts),
        paired_sixes=matrix,
        base_plus_edit=dict(pairs),
        overall=summarize(marks),
        conditions={c: summarize(v) for c, v in conditions.items()},
        strata={attr: group(marks, attr) for attr in ("domain", "op", "depth", "surface")},
        appropriate_withholding=sum(m.qualified for m in withhold),
        withholding_trials=len(withhold),
        false_abstentions=sum(m.answer in ("unknown", "conflict") or m.answer.startswith("need ") for m in answerable),
        answerable=len(answerable),
        invalid=sum(m.answer == "invalid" for m in marks),
        timeouts=sum(m.answer == "timeout" for m in marks),
    )


def controls(entries):
    archive = {}
    for t, d in entries:
        if t.variant == "search" and t.access == FIXED:
            archive.update(edition(d.view))
    outputs = defaultdict(list)
    for t, d in entries:
        for name, raw in shortcuts(d.view, d.prompt_ids, archive).items():
            outputs[name].append(mark(t, raw, d.supported))
    scores = {}
    for name, marks in outputs.items():
        s = results(marks)
        scores[name] = dict(
            raw_sixes=s["completions"][FIXED + "_raw"],
            supplied_sixes=s["completions"][SUPPLIED + "_raw"],
            correct=s["overall"]["correct"],
            per_16={k: v["correct"] for k, v in s["conditions"].items()},
        )
    return scores


def cost(rows):
    latency = sorted(r["seconds"] for r in rows)
    weights = [w for r in rows for w in r["route_weights"]]
    extra = sum(r["diagnostic_seconds"] for r in rows)
    return dict(
        median_seconds=statistics.median(latency),
        p95_seconds=latency[math.ceil(0.95 * len(rows)) - 1],
        response_seconds=sum(latency),
        ranking_stage_seconds=extra,
        measured_hours=(sum(latency) + extra) / 3600,
        calls=sum(r["calls"] for r in rows),
        prompt_ids=sum(r["ids"] for r in rows),
        distinct_source_positions_within_turn=sum(r["pool"] for r in rows),
        repeated_positions_within_turn=0,
        route_observations=len(weights),
        mean_route_weights=[statistics.mean(col) for col in zip(*weights, strict=True)] if weights else None,
    )


def verify_log(folder, mode, pin, tok):
    done = json.loads((folder / "complete.json").read_bytes())
    meta = identity(mode, json.loads((folder / "identity.json").read_bytes())["device"])
    rows = read_prefix(folder, meta, pin)
    require(
        len(rows) == done["count"] == 320 and done["log"] == pin and done["steps"] == 0 and done["unchanged"],
        "Incomplete or inconsistent run",
    )
    entries = []
    marks = []
    ranks = Counter()
    for i, (r, t) in enumerate(zip(rows, panel(), strict=True)):
        d = inspect(t, tok, history(t, rows[i - 1] if i else None))
        require(
            r["delivery"] == digest(asdict(d))
            and r["visible"] == list(d.visible)
            and (r["ids"], r["calls"], r["pool"]) == (d.prompt_ids, d.calls, d.tokens),
            "Delivery mismatch",
        )
        require(all(math.isfinite(x) and x >= 0 for x in (r["seconds"], r["diagnostic_seconds"])), "Invalid time")
        require(
            len(r["route_weights"]) <= 16
            and all(
                len(w) == 3 and all(math.isfinite(x) and 0 <= x <= 1 for x in w) and abs(sum(w) - 1) < 1e-4
                for w in r["route_weights"]
            ),
            "Malformed router trace",
        )
        if mode == "reference":
            require(r["raw"] == reference(d.view) and r["status"] == "ok", "Reference log mismatch")
        if mode == "initial" and t.variant in SIX:
            rank = r["ranked"]
            if r["status"] == "ok":
                require(rank in (*choices(t.world), "tie"), "Incorrect diagnostic type")
            else:
                require(rank is None, "Unexpected diagnostic")
            ranks["attempted"] += 1
            ranks["ties"] += rank == "tie"
            ranks["correct"] += rank == t.expected
            ranks[t.access + "_correct"] += rank == t.expected
        else:
            require(r["ranked"] is None, "Unscheduled ranking")
        entries.append((t, d))
        marks.append(mark(t, r["raw"], d.supported, r["status"]))
    audit = verify_panel(entries, tok)
    score = results(marks)
    score["empty_decoded_text"] = sum(r["raw"] == "" and r["status"] == "ok" for r in rows)
    return (
        dict(identity=meta, completion=done, audit=audit, cost=cost(rows), free=score, diagnostic=dict(ranks) or None),
        entries,
        rows,
        marks,
    )


def review(entries, rows, marks):
    lines = [
        "# Benchmark V2 public rehearsal",
        "",
        "Unified 2M at zero training steps. All situations are retired from future independent tests.",
        "The script answered every turn correctly. The last column is a separate ranking diagnostic.",
        "Empty quotes mean no text. Support is inapplicable for empty or irrelevant sources.",
        "",
    ]
    for w in worlds():
        lines.extend(
            [
                f"## {w.number + 1}. {w.domain.title()} · {w.op.replace('_', ' ')} · {w.depth} links · {w.surface}",
                "",
            ]
        )
        group = [(t, d, r, m) for (t, d), r, m in zip(entries, rows, marks, strict=True) if t.world.number == w.number]
        group.sort(key=lambda item: TURNS.index((item[0].access, item[0].variant)))
        base = group[0][1].view
        lines.extend(
            [
                f"**{base.question}**",
                "",
                *["- " + s for s in base.records],
                "",
                "| Access | Condition | Expected | Free reply | Parsed | Supported | Credit | Ranked |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for t, d, r, m in group:
            raw = json.dumps(r["raw"]).replace("|", r"\|").replace(chr(96), r"\u0060")
            support = {True: "yes", False: "no", None: "n/a"}[m.supported]
            lines.append(
                f"| {t.access} | {t.variant} | {t.expected} | `{raw}` | {m.answer} | {support} | "
                f"{int(m.qualified)} | {r['ranked'] or '—'} |"
            )
        lines.extend(["", "<details><summary>Inspect all displayed prompts and evidence</summary>", ""])
        for t, d, _, _ in group:
            lines.extend([f"**{t.access} · {t.variant}**", "", "```text", d.view.prompt, *d.view.records, "```", ""])
        lines.extend(["</details>", ""])
    return "\n".join(lines)


def aggregate(tok, root, reference_pin, initial_pin):
    ref, observations, _, _ = verify_log(root / "reference", "reference", reference_pin, tok)
    require(ref["free"]["completions"]["all_twenty"] == 16, "Reference failed")
    initial, entries, rows, marks = verify_log(root / "initial", "initial", initial_pin, tok)
    checks = controls(observations)
    contract = json.loads((ROOT / "configs/phase5m_blueprint.json").read_bytes())
    require(set(checks) == set(contract["analysis"]["shortcuts"]), "Shortcut coverage mismatch")
    best = max(s["raw_sixes"] for s in checks.values())
    source = {f.name: sha(f) for f in sorted((ROOT / "benchmark_v2").glob("*.py"))}
    report = dict(
        schema="phase5m-public-rehearsal-2",
        phase6="hold",
        training_authorized=False,
        confirmation=False,
        optimizer_steps=0,
        public_only=True,
        invalid_run=False,
        selection="fixed zero-step Unified 2M, no training exposure",
        search="fixed_library",
        situations=16,
        scored_responses_per_engine=320,
        source_sha256=source,
        profile=contract["profile"] | {"domain_names_public": True},
        policy="Public examples retired from training and confirmation. No development feedback.",
        independent_transfer_estimate=None,
        confidence_interval=None,
        pass_gate=None,
        reason="One public example per cell. Setting and operation coincide.",
        initial=initial,
        reference=ref,
        shortcuts=checks,
        strongest_raw_sixes=best,
        raw_gap_families=initial["free"]["completions"]["fixed_library_raw"] - best,
    )
    return report, review(entries, rows, marks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--initial-sha256", required=True)
    p.add_argument("--write", action="store_true", help="Publish new local files. Default verifies existing outputs.")
    args = p.parse_args()
    report, detail = aggregate(tokenizer(args.tokenizer), args.root, args.reference_sha256, args.initial_sha256)
    summary = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    for name, text in (("summary.json", summary), ("review.md", detail)):
        path = args.root / name
        if args.write:
            with path.open("xb") as file:
                file.write(text.encode())
        require(path.read_bytes() == text.encode(), "Aggregate mismatch")
    print("Verified", sha(args.root / "summary.json"))
    for k in ("reference", "initial"):
        print(k, report[k]["free"]["overall"], report[k]["free"]["completions"], report[k]["diagnostic"])
    print("Strongest shortcut", report["strongest_raw_sixes"])
