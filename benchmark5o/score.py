"""Keep the 320 original-format responses separate from the public intervention pairs."""

import json
import math
from collections import Counter
from dataclasses import asdict

from benchmark_v2.record import digest, history
from benchmark_v2.score import cost, mark, results, summarize
from challenge5n.probes import require

from .access import inspect
from .forms import CORE, SIX, choices, panel, turns, worlds
from .language import reference
from .reader import read
from .record import identity, read_prefix


def evaluate(marks):
    turns = panel()
    require(
        len(marks) == len(turns) == 404 and {m.trial.key for m in marks} == {t.key for t in turns},
        "Incomplete or duplicate scores",
    )
    core = [m for m in marks if (m.trial.access, m.trial.variant) in CORE]
    by = {m.trial.key: m for m in marks}
    extra = {}
    for m in marks:
        if (m.trial.access, m.trial.variant) not in CORE:
            extra.setdefault(m.trial.variant, []).append(m)
    pairs = Counter()
    for w in worlds():

        def correct(v):
            return by[f"{w.number:02}/fixed_library/{v}"].qualified

        for x, y in (
            ("conflict", "agreement"),
            ("conflict", "duplicate"),
            ("missing", "search"),
            ("missing", "harmless"),
        ):
            pairs[x + "_" + y] += int(correct(x) and correct(y))
        pairs["all_information_checks"] += int(
            all(
                correct(k)
                for k in (
                    "conflict",
                    "agreement",
                    "duplicate",
                    "search",
                    "missing",
                    "harmless",
                    "restored",
                    "scope",
                    "no_source",
                    "decoy",
                )
            )
        )
        pairs["signal_pair_and_anchor"] += int(all(correct(k) for k in ("search", "signal_a", "signal_b")))
        if w.op == "perspective":
            pairs["heard_vs_actual"] += int(all(correct(k) for k in ("search", "fact", "reality")))
    return dict(
        core=results(core),
        added={k: summarize(group) for k, group in extra.items()},
        matched_correct=pairs,
        grounded_core_by_exposure={
            "related_role_practice": summarize([m for m in core if m.trial.world.op == "role_analogy"]),
            "other_structure_unverified": summarize([m for m in core if m.trial.world.op != "role_analogy"]),
        },
        combined_rule_probes=summarize(extra["signal_a"] + extra["signal_b"]),
        independently_unfamiliar=None,
    )


def verify(folder, mode, pin, tok):
    done = json.loads((folder / "complete.json").read_bytes())
    meta = identity(mode, "cpu" if mode == "reference" else "cuda")
    rows = read_prefix(folder, meta, pin)
    require(
        len(rows) == done["count"] == 404 and done["log"] == pin and done["unchanged"] and done["steps"] == 0,
        "Bad completion",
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
            "Wrong evidence",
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
        require(
            read(d.view.prompt, d.view.records) == t.expected and d.supported is not False, "Reproduction disagreement"
        )
        if mode == "reference":
            require(r["raw"] == reference(d.view) and r["status"] == "ok", "Wrong reference")
        if mode == "initial" and t.variant in SIX:
            rank = r["ranked"]
            require(rank in (*choices(t.world), "tie") if r["status"] == "ok" else rank is None, "Invalid ranking")
            ranks["attempted"] += 1
            ranks["correct"] += int(rank == t.expected)
            ranks["ties"] += int(rank == "tie")
            ranks[t.access + "_correct"] += int(rank == t.expected)
        else:
            require(r["ranked"] is None, "Unscheduled ranking")
        marks.append(mark(t, r["raw"], d.supported, r["status"]))
        entries.append((t, d))
    scored = evaluate(marks)
    if mode == "reference":
        require(all(m.qualified for m in marks), "Broken control")
    return (
        dict(
            identity=meta,
            completion=done,
            cost=cost(rows),
            scores=scored,
            ranked=ranks or None,
            empty_text=sum(r["raw"] == "" for r in rows),
            max_prompt=max(d.prompt_ids for t, d in entries),
            max_source=max(d.tokens for t, d in entries),
            max_searches=max(d.calls for t, d in entries),
        ),
        entries,
        rows,
        marks,
    )


def review(entries, rows, marks):
    lines = [
        "# 5O public review",
        "",
        "Zero training steps. Ranking is separate from free-response credit.",
        "Each situation has 20 core turns, seven additional probes and an extra reality change for perspective.",
        "The lamp probes test a combination of rules. No independent novelty claim is attached.",
        "",
    ]
    for w in worlds():
        lines.extend([f"## {w.number + 1}. {w.title} · {w.op.replace('_', ' ')} · {w.surface} · {w.depth} links", ""])
        batch = [(t, d, r, m) for (t, d), r, m in zip(entries, rows, marks, strict=True) if t.world.number == w.number]
        batch.sort(
            key=lambda item: (turns(w) + (("fixed_library", "signal_c"), ("fixed_library", "signal_d"))).index(
                (item[0].access, item[0].variant)
            )
        )
        lines.extend(["| Block | Access | Edit | Target | Reply | Credit | Ranked |", "|---|---|---|---|---|---|---|"])
        for t, d, r, m in batch:
            raw = json.dumps(r["raw"]).replace("|", r"\|").replace(chr(96), r"\u0060")
            block = "core" if (t.access, t.variant) in CORE else "probe"
            lines.append(
                f"| {block} | {t.access} | {t.variant} | {t.expected} | `{raw}` | "
                f"{int(m.qualified)} | {r['ranked'] or '—'} |"
            )
        lines.extend(["", "<details><summary>All visible prompts and evidence</summary>", ""])
        for t, d, _, _ in batch:
            lines.extend([f"**{t.access} · {t.variant}**", "", "```text", d.view.prompt, *d.view.records, "```", ""])
        lines.extend(["</details>", ""])
    return "\n".join(lines)


def balanced(entries, marks):
    """Primary signal outcome uses the whole truth table plus the unchanged anchor."""
    require(len(entries) == len(marks) == 436, "Incomplete signal crossing")
    by = {}
    for (t, d), m in zip(entries, marks, strict=True):
        require(t == m.trial and t.key not in by, "Duplicate or misaligned score")
        by[t.key] = (t, d, m)
    signals = []
    info = Counter()
    for w in worlds():

        def item(v):
            return by[f"{w.number:02}/fixed_library/{v}"]

        base, src, anchor = item("search")
        quartet = [item("signal_" + k) for k in "abcd"]
        require(
            {d.view.lamps for _, d, _ in quartet} == {("Sun", "Red"), ("Red", "Sun"), ("Sun", "Sun"), ("Red", "Red")},
            "Incomplete truth table",
        )
        require(len({d.prompt_ids for _, d, _ in quartet}) == 1, "Light length cue")
        for i, (t, d, m) in enumerate(quartet):
            require(
                d.packed_sha256 == src.packed_sha256
                and d.view.question == src.view.question
                and d.visible == src.visible
                and d.supported,
                "Changing evidence",
            )
            left, right = d.view.lamps
            require((left == right) == (base.expected == t.expected), "Wrong combination")
            branch = choices(w).index(t.expected)
            info["left_only_hits"] += int(branch == int(left == "Red"))
            info["right_only_hits"] += int(branch == int(right == "Red"))
            if i < 2:
                info["original_left_only_hits"] += int(branch == int(left == "Red"))
            signals.append(m)
        info["quartets_correct"] += int(all(m.qualified for _, _, m in quartet))
        info["quartets_and_anchor"] += int(anchor.qualified and all(m.qualified for _, _, m in quartet))
    require(info["left_only_hits"] == info["right_only_hits"] == 32, "Answer imbalance")
    return dict(
        info,
        signal_trials=summarize(signals),
        original_signal_trials=32,
        all_trials=len(marks),
        correct=sum(m.correct for m in marks),
        empty_or_invalid=sum(m.answer in ("timeout", "invalid") for m in marks),
    )
