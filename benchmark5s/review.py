"""Write a local human review from a verified public run, including actual delivered records."""

import argparse
import json
from pathlib import Path

from benchmark5o.reader import read
from benchmark_v2.access import tokenizer
from benchmark_v2.record import history
from challenge5n.probes import require

from .capture import identity, prefix, signature
from .final import contract, execute
from .linked import LinkedLibrary
from .panel import assignment, prompt, show
from .score import adjudicate, scores


def render(root, tok, pin):
    contract()
    rows = prefix(root / "initial", identity("initial"), pin)
    marks = []
    groups = {}
    for i, ((t, lights), r) in enumerate(zip(assignment(), rows, strict=True)):
        with LinkedLibrary(tok, prompt(t)) as manager:
            d, selection = show(t, lights, tok, manager, history(t, rows[i - 1] if i else None))
            require(all(r[k] == v for k, v in signature(d, selection).items()), "Evidence mismatch")
            m = adjudicate(t, r["raw"], r["status"], d.supported)
            marks.append(m)
            groups.setdefault(t.world.number, []).append((t, d, r, m))
    result = scores(marks)
    lines = [
        "# Benchmark V2 · Phase 5S public review",
        "",
        "Public development cases only. All replies came from the frozen zero-step checkpoint.",
        "The expected answer is shown for interpretation. Ranking does not count toward free-response credit.",
        "",
        f"Supported sets **{result['core']['primary']} / 16** · Free answers **{result['free']['correct']} / 436**",
    ]
    for i, group in sorted(groups.items()):
        group.sort(key=lambda x: x[2]["key"])
        world = group[0][0].world
        lines.extend(
            [
                "",
                f"## {i + 1}. {world.title} · {world.op.replace('_', ' ')} · {world.depth} links",
                "",
                "| Access | Condition | Expected | Free response | Credit | Ranked | Calls | Source IDs |",
                "| --- | --- | --- | --- | ---: | --- | ---: | ---: |",
            ]
        )
        details = []
        for t, d, r, m in group:
            raw = json.dumps(r["raw"]).replace("|", "&#124;").replace(chr(96), "&#96;")
            lines.append(
                f"| {t.access} | {t.variant} | {t.expected} | `{raw}` | {int(m.qualified)} | "
                f"{r['ranked'] or '—'} | {d.calls} | {d.tokens} |"
            )
            details.extend(["", f"**{t.access} · {t.variant}**", "", "```text", d.view.prompt, *d.view.records, "```"])
        lines.extend(["", "<details><summary>Show questions and packed records</summary>", *details, "", "</details>"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("pin")
    args = p.parse_args()
    tok = tokenizer(args.tokenizer)
    script, _ = execute(tok, read)
    require(script["qualified"] == 436, "Text-only interface drift")
    text = render(args.root, tok, args.pin)
    with (args.root / "review.md").open("x", encoding="utf8") as out:
        out.write(text)
    print("Verified text-only callback and rendered 436 public turns")
