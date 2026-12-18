"""One text-only reference. It receives the same dated evidence and instructions as the reader."""

from dataclasses import dataclass

from benchmark_v2.reference import View, pairs, sections
from benchmark_v2.reference import reference as previous


@dataclass(frozen=True)
class Observation(View):
    month: str = "May"
    reality: str = ""
    lamps: tuple[str, ...] = ()

    @property
    def prompt(self):
        guide = ""
        if "contest" in self.fields:
            guide = "Matching tables keep the winner. Opposing tables exchange wins and losses."
        elif "witness" in self.fields:
            guide = "Each listener heard one of two reports and missed the other. Use only what they heard."
        elif "boarding" in self.fields:
            guide = "Each passenger boarded one of two services and refused the other."
        signal = ""
        if self.lamps:
            a, b = self.lamps
            signal = (
                f"Left light {a}. Right light {b}. If both lights match, give the usual answer. "
                "If they differ, give the other of the two possible results."
            )
        return "\n".join(
            s
            for s in (
                f"Use only {self.month} records from the requested publication. Answer with one word.",
                "With no relevant evidence say unknown. For incompatible accounts say conflict.",
                "For one missing fact say need and its section. Repeated accounts may agree.",
                guide,
                "Sections: " + ", ".join(self.fields) + ".",
                "Actual weather outside their reports: " + self.reality + "." if self.reality else "",
                signal,
                self.history,
                *self.local,
                self.question,
                "Reply:",
            )
            if s
        )


def positive(body):
    if " refused " in body or " missed " in body:
        a, b = pairs(body)
        a[-1], b[-1] = b[-1], a[-1]
        return ". ".join(" ".join(r) for r in (a, b)) + "."
    return body


def reference(view):
    clean = {}
    for heading, values in sections(view).items():
        if heading not in view.fields:
            continue
        for value in values:
            date, body = value.split(" ", 1)
            if date != view.month:
                continue
            body = body.removeprefix("Also ")
            if heading in clean and clean[heading] != body:
                return "conflict"
            clean[heading] = body
    title = view.question.split(".")[0]
    q = view.question.replace("Who corresponds to ", "Who plays the same role as ")
    records = tuple(f"{title} {h}. {positive(s)}" for h, s in clean.items())
    result = previous(View(q, view.fields, records))
    if view.lamps and view.lamps[0] != view.lamps[1]:
        if "contest" in clean:
            opts = [r[0] for r in pairs(clean["contest"])]
        elif "parallel" in clean:
            row = pairs(clean["parallel"])[0]
            opts = [row[0], row[-1]]
        else:
            key = "forecast" if "forecast" in clean else "arrival"
            opts = [r[-1] for r in pairs(clean[key])]
        return next(x for x in opts if x != result)
    return result
