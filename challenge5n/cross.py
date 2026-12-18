"""Public wording and ordering stress cases only. No new assignments, learner or held-out split."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import product

from .probes import OPERATIONS, require
from .reader import answer, one, pages, voice


@dataclass(frozen=True)
class Theme:
    title: str
    entrance: str
    connection: str
    exit: str
    heard: str
    source: str
    news: str
    teacher: str
    student: str
    game: str


THEMES = (
    Theme(
        "Camp", "joins", "walks via", "stops at", "read only", "cites", "forecasts", "coached", "trained under", "race"
    ),
    Theme(
        "Museum", "enters", "connects to", "leads to", "saw only", "repeats", "reports", "guided", "followed", "quiz"
    ),
    Theme(
        "Theatre",
        "takes",
        "feeds into",
        "opens onto",
        "heard only",
        "quotes",
        "announces",
        "directed",
        "acted for",
        "audition",
    ),
    Theme(
        "Fair",
        "rides",
        "passes through",
        "finishes at",
        "received only",
        "relays",
        "predicts",
        "trained",
        "studied under",
        "draw",
    ),
)


def render(page, theme, flip, reverse):
    """Rename the publication and rewrite relations while preserving their endpoint assignments."""
    p = page
    if flip and "parallel" in page.headings:
        p = p.change("parallel", voice(one(page.facts()["parallel"])))
    # Operate on predicates only. Entities, foils and graph membership are immutable.
    replacements = {
        "boards": theme.entrance,
        "continues to": theme.connection,
        "ends at": theme.exit,
        "heard only": theme.heard,
        "quotes": theme.source,
        "predicts": theme.news,
        "taught": theme.teacher,
        "learned from": theme.student,
        "wins at": "wins the " + theme.game + " at",
        "loses at": "loses the " + theme.game + " at",
    }

    def edit(line):
        if line.startswith(page.title + " "):
            line = theme.title + line[len(page.title) :]
        for a, b in replacements.items():
            line = line.replace(" " + a + " ", " " + b + " ")
        return line

    lines = tuple(map(edit, p.lines))
    return replace(p, title=theme.title, lines=lines[::-1] if reverse else lines)


def cross(markdown):
    """Stress both independent display orders and both voices, preserving each original answer."""
    inputs = list(pages(markdown))
    require(len(inputs) == 320, "Missing public cases")
    cells = Counter()
    by_voice = Counter()
    for i in range(16):
        op = OPERATIONS[i // 4]
        group = inputs[i * 20 : i * 20 + 6]
        expected = list(map(answer, group))
        for theme, reverse in product(THEMES, (False, True)):
            for flip in (False, True) if op == "role_analogy" else (False,):
                variant = [render(p, theme, flip, reverse) for p in group]
                require(list(map(answer, variant)) == expected, "Rendered relation changed truth")
                cells[theme.title + "/" + op] += 1
                if op == "role_analogy":
                    k = "same_voice" if flip else "opposed_voice"
                    by_voice[k + "_groups"] += 1
                    by_voice[k + "_position_pass"] += int([answer(p, position=True) for p in variant] == expected)
    require(len(cells) == 16, "Incomplete crossing")
    return dict(public_mutations=sum(cells.values()) * 6, six_turn_groups=dict(cells), analogy=dict(by_voice))
