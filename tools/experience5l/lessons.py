"""Observable workshop activities. No evaluation imports, answer keys or derived link labels."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Scene:
    people: tuple[str, ...]
    objects: tuple[str, ...]
    colors: tuple[str, ...]
    marks: tuple[str, ...]
    site: str
    level: int
    flip: int
    style: int

    def say(self, story, log, letter):
        return (story, log, letter)[self.style]


def labels(s, r, skill):
    a, b, c, _ = s.people
    x, y, *_ = s.colors
    p, q, *_ = s.objects
    first, second = (a, b)[:: 1 - 2 * s.flip]
    if skill == "symbols":
        alphabet = "bfgk"
        stem = " ".join(r.choices(alphabet, k=4 * s.level + r.randrange(4)))
        codes = [(stem + " " + letter).strip() for letter in r.sample(alphabet, 2)]
        return [
            s.say(
                f"{c} had to mark two {s.site} cases for the return trip.",
                f"At the {s.site} stand, {c} cut two strips of tape for the cases.",
                f"We needed fresh labels for the two cases by the {s.site} display.",
            ),
            f'The slip on the {x} case read "{codes[0]}". The {y} case had "{codes[1]}" on it.',
            f"{first} took the {x} case to the table. {second} brought the {y} one.",
            f"A corner of the paper on the {p} had come loose. {c} set it aside and brought out a pencil.",
            s.say(
                f'{first} copied "{codes[0]}" onto the handle of the {x} case.',
                f'On the handle of the {x} case, {first} wrote "{codes[0]}".',
                f'I watched {first} put "{codes[0]}" on the {x} handle.',
            ),
            f'{second} used the other strip and wrote "{codes[1]}". Both strips went under clear tape.',
        ]
    if skill == "discrimination":
        kind = r.choice(["case", "folder", "basket", "tray"])
        return [
            s.say(
                f"Two people at the {s.site} table needed a {kind} for their tools.",
                f"{c} set out a pair of matching containers at the {s.site} stand.",
                f"During our {s.site} session I watched {c} sort out a mix of equipment.",
            ),
            f"{a} put a {p} in a {kind} with a {x} stripe. {b} put another {p} in one with a {y} stripe.",
            f"The two had the same shape. Looking from the side, {c} could barely see the marks.",
            *([f"A plain {kind} lay beside a {q}. Nobody had claimed that one."] if s.level else []),
            f"{first} asked for a wide strap. {second} preferred a narrow one.",
            s.say(
                f"{c} fastened a wide strap to the {kind} that {first} brought over.",
                f"When {first} came back, {c} fitted the wide strap to the waiting {kind}.",
                f"I saw {first} try the {kind} on with the wide strap.",
            ),
            (
                f"{a} and {b} exchanged their striped {kind}s and walked to the next table."
                if s.level == 2
                else f"{c} used the narrow strap for the other {kind}."
            ),
        ]
    u, v = s.marks[:2]
    return [
        s.say(
            f"The {s.site} club was making up names for the parts of a model.",
            f"At the {s.site} workshop, {c} handed out two blank name cards.",
            f"At our {s.site} meeting, we tried a new way of labeling the model.",
        ),
        f'{first} called the {x} {p} "{u}". {second} chose "{v}" for the {y} {q}.',
        f"{c} put both cards face down. Each person drew a sketch of a part on the back of a card.",
        *([f"A note for the visitors used {s.marks[2]} as another name for {u}."] if s.level else []),
        (
            f"At the next meeting {first} crossed out {u} and replaced it with {s.marks[3]} on the {x} part."
            if s.level == 2
            else f"{first} made a second copy of the card for the {x} part."
        ),
        s.say(
            f'{second} pointed at the {y} {q} and said, "Please pass me the {v}."',
            f'When {second} needed the {y} part, the request was simply, "The {v}, please."',
            f"I heard {second} use the new name {v} while pointing to the {y} part.",
        ),
        f"{c} passed it over, then pinned the sketches to the display.",
    ]


def measured(s, r):
    a, b, c, _ = s.people
    x, y, *_ = s.colors
    p, q, *_ = s.objects
    unit = r.choice(["steps", "marks", "squares"])
    lo, mid, hi = sorted(r.sample(range(4, 60), 3))
    m, n = (hi, lo)[:: 1 - 2 * s.flip]
    other = "paces" if s.level == 2 and r.randrange(2) else unit
    return [
        s.say(
            f"{c} laid out two routes for taking the {s.site} exhibit across the yard.",
            f"The {s.site} crew drew two paths from the worktable to the gate.",
            f"Our {s.site} group tried different ways of getting from the bench to the exit.",
        ),
        f"{a} marked one path with {x} chalk. {b} used {y} chalk for the other one.",
        f"Both paths began at the {p} and ended beside the {q}.",
        f"{a} measured the {x} route and recorded {m} {unit}.",
        *([f"A winding track through the middle measured {mid} {unit}."] if s.level else []),
        f"Along the {y} path, {b} counted {n} {other}.",
        (
            f"{c} put the two different units in separate columns and asked for a shared scale."
            if other != unit
            else f"{c} drew a line of {m} squares for the first entry "
            f"and one of {n} for the second. Each square stood for one unit."
        ),
    ]


def relation(s, r, skill):
    a, b, c, d = s.people
    x, y, *_ = s.colors
    p, q, *_ = s.objects
    u, v, w, z = s.marks
    if skill == "arbitrary":
        heavy, light = (x, y)[:: 1 - 2 * s.flip]
        m, n = sorted(r.sample(range(3, 40), 2))
        return [
            s.say(
                f"{a} brought a scale and a pair of bags to the {s.site} club.",
                f"The {s.site} team held a contest at the weighing table.",
                f"At our {s.site} meeting we tried a game with two weighted bags.",
            ),
            f"The {heavy} bag weighed {n} units and the {light} one weighed {m}.",
            f"{b} drew the rule for the first round. The heavier bag would get a ribbon.",
            f"The judge tied a ribbon to the {heavy} bag and returned both bags to {c}.",
            *(
                [f"A {u} card meant to use the heavier bag. A {v} card meant to use the lighter one."]
                if s.level
                else []
            ),
            (
                f"For the final round {d} exchanged the meanings of {u} and {v} and covered the old signs."
                if s.level == 2
                else "On the next turn the judge announced a prize for the lighter bag."
            ),
            f"{a} untied the ribbon and set it down beside the {p}.",
        ]
    if skill == "inverse":
        left, right = (a, b)[:: 1 - 2 * s.flip]
        frame = r.choice(("line", "rank", "place")[: s.level + 1])
        link = {
            "line": f"{left} arrived ahead of {right} at the desk.",
            "rank": f"{left} ranked above {right} in the final round.",
            "place": f"Facing the stage, {left} stood to the left of {right}.",
        }[frame]
        example = {
            "line": f"{c} signed in first. {d} followed {c}.",
            "rank": f"{d} occupied third place. {c} had taken second place.",
            "place": f"Facing the stage, {c} stood to the right of {d}.",
        }[frame]
        return [
            s.say(
                f"The {s.site} exhibition had two groups of visitors. {a} and {b} were in one group.",
                f"At the {s.site} show, one team included {a} and {b}.",
                f"For our {s.site} event we gave {a} and {b} badges of the same color.",
            ),
            f"The other group included {c} and {d}. Each group kept its own record.",
            f"A volunteer wrote on a {x} card about the first group. {link}",
            f"The {y} card came from the second group. {example}",
            f"{c} had brought a {p} and a {q} to the display. Both went onto the table.",
            f"When the groups met for lunch, {a} collected the cards without combining the lists.",
        ]
    # Only adjacent observations. Never render the inferred endpoint or the reverse link.
    tags = [u, v, w, z][: 3 + int(s.level > 0)]
    if s.flip:
        tags[0], tags[1] = tags[1], tags[0]
    mode = r.choice(["time", "space", "rank", "different"])
    predicate = {
        "time": "arrived ahead of",
        "space": "stood to the left of",
        "rank": "ranked above",
        "different": "had a different pattern from",
    }[mode]
    edges = list(zip(tags, tags[1:]))
    if s.level == 2:
        case = r.choice(["fork", "missing", "full"])
        if case == "fork":
            edges[1] = edges[1][::-1]
        if case == "missing":
            edges.pop(1)
    r.shuffle(edges)
    return [
        s.say(
            f"A team showed several {s.site} models under the names {', '.join(tags)}.",
            f"At the {s.site} show the models on display carried these labels: {', '.join(tags)}.",
            f"For our {s.site} exhibition we named the models {', '.join(tags)}.",
        ),
        f"{a} handed a separate card to each witness. Everyone faced the same stage and watched the same round.",
        *[
            f"On card {j}, {who} wrote that {src} {predicate} {dst}."
            for j, ((src, dst), who) in enumerate(zip(edges, s.people), 1)
        ],
        f"{d} collected the loose cards and clipped them together. "
        f"A blank space on the {x} form was left for any missing report.",
    ]


def signals(s, r, skill):
    a, b, c, d = s.people
    x, y, *_ = s.colors
    u, v, w, z = s.marks
    on, off = (x, y)[:: 1 - 2 * s.flip]
    goal = r.choice(["raise a flag", "start a fan", "move a pointer"])
    if skill == "function":
        return [
            s.say(
                f"{a} built a two-button game for the {s.site} club.",
                f"The {s.site} stand offered a game with two buttons at each station.",
                f"We tried the two-button game at the {s.site} fair.",
            ),
            f"At each station the buttons were {x} and {y}. Only one button would {goal}.",
            "The notice said that paired stations use the same color. A reversed station uses the other color.",
            f"{v} was paired with {u}. {w} was reversed relative to {v}.",
            f"At {u}, {b} pressed {off}. Nothing happened. A press on {on} made the device {goal}.",
            *([f"{c} covered the name of another station. No connection to {z} was listed."] if s.level else []),
            (
                f"{d} rewired {u}. This time a press on {off} made the device {goal}."
                if s.level == 2
                else f"{d} closed the other stations until the next round."
            ),
        ]
    wanted = ("raise the flag", "lower the flag")[s.flip]
    return [
        s.say(
            f"{c} set up a practice panel at the {s.site} workshop.",
            f"The {s.site} team prepared a flag signal for the next group.",
            f"We used a flag at the {s.site} stand to signal across the yard.",
        ),
        f"The panel had a {x} lever and a {y} lever. During a test, {a} pulled the {x} one and the flag rose.",
        f"{b} pulled the {y} lever. The flag came down.",
        *([f"The crew changed places. {a} handed the panel to {d}."] if s.level else []),
        *([f"A new switch exchanged the jobs of the {x} and {y} levers."] if s.level == 2 else []),
        f'From the gate {c} called, "Please {wanted} when the group arrives."',
        f"{d} repeated the instruction over the radio. A gust of wind blew the {s.objects[0]} off the bench.",
    ]


def network(s, r):
    a, b, c, d = s.people
    x, y, *_ = s.colors
    u, v, w, z = s.marks
    left, right = (u, v)[:: 1 - 2 * s.flip]
    return [
        s.say(
            f"Two teams shared the tools for the {s.site} stand.",
            f"At the {s.site} workshop, {a} and {b} were responsible for separate tool kits.",
            f"We kept the tools for our {s.site} display in two drawers.",
        ),
        f"The {x} drawer had a {w} seal. The {y} one had a {z} seal.",
        f"A list on the wall assigned the {w} seal to {u} and the {z} seal to {v}.",
        f"{a} signed for the key marked {left}. {b} signed for the one marked {right}.",
        *([f"The spare key with a {w} label was missing. {c} marked its hook with a ribbon."] if s.level else []),
        (
            f"At midday, {a} and {b} traded keys. {c} struck out the morning entry and dated the change."
            if s.level == 2
            else f"{d} inspected the rings and made a separate note of a bent hook."
        ),
        f"{c} left the list beside the drawers for the next shift.",
    ]


def roles(s, r, skill):
    a, b, c, d = s.people
    p, q, t, _ = s.objects
    x, y, color, _ = s.colors
    left, right = (a, b)[:: 1 - 2 * s.flip]
    if skill == "analogy":
        return [
            s.say(
                f"Visitors to the {s.site} stand could borrow tools during a session.",
                f"At the {s.site} fair each loan went into a register.",
                f"We shared tools between two groups at the {s.site} exhibition.",
            ),
            f"By the {x} table, {left} lent a {p} to {right}.",
            (
                f"At the {y} table, {d} borrowed a {q} from {c}."
                if s.level
                else f"At the {y} table, {c} lent a {q} to {d}."
            ),
            "The people lending tools kept the paper slips. The people using them wore a cloth band.",
            f"{c} gave {d} a band with a {color} stripe and entered the date.",
            (
                f"That evening, {b} lent a {t} to {c} under a new agreement."
                if s.level == 2
                else f"During the break {d} used the {q} while working on a model."
            ),
            "A volunteer used a separate page for each loan.",
        ]
    return [
        s.say(
            f"{a} and {b} arrived together to help pack up the {s.site} display.",
            f"The {s.site} crew had nearly finished packing when {a} and {b} came in.",
            f"We asked {a} and {b} to help with the {s.site} stand.",
        ),
        f"They watched {c} place a {p} in a {x} basket under the bench.",
        f"{right} went out to meet a visitor. {left} stayed to fold the cloth.",
        f"With {left} watching, {c} moved the {p} into a {y} basket.",
        *([f'At noon {left} wrote, "I am by the bench now. I saw the move."'] if s.level else []),
        (
            f"{d} put the {q} over the baskets. {right} came back without having heard about the move."
            if s.level == 2
            else f"From outside, {right} could see only the entrance to the hall."
        ),
        f"{c} collected the spare baskets and left the two under the bench.",
    ]


def acquire(s, r):
    a, b, c, d = s.people
    u, v, *_ = s.marks
    plus, minus = (u, v)[:: 1 - 2 * s.flip]
    steps = r.sample(range(1, 7), 2)
    examples = []
    offset = r.randrange(2)
    scale = r.choice([1, 2, 3])
    # Operate on separate starting positions. No outputs for composed commands.
    for j, start in enumerate(r.sample(range(8, 49), [8, 4, 2][s.level])):
        delta = (steps[0] if scale == 1 else (scale - 1) * start) if (j + offset) % 2 == 0 else -steps[1]
        examples.append(
            f"{s.people[j % 4]} called {plus if delta > 0 else minus} "
            f"at {start}. The marker stopped at {start + delta}."
        )
    return [
        s.say(
            f"{a} brought a numbered track to the {s.site} festival.",
            f"The {s.site} stand had a game with a long strip of numbered tiles.",
            f"Our {s.site} team ran a game on a strip of numbered squares.",
        ),
        "Two words controlled the marker. One always moved it forward and the other always moved it back.",
        f"The rule for each word stayed fixed throughout this round. {d} reset the marker for every turn.",
        *examples,
        f"{b} drew two empty columns on a pad, one for {u} and one for {v}.",
        f"{c} handed the marker to the next player and put the pad beside the track.",
    ]


def activity(s: Scene, r: Random, skill: str):
    if skill in ("symbols", "discrimination", "naming"):
        return labels(s, r, skill)
    if skill == "observable":
        return measured(s, r)
    if skill in ("inverse", "arbitrary", "composition"):
        return relation(s, r, skill)
    if skill in ("function", "context"):
        return signals(s, r, skill)
    if skill == "network":
        return network(s, r)
    if skill in ("analogy", "perspective"):
        return roles(s, r, skill)
    if skill == "acquisition":
        return acquire(s, r)
    raise ValueError("Unknown skill")
