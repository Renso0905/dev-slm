"""Training-only workshop observations. Split by family before choosing any realization."""

from dataclasses import dataclass
from random import Random

from dev_slm.data.development_sources import FILTER, chains
from dev_slm.data.development_stream import Observation
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Record, Scope
from dev_slm.train.development import POOL, SKILLS, SOURCES, digest

from .lessons import Scene, activity
from .visits import visit

VERSION = "workshop-5l.3"
SEED = 1701
# Training families. Each produces two counterfactual observations.
FAMILIES = (1000, 1250, 1500, 2500, 1250, 2000, 2000, 1000, 1000, 2000, 1000, 1000, 2500)
SITES = ("kite", "lamp", "drum", "wagon")
PEOPLE = (
    "Mara Ben Toby Finn Grace Rosa Alex Kay Bea Nia Leo Sara Joel Ravi Noah Eva Mina Petra "
    "Lily Sam Theo Hana Nora Ada Max Will Tess Carl Ivo Lena Ruby Tim"
).split()
OBJECTS = "pencil brush ruler strap ribbon handle ticket pin pad clip stamp notebook button tag cord ring".split()
COLORS = "red blue green yellow purple pink gray white brown black gold silver".split()
MODES = ("local", "lookup", "revision", "clarify", "conflict", "follow")
EDITS = (
    "owner",
    "strap",
    "label",
    "measurement",
    "weight",
    "direction",
    "link",
    "consequence",
    "goal",
    "key",
    "lender",
    "observer",
    "command",
)


def sources(skill):
    return [src for src, pool in zip(SOURCES, POOL, strict=True) if skill in pool]


def seed_for(*parts):
    return int(digest([VERSION, SEED, *parts])[:16], 16)


def families(skill, level, split):
    q = FAMILIES[skill]
    if split == "validation":
        q = round(q / 40) + (skill == 3)
    elif split != "train":
        raise ValueError("Unknown split")
    return (q + 2 - level) // 3


def catalog():
    # Siblings are separated by one whole partition pass.
    for split in ("validation", "train"):
        for variant in (0, 1):
            for i in range(len(SKILLS)):
                for level in range(3):
                    for j in range(families(i, level, split)):
                        yield Address(i, level, j, variant, split)


@dataclass(frozen=True)
class Address:
    skill: int
    level: int
    index: int
    variant: int
    split: str = "train"
    stream: str = "catalog"

    def __post_init__(self):
        if (
            any(type(v) is not int for v in (self.skill, self.level, self.index, self.variant))
            or self.skill not in range(len(SKILLS))
            or self.level not in range(3)
            or self.variant not in (0, 1)
            or self.split not in ("train", "validation")
            or self.stream not in ("catalog", "controller")
            or self.index < 0
            or self.index >= (families(self.skill, self.level, self.split) if self.stream == "catalog" else 97664)
            or (self.stream == "controller" and self.split != "train")
        ):
            raise ValueError("Invalid lesson address")

    @property
    def family(self):
        return f"{VERSION}/{self.stream}/{self.split}/{SKILLS[self.skill]}/{self.level}/{self.index}"

    @property
    def mode(self):
        if self.split == "validation":
            return "field_report"
        return MODES[(self.index + self.skill + self.level) % len(MODES)]

    @property
    def edit(self):
        if self.mode in ("lookup", "revision", "follow") and (self.index // 6) % 2 == 0:
            return "assignment"
        return EDITS[self.skill]

    @property
    def world(self):
        return f"{self.family}/{self.variant}"


def coinages(r, split, n):
    # Disjoint syllable pools for the two splits. No benchmark vocabulary.
    letters = "bfgk" if split == "train" else "zsvt"
    endings = "lmnr" if split == "train" else "shpt"

    def word():
        return "".join(r.choice(letters) + r.choice("aeiou") + r.choice(endings) for _ in range(2)).capitalize()

    names = []
    while len(names) < n:
        value = word()
        if value not in names:
            names.append(value)
    return tuple(names)


@dataclass(frozen=True)
class Episode:
    address: Address
    scene: Scene
    mode: str
    text: str
    records: tuple[Record, ...]
    support: tuple[str, ...]
    evidence_start: int

    def observation(self, tok, source, layout, enabled):
        if (
            self.address.split != "train"
            or source not in sources(self.address.skill)
            or layout not in ("causal_ntp", "prefix_lm")
            or type(enabled) is not bool
            or self.records
            and not enabled
        ):
            raise ValueError("Ineligible observation")
        return Observation(
            Book(Scope(self.address.world, "train"), self.records), encode(tok, self.text), source, layout, enabled
        )


def encode(tok, text):
    if not text.strip() or not FILTER.is_safe_document(text) or chains(text):
        raise ValueError("Rejected observation")
    ids = tuple(tok.encode(text))
    if not ids or any(x < 16 and x != 11 or x >= 8192 for x in ids) or list(ids) != tok.encode(tok.decode(list(ids))):
        raise ValueError("Invalid encoding")
    return ids


def archive(s, r, mode, labels):
    # These are public, in-world filing actions. Only observations and scoped records reach the collator.
    person, clerk = r.sample(s.people, 2)
    code, section, destination, spare, alt, other = labels
    room = r.choice(("hall", "office", "store room", "studio", "workroom", "gallery"))
    item = r.choice(("report", "sketch", "drawing", "record", "sheet", "note"))
    day = r.choice(("morning", "afternoon", "evening"))
    start = s.say(
        f"That {day}, {person} took a {item} to the {room}.",
        f"By the end of the session, {person} had a {item} to file in the {room}.",
        f"On the way to the {room}, I saw {person} carrying a {item} from the {s.site} stand.",
    )
    lines = [
        start,
        s.say(
            f'"Please put this with the other {s.site} papers," said {clerk}.',
            f"{clerk} wanted the {item} kept with the rest of the {s.site} collection.",
            f"{clerk} asked us to keep the {s.site} papers together.",
        ),
    ]

    if mode == "local":
        lines.extend(
            [
                f"A slip on the {item} already gave the drawer name, {destination}.",
                f"The {room} had two rows of drawers. {person} followed "
                f"the signs along the wall and found {destination}.",
            ]
        )
        end = f"{person} slid the {item} into the drawer and returned the empty cover to {clerk}."
    elif mode == "clarify":
        lines.extend(
            [
                f"Two folders bore the same {s.site} stamp. Neither had a date.",
                f'{person} stopped at the desk. "I need the name on the folder for this {item}."',
                f"{clerk} checked the receipt and pointed to the folder marked {destination}.",
            ]
        )
        end = f"{person} tucked the {item} into {destination} and put the unused folder back on the cart."
    elif mode == "conflict":
        lines.extend(
            [
                f"Two signed slips for {code} carried the same date.",
                f"One sent the {item} to {destination}. The other sent it to {alt}.",
                f'Neither slip replaced the other. "Could you check '
                f'the drawer name with the clerk on duty?" {person} asked.',
            ]
        )
        end = f"{clerk} put both slips in a clear cover with the {item} and kept it at the desk for review."
    else:
        raise ValueError("Unknown filing mode")
    return lines, end, (), ()


def locate(s, r, mode, labels):
    """Find the materials for a session. Put the public lookup cue in the first causal chunk."""
    person, clerk = r.sample(s.people, 2)
    code, section, destination, spare, alt, other = labels
    place = r.choice(("workroom", "hall", "studio", "office", "store room", "main building"))
    station = r.choice(("case", "locker", "drawer", "bin", "box", "cabinet"))
    kit = r.choice(("practice kit", "set of instructions", "supply list", "lesson plan", "packet of materials"))
    item = r.choice(s.objects)
    color = r.choice(s.colors)
    lines = [
        s.say(
            f"{person} carried a slip marked {code} to the {place}.",
            f"At the {place}, {clerk} handed {person} a card marked {code}.",
            f"Our group had a ticket marked {code}. I took it to {person} in the {place}.",
        ),
        s.say(
            f'The note on it read, "Please collect the {kit} for the {s.site} group."',
            f"The {s.site} group had reserved a {kit} for the next session.",
            f"We needed a {kit} to get the {s.site} activity started.",
        ),
        f"The {place} served several groups. Each had its own {station} with a name painted on the front.",
        s.say(
            f"Beside a {color} {item} on the desk lay a list of visitors and a directory of supplies.",
            f"{clerk} moved a {color} {item} aside to make room for two lists, one for visitors and one for supplies.",
            f"I put my {color} {item} down while {person} found the register for supplies next to the visitor list.",
        ),
        f"{person} set the visitor list aside and checked the date on the supply register.",
    ]
    records = []

    def add(key, kind, text, version=1):
        records.append(Record("desk", key, kind, text, f"{place}/{key}", version=version))

    kind = "procedural" if mode == "follow" else "episodic"
    # Balance lexical overlap. Both active candidates share a format and revision count.
    if mode != "follow":
        lines.insert(1, f"The ticket marked {other} belonged to a different group.")
    if mode == "revision":
        add("extra", kind, f"{other} uses {station} {section}.")
    add("extra", kind, f"{other} uses {station} {spare}.", 2 if mode == "revision" else 1)
    if mode == "revision":
        add("place", "episodic", f"{code} uses {station} {alt}.")
        lines += [
            f"The card still had {alt} in pencil on the back. The staff had just moved the {s.site} supplies.",
            f"Instead of relying on that mark, {person} opened the new edition and found the entry for {code}.",
        ]
    elif mode == "follow":
        add("guide", "semantic", f"{code} is indexed under {section}.")
        lines += [
            f"The index gave a section heading for {code}. It had no directions for collecting a {kit}.",
            f"{person} turned to the page with that heading and followed the line across to the storage column.",
        ]
    else:
        lines += [
            f"Several lines mentioned a {kit}. Some were for other groups that used the {place}.",
            f"{person} ran a finger down the list to {code} and across to the column for the {s.site} team.",
        ]
    lines += [
        s.say(
            f'"Read me the name on that line," said {clerk}, taking a key from the desk.',
            f"{clerk} held the key ready while {person} checked the spelling on the line a second time.",
            f"I picked up the key while {person} checked the line for the name of our {station}.",
        )
    ]
    add(
        "place",
        "procedural" if mode == "follow" else "episodic",
        f"{section if mode == 'follow' else code} uses {station} {destination}.",
        2 if mode == "revision" else 1,
    )
    end = s.say(
        f'"{destination}," said {person}. They collected the {kit} and took it to the group.',
        f"The name was {destination}. They found the {kit} there and carried it to the session.",
        f"We went to {destination} and took the {kit} back to the others.",
    )
    support = tuple(sorted(x.uid for x in records if x.key != "extra" and not (mode == "revision" and x.version == 1)))
    r.shuffle(records)
    return lines, end, tuple(records), support


def generate(addr, memory=True):
    if type(memory) is not bool:
        raise ValueError("Expected memory flag")
    r = Random(seed_for(addr.family))
    assignment = memory and addr.edit == "assignment"
    labels = coinages(r, addr.split, 10)
    # Independent entity sets, edit polarity and verbal form. Never key semantics to a split score.
    style = r.randrange(3)
    s = Scene(
        tuple(r.sample(PEOPLE, 4)),
        tuple(r.sample(OBJECTS, 4)),
        tuple(r.sample(COLORS, 4)),
        labels[:4],
        r.choice(SITES),
        addr.level,
        r.randrange(2) ^ (0 if assignment else addr.variant),
        style,
    )
    if addr.split == "validation":
        text = visit(s, r, SKILLS[addr.skill], labels[4:])
        return Episode(addr, s, "field_report", text, (), (), len(text))
    mode = addr.mode
    if assignment and addr.variant:
        # Same local prompt and destination vocabulary. The active entries exchange their assignments.
        labels = labels[:6] + (labels[7], labels[6]) + labels[8:]
    if not memory and mode in ("lookup", "revision", "follow"):
        mode = "local"
    story = activity(s, r, SKILLS[addr.skill])
    if mode in ("lookup", "revision", "follow"):
        lines, end, records, support = locate(s, r, mode, labels[4:])
        prefix = " ".join(lines) + " "
        text = prefix + end + "\n" + " ".join(story)
        if any(label in prefix for label in labels[6:8]):
            raise ValueError("Leaked location")
    else:
        lines, end, records, support = archive(s, r, mode, labels[4:])
        prefix = " ".join(story) + "\n" + " ".join(lines) + " "
        text = prefix + end
    return Episode(addr, s, mode, text, records, support, len(prefix))


def for_window(w, tok):
    """Shadow adapter for a delivered adaptive slot. No mutation of the controller or pilot."""
    if type(w["id"]) is not int or not 1 <= w["id"] <= 97664:
        raise ValueError("Unexpected window")
    addr = Address(w["skill"], w["difficulty"], w["id"] - 1, seed_for("side", w["id"]) % 2, stream="controller")
    return generate(addr, w["memory"]).observation(tok, w["source"], w["layout"], w["memory"])
