"""Reproducible Phase 5 workshops. No scoring arrays, proof paths or external prompts."""

import random
from dataclasses import replace

from dev_slm.data.worlds import Book, WorldGenerator, check_text
from dev_slm.memory.library import Record, Scope
from dev_slm.train.development import POOL, SOURCES, seed

VERSION = "workshop-1"
ITEMS = (
    "ribbon spindle pebble pouch mitten buckle paddle basket handle button "
    "sleeve coaster cushion parcel brush cord ruler magnet"
).split()
PLACES = "counter doorway stool desk bench mat pier porch table tray step ledge".split()
COLORS = "red blue green gold silver white purple pink brown violet yellow black".split()
PEOPLE = "Ben Fern Gia Kit Flo Gabe Bea Greg Kim Bryn Glen Gus Fay Finn Grace Kat".split()

PATTERNS = "striped dotted checkered plain woven painted printed folded".split()


def address(w, validation=False):
    # Partner worlds are interleaved in different halves of the purpose stream.
    from dev_slm.train.development import Pilot

    count = 2931 if w["source"] == "dialogue" else Pilot().sources[w["source"]]
    half = (count + 1) // 2
    n = w.get("conversation", w["cursor"])
    return seed(VERSION, validation, w["source"], n % half), n >= half


def _line(r, skill, noun, validation):
    a, b, c = r.sample(PEOPLE, 3)
    x, y, z = r.sample(ITEMS, 3)
    u, v, q = r.sample(PLACES, 3)
    j, k, m = r.sample(COLORS, 3)
    p, t = r.sample(PATTERNS, 2)
    art = "an" if j == "orange" else "a"
    start = r.choice([f"At the {u}", f"Beside the {j} {noun}", f"Near the {u}", f"On the way to the {v}"])
    if validation:
        start = r.choice([f"Just past the {u}", f"During a visit to the {v}", f"Across from the {k} {noun}"])
    if skill < 0:
        if skill == -1:
            return r.choice(
                [
                    f"{a}: I need the {j} {x} for the {noun}. Can you reach it?\n{b}: The {u} is bare. Who had it "
                    f"last?\n{a}: Ask {c}.\n{c}: Here it is. I brought it back from the {v}.",
                    f"{a}: Could you fetch my {x}?\n{b}: I found your {y} on the {q}, but the {x} is missing.\n{a}: "
                    f"We cannot finish without it.\n{b}: Wait, {c} has it by the {v}. I will go there.",
                    f"{a}: We have a {y} and a {z}. What else do you need?\n{b}: A {p} {x}, please.\n{a}: I can "
                    f"lend you mine until we pack up.\n{b}: Thanks. I will return it to the {u}.",
                ]
            )
        if skill == -2:
            return r.choice(
                [
                    f"{a}: Take the {x} to the {u}, then leave the {y} at the {v}.\n{b}: The {x} is there.\n{a}: "
                    f"Wait! Put the {y} near the {q} instead.\n{b}: All right. The {y} is now at the {q}.",
                    f"{a}: Bring me the {j} {x} and the {k} {y}.\n{b}: Shall I start with the {x}?\n{a}: Yes. Leave "
                    f"the {y} for {c} after all.\n{b}: Here is just the {x}.",
                    f"{a}: Set the {p} {x} beside the {z}.\n{b}: Done. Is that the last change?\n{a}: Move both to "
                    f"the {v}.\n{b}: The {x} and the {z} are together at the {v}.",
                ]
            )
        if r.randrange(2):
            return (
                f"{a}: I see {art} {j} {x} and a {p} {k} {x} by the {u}.\n{b}: Please pass the {x}.\n{a}: Which "
                f"one?\n{b}: The {p} one, please.\n{a}: Here is the {p} {x}."
            )
        return (
            f"{a}: There is only one {x} near the {v}. It is {k}.\n{b}: Please pass the {x}.\n{a}: Here is "
            f"the {k} {x}.\n{b}: Thanks. Now I can help {c} with the {noun}."
        )
    if skill in (0, 1, 2):
        code = " ".join(r.choices("bfgk", k=r.randint(1, 12)))
        return r.choice(
            [
                f'{start}, {a} marked a {p} {x} with "{code}". {b} took the {k} {y} to the {v}. When {a} came '
                f'back the mark still read "{code}".',
                f'{a} asked {b} to copy "{code}" onto the {j} {x}. {b} spelled it out and wrote "{code}". {c} '
                f"put the finished {x} by the {u}.",
                f"{start}, {a} and {b} traded a {j} {x} for a {k} {x}. Before the trade {a} had the {j} one. I "
                f"watched {a} carry the {k} one over to the {v}.",
                f'"{code}" was on the {p} {x}, beside the {t} {y}. {c} moved the {y} to the {q}. Looking back '
                f'at the {x}, {b} copied the label "{code}".',
                f'{start}, {a} pinned a note saying "{code}" to the {x}. {b} held it up. "{code}," {c} read, '
                f"pointing to the {p} paper.",
            ]
        )
    if skill in (3, 5, 6, 9):
        return r.choice(
            [
                f"{start}, {a} came in before {b}. {c} put down a {j} {y}. It was after {b} arrived that {c} "
                f"took a place at the {v}.",
                f"{start}, the {x} weighed more than the {y}. We moved the scale to the {v}. The {y} outweighed "
                f"the {z} there.",
                f"{a} placed the {j} {x} in a {p} bag. By the {v}, {b} packed that bag inside a {k} case. {c} "
                f"took the case to the {u}.",
                f"{a} reached the {u} before {c}. {b} got there before {c} too. Nobody saw which of the first "
                f"two got there first. {c} signed the {j} sheet.",
                f"{start}, {a} called the {p} {x} the {j} star. {b} then gave the {j} star a second name, the "
                f"{k} moon. {c} copied both labels.",
                f"{start}, {a} compared the {x} with the {y}. They had different marks. The {y} and {z} "
                f"differed as well. {b} covered the {z} with a {p} cloth.",
                f"Facing the {u}, {a} saw the {j} {x} to the left of the {k} {y}. From the same spot, the {m} "
                f"{z} was to the right of the {y}.",
            ]
        )
    if skill in (10, 11):
        return r.choice(
            [
                f"{start}, {a} hid the {x} at the {q}. After {a} left, {b} moved it to the {v}. On returning, "
                f"{a} went straight to the {q} to look.",
                f'{a} said, "I am by the {v} and you are near the {u}." {b} replied, "I can see you by the {v} '
                f'from here." {c} stood beside {b}.',
                f"{a} gave the {j} {x} to {b}, who lent it to {c}. Later a {k} {y} went from {c} to {a} and "
                f"then on loan to {b}.",
                f"{start}, {a} kept the {x} safe for {b}. On the next trip the roles changed. {b} guarded a {p} "
                f"{y} for {a}. {c} watched from the {q}.",
                f"{a} told {b} the {x} was on the {v}. Both watched {c} move it to the {u}. {a} went to the {u} "
                "when it was time to fetch it.",
            ]
        )
    if skill in (4, 12):
        n, other = r.sample(range(1, 8), 2)
        return r.choice(
            [
                f"{start}, {a} used {j} to mean {n} steps and {k} to mean {other}. {b} tried {k} with the {x} "
                f"and moved it {other} steps. {c} recorded the move.",
                f"{a} drew two signs for the {j} board. A {x} meant turn and a {y} meant wait. {b} showed the "
                f"{y}, then the {x}. {c} waited and turned.",
                f'At the {v}, {b} set a rule for this turn only. Read a pair from the end. Seeing "{j} {m}", '
                f"{a} took the {m} {x} first and the {j} one last.",
                f"{start}, {a} gave the {p} {x} a value of {n}. The {t} {y} was worth {other}. {b} handed in "
                f"the {x} and got {n} counters back.",
            ]
        )
    raise ValueError("No scene for this skill")


def _reserve(r, skill, noun):
    a, b, c = r.sample("Jo May Ruth Pam Sue Dan Theo Sal Ada Wes Tom Lara Max".split(), 3)
    x, y, z = r.sample(
        "stamp stampbox pin scarf badge envelope needle sheet lid spoon magnet cap glove clip puzzle mat".split(), 3
    )
    j, k, third = r.sample("amber teal indigo tan crimson lavender plum cream rose aqua navy".split(), 3)
    u, v = r.sample("gate studio shed attic yard lane stairs railing tunnel tent".split(), 2)
    code = "".join(r.choices("bgkf", k=r.randint(2, 7)))
    if skill < 0:
        return [
            f"{a}: Has anyone got my {x}? I cannot find it near the {u}.\n{b}: {c} carried it to the {v} at "
            f"noon.\n{a}: Please ask {c} to bring it back.",
            f"{a}: Please take the {j} {x} to the {u}. On second thought, leave it near the {v}.\n{b}: I "
            f"have placed it by the {v}, as requested.",
            f"{a}: Could I use that {x}?\n{b}: Do you mean the {j} or the {k} one?\n{a}: The {k} one. The "
            f"{j} one is for {c}.",
        ][-skill - 1]
    if skill < 3:
        return (
            f'The {j} {x} bore the code "{code}". After a visit to the {u}, {a} returned with a {k} {y}. '
            f'{b} inspected the {x} and entered "{code}" in the register.'
        )
    if skill in (3, 5, 6, 9):
        return r.choice(
            [
                f"The first delivery at the {u} contained a {j} {x}. The {k} {y} arrived after it. Only after "
                f"the {y} arrived did {c} bring the {z}.",
                f"{a} put a {j} {x} into a {third} bag. At the {u}, {b} sealed that bag in a {k} package. {c} "
                "took charge of the package.",
            ]
        )
    if skill in (4, 12):
        return (
            f"At the {u}, the word {code} meant to trade places with {b}. When {c} whispered {code}, {a} "
            f"moved to the {v} and {b} took the place of {a}."
        )
    if skill in (7, 8):
        return (
            f"The {k} and {third} badges worked alike at the {u}. {a} earned a stamp by showing {k} with "
            f"the {x}. After {b} changed the rule, the very same attempt cost {a} a stamp."
        )
    if skill == 10:
        return (
            f"{a} entrusted the {j} {x} to {b} for {c}. Over at the {v}, {c} entrusted the {k} {y} to {a} "
            f"for {b}. Each messenger started walking."
        )
    return (
        f"Before {a} went to the {u}, the {x} lay near the {v}. While {a} was away, {b} took it. When "
        f"{a} came back, the first place to look was the {v}."
    )


def render(w, tok, *, validation=False):
    skill = w["skill"]
    if skill is None and w["source"] == "dialogue":
        skill = -1 - w.get("conversation", w["cursor"]) % 3
    elif skill not in POOL[SOURCES.index(w["source"])]:
        raise ValueError("Incompatible workshop")
    key, partner = address(w, validation)
    r = random.Random(key)
    domain = key % 4
    gen = WorldGenerator(key, "train")
    world = gen.world(domain, 0)
    if partner:
        world = world.change("binding" if key % 2 or skill not in (7, 8) else "goal")
    d = world.domain
    noun = d.noun
    scope = Scope(
        f"{VERSION}-{'reserve' if validation else 'practice'}-{w['id']}-{key}", "train", edition=1 + int(partner)
    )
    a, b = world.names
    records = ()
    mode = int(w["retrieval"]) % 13
    intro = r.choice(
        [f"Our {noun} workshop began at dawn.", f"We met to work on the {noun}.", f"I kept a log for the {noun} team."]
    )
    if validation:
        intro = f"Field notes from the {noun} station."
    goal = world.goal
    mark = world.classes[world.binding]
    if skill in (1, 4, 7, 8, 9, 12):
        records = world.book().records
        if skill == 1:
            records = tuple(t for t in records if t.collection == "episodic")
        if skill == 9:
            alias = gen.names(domain, 3, 1, 6)[0]
            records += (Record("scene", "alias", "episodic", f"{alias} is another name for {a}.", "log"),)
    if skill == 2:
        records = (Record("scene", "tag", "episodic", f"The {noun} is called {a}.", "log"),)
    if skill == 12:
        steps = 1 + key % 5
        records = (Record("guide", "rule", "procedural", f"For this {noun}, {a} means move {steps} steps.", "guide"),)
    if records and mode == 1:
        rec = records[0]
        records = (
            replace(rec, text=f"The {noun} entry was pending."),
            replace(rec, version=rec.version + 1),
            *records[1:],
        )
    missing = bool(records) and mode in (3, 4)
    if missing:
        records = (
            () if mode == 3 else (Record("other", "note", "episodic", f"The {noun} log has a blue cover.", "log"),)
        )
    if records and not missing and (mode == 2 or w["difficulty"]):
        records += tuple(
            Record("other", str(i), "episodic", f"Page {i + 1} lists a spare {noun} part.", "index")
            for i in range(min(w["difficulty"] + 1, 4))
        )
    book = Book(scope, records)
    if not w["memory"]:
        intro += " " + " ".join(
            x.text
            for x in records
            if not any(y.key == x.key and y.namespace == x.namespace and y.version > x.version for y in records)
        )
    if not validation and skill in (1, 4, 9, 2, 12) and not missing and w["memory"]:
        while len(tok.encode(intro)) < 107:
            intro += " " + _line(r, 1, noun, False)
        intro += f" Now we needed the {noun} log. I looked for {a} among the {noun} entries and read the record again."
    if w.get("practice") is not None:
        intro += " " + _line(r, 0 if w["practice"] in (7, 8) else w["practice"], noun, validation)
    if missing:
        intro += f" I needed the {noun} entry for {a}. The page was missing. I asked for another copy."
    elif skill in (1, 4, 9):
        intro += f" I checked the {noun} tag for {alias if skill == 9 else a}. The mark I saw was {mark}."
    elif skill == 2:
        intro += f' I called the {noun} by name. "{a}!"'
    elif skill == 12:
        intro += f" I tried {a} once at the {noun} and moved {steps} steps."
    elif skill in (7, 8) and not missing:
        intro += f" We wanted the {noun} to {d.goals[goal]}."
    if w.get("bucket") == "transfer":
        intro += f" We sent the {noun} notes to another group across the river."
    if validation:
        intro = f"Notes from a second visit to the {noun} station."
        book = Book(scope, ())
    parts = [" ".join(intro.split())]
    r = random.Random(seed(key, w["id"], skill, "events"))
    for turn in range(32):
        if validation:
            line = _reserve(r, skill, noun)
        elif skill not in (7, 8):
            line = _line(r, skill, noun, validation)
        else:
            who = r.choice(PEOPLE)
            signal, paired, opposite = r.sample(COLORS, 3)
            left, right = r.sample(ITEMS, 2)
            loc = r.choice(PLACES)
            if missing or turn % 2:
                line = (
                    f"At the {loc}, {who} paired {paired} with {signal}. {opposite.capitalize()} meant the reverse "
                    "on a two-way switch. "
                    f"With {signal} showing, the {left} earned a point and the {right} lost one."
                )
                if turn % 3 == 0:
                    line += f" After the reset, the {left} lost a point at {signal} and the {right} earned one."
            else:
                i = r.randrange(2)
                name = world.names[i]
                target = goal if turn % 4 == 0 else 1 - goal
                success = i ^ world.binding ^ world.property_map ^ world.rule == target
                result, flip = ("lit up", "stayed dark") if success else ("stayed dark", "lit up")
                line = (
                    f"By the {loc}, {who} tried tag {name} to make the {noun} {d.goals[target]}. The indicator "
                    f"{result}. "
                    f"Keeping {name}, {who} changed the goal to {d.goals[1 - target]}. The indicator {flip}."
                )

        parts.append(line)
    # Pack only whole observations from this world. Separators are tokenizer newlines.
    all_ids = []
    visible = []
    for part in parts:
        row = tok.encode(part)
        if len(row) + len(all_ids) + bool(all_ids) > 1020:
            break
        if all_ids:
            all_ids.append(272)
        all_ids.extend(row)
        visible.append(part)
    text = "\n".join(visible)
    check_text(text)
    if len(all_ids) < 850:
        raise ValueError("Underfilled workshop")
    return text, tuple(all_ids), book
