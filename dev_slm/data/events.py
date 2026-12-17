"""Private construction and checking of observations. Only Scene.public crosses into a batch."""

import random
from dataclasses import asdict, dataclass, replace

from dev_slm.data.workshop import COLORS, ITEMS, PEOPLE, VERSION, _line, _reserve
from dev_slm.data.worlds import DOMAINS, Book, check_text
from dev_slm.memory.library import Record, Scope
from dev_slm.train.development import POOL, SOURCES, digest, seed


@dataclass(frozen=True)
class Event:
    kind: str
    start: int
    answer: tuple
    support: tuple
    channel: str
    cue: str
    mapping: int = 0


@dataclass
class Scene:
    text: str
    ids: tuple
    book: Book
    events: list
    structure: dict

    def public(self, w):
        from dev_slm.data.development_stream import Observation

        return Observation(self.book, self.ids, w["source"], w["layout"], w["memory"], events=tuple(self.events))

    def fingerprint(self, w):
        return digest([w, self.text, self.ids, asdict(self.book)])


def prediction(k):
    return k + (4 if k >= 96 else 0) - 1


def channel(w):
    if not w["memory"]:
        return "local"
    s = w["skill"]
    n = w["retrieval"]
    if s in (7, 8):
        return "missing" if n % 17 == 0 else "mixed"
    if s in (1, 2, 9):
        return "missing" if n % 17 == 0 else "irrelevant" if n % 7 == 0 else "book"
    if s == 12:
        return "irrelevant"
    if s in (4, 6):
        return "missing" if n % 11 == 0 else "book"
    return "irrelevant"


def _local(skill, d, r, noun):
    a, b, c, e = r.sample(PEOPLE, 4)
    x, y, z = r.sample(ITEMS, 3)
    u, v = r.sample(COLORS, 2)
    if skill == 0:
        label = " ".join(r.choices("bfgk", k=r.randint(1, 4) + 4 * d))
        delay = [
            "",
            f"{b} crossed the yard with the {x}. ",
            f'{b} read a different code, "g b". {c} took the {x} away. ',
        ][d]
        return f'{a} copied "{label}" on the {noun}. {delay}{a} read back the original:', label
    if skill == 3:
        n = r.randint(2, 10)
        scene = f"{a} measured {n} steps from the {noun}. {b} measured {n + 2} steps."
        scene += ["", f" {c} measured {n + 3} steps.", f" {c} used metres instead. We kept the scales apart."][d]
        return scene + f" On the first sheet {a} entered", str(n)
    if skill == 5:
        return [
            (f"{a} reached the {noun} before {b}. The first arrival signed the register as", a),
            (f"{a} stood behind {c}. Ahead of {c} stood {b}. The person in the middle signed as", c),
            (
                f"{a} faced {b}. "
                f"The {x} lay on the right for {a}. {b} turned to face the same way as {a}. Both pointed to the",
                "right",
            ),
        ][d]
    if skill == 10:
        return [
            (f"{a} helped {b} pack the {x}. {c} helped {e} pack the {y}. The second helper signed as", c),
            (
                f"{a} lent the {x} to {b}. "
                f"During the return trip {b} lent the {y} to {a}. The second borrower signed as",
                a,
            ),
            (
                f"{a} carried the {x} for {b}. "
                f"{c} carried the {x} alone. {e} carried the {z} for {c}. The last helper signed as",
                e,
            ),
        ][d]
    if skill == 11:
        return [
            (f'{a} called to {b}, "I have the {x}." The speaker signed the note as', a),
            (f'{a} told {b}, "I am by the {x}." Later {a} moved to the {y} and said, "Now I am by the', y),
            (
                f"{a} left the {x} next to the {y}. "
                f"While {a} was out, {b} moved it beside the {z}. On returning, {a} first looked beside the",
                y,
            ),
        ][d]
    return f"{a} handed a {u} {x} to {b}. {b} said, Thanks for the", x


def scene(w, tok, *, edit="", validation=False):
    s = w["skill"]
    if s is not None and s not in POOL[SOURCES.index(w["source"])]:
        raise ValueError("Outside source pool")
    d = w["difficulty"]
    if not 0 <= d <= 2:
        raise ValueError("Unimplemented level")
    family = seed(VERSION, w["id"], w["source"], validation)

    def rng(name):
        return random.Random(seed(family, name))

    r = rng("words")
    transfer = w.get("delivered", w.get("bucket")) == "transfer"
    basic = bool(w.get("fallback"))
    typ = channel(w)
    if edit == "missing":
        typ = "missing"
    missing = typ == "missing"
    dependent = typ in ("book", "mixed")
    noun = DOMAINS["train"][family % 4].noun
    loc = "annex" if validation else "bench"
    cue = noun
    topic = f"{noun} {loc}" if validation else noun
    revision = dependent and (s in (1, 2, 9) and d == 2 or w["retrieval"] % 5 == 1 and s in (1, 2, 7, 8, 9))
    fmt = "ledger" if transfer else "visit"
    scope = Scope(f"{VERSION}-{family}", "development" if validation else "train", edition=2 if revision else 1)
    records = []
    parts = []
    ids = []
    events = []

    def push(text):
        seq = tok.encode(text)
        if len(ids) + bool(parts) + len(seq) > 1020:
            return False
        if parts:
            ids.append(272)
        ids.extend(seq)
        parts.append(text)
        return True

    def fact(key, text, kind="episodic", old=None):
        if old is not None and revision:
            records.append(Record("log", key, kind, old, "notes"))
        rec = Record("log", key, kind, text, "notes", version=2 if old is not None and revision else 1)
        records.append(rec)
        return rec.uid

    def observe(kind, lead, answer, support=(), mapping=0):
        encoded = tuple(tok.encode(answer))
        start = len(ids) + bool(parts) + len(tok.encode(lead))
        if not push(lead + " " + answer + "."):
            raise ValueError("Truncated")
        if ids[start] == 273 and encoded[0] != 273:
            start += 1
        if tuple(ids[start : start + len(encoded)]) != encoded:
            raise ValueError("Observation truncated or misaligned")
        events.append(Event(kind, start, encoded, tuple(support) if dependent else (), typ, cue, mapping))

    def context():
        if not w["memory"]:
            live = {x.key: x for x in records}
            push(" ".join(x.text for x in live.values()))
            records.clear()

    focus = s if s is not None else -1 - w.get("conversation", w["cursor"]) % 3

    def aside(i):
        if validation:
            return _reserve(r, focus, noun)
        if focus in (7, 8):
            who = r.choice(PEOPLE)
            a, b, c = r.sample(COLORS, 3)
            x, y = r.sample(ITEMS, 2)
            other = (
                f"{b} and {a} worked alike."
                if s == 7 and d == 0
                else f"{b} meant the opposite of {a} on this two way control."
            )
            line = (
                f"In {noun} game {i}, {who} wore {c}. {other} "
                f"At {a}, using the {x} earned a point. Using the {y} cost one."
            )
            if d == 2 or i % 4 == 0:
                line += f" The rule changed. The {x} now cost a point at {a}."
            return line
        return f"{noun.capitalize()} notes. " + _line(r, focus, noun, False)

    if validation:
        # Ordinary validation has distinct structures, identities, text, scope and records.
        fact("visit", f"Annex {family}: a visitor recorded the {noun} inspection.", "episodic")
        while len(ids) < 960:
            if not push(_reserve(r, focus, noun)):
                break
        text = "\n".join(parts)
        check_text(text)
        return Scene(text, tuple(ids), Book(scope, tuple(records)), [], dict(skill=s, channel="reserved", level=d))
    name_count = 0
    role_count = 1
    rule_count = 0
    order = rng("order")
    marker = r.choice(PEOPLE)
    push(f"{marker} visited the {topic}." if not transfer else f"Inventory | {topic} | recorded by {marker}.")
    # Select the lookup interval without inspecting a label or the success of retrieval.
    distance = 0 if w.get("layout") == "prefix_lm" and family % 2 else 1 + family % (2 if basic else 4)
    block = max(0, distance - 1)
    if w.get("layout") == "prefix_lm" and distance == 1:
        distance = 0
    while len(ids) < block * 128 - 4:
        push(aside(len(parts)))
    push(f"The {topic} log was open. We checked the {noun} page.")
    cutoff = 96 if not distance else distance * 128 - 4
    while len(ids) < cutoff:
        push(aside(len(parts)))
    if s in (7, 8):
        # Two physically independent units. Changing intention cannot alter either sensor.
        output = ("red", "blue")
        links = 1 if basic else 2 if d == 0 else 3
        stations = rng("devices").sample(["east", "west", "north", "south"], 2)
        tags = rng("tags").sample(["gold", "black", "green", "white"], 2)
        goal = rng("goal").randrange(2) ^ int(edit == "goal")
        paths = []
        state = []
        for j, (station, tag) in enumerate(zip(stations, tags)):
            bit = rng(f"binding{j}").randrange(2) ^ int(edit == ("binding" if not j else "remap"))
            rule = rng(f"manual{j}").randrange(2) ^ int(edit == ("manual" if not j else "manual2"))
            pair = ["silk", "iron"] if links > 1 else list(output[rule:] + output[:rule])
            key = f"tab{j}"
            if missing and not j:
                paths.append([])
                state.append(None)
                continue
            path = [
                fact(key, f"{topic} {station}: {tag} gives {pair[bit]}.", old=f"{topic} {station}: {tag} disconnected.")
            ]
            if links == 3:
                if j == 0 or missing:
                    common = fact("map", f"{topic}: silk cool, iron warm.", "semantic")
                path.append(common)
            if links > 1:
                a, b = ("cool", "warm") if links == 3 else pair
                path.append(
                    fact(
                        f"rule{j}",
                        f"{topic} {station}: {a} shows {output[rule]}, {b} shows {output[rule ^ 1]}.",
                        "procedural",
                    )
                )
            paths.append(path)
            state.append(bit ^ rule)
        rule_count = links
        role_count = 2
        context()
        for j, (station, tag) in enumerate(zip(stations, tags)):
            if missing:
                observe("missing", f"The {station} entry was torn. {marker} said, Please", "check the log again")
                break
            lead = (
                f"{station} | {tag} tag | wanted {output[goal]} | seen"
                if transfer
                else f"At the {station} {noun}, {marker} tried the {tag} tag "
                f"hoping for {output[goal]}. The indicator turned"
            )
            observe("action", lead, output[state[j]], paths[j], j)
            if s == 8 and not basic or d:
                push(f"The goal changed to {output[goal ^ 1]}. The same indicator still showed {output[state[j]]}.")
                if d == 2:
                    result = "rang" if state[j] != goal else "stayed silent"
                    push(f"A chime marked a match with the new goal. It {result}.")
            if not j:
                push(f"{marker} put the first tag away. The second {noun} had its own installation and its own table.")
                push(aside(1))
        if not missing and family % 5 == 0:
            observe(
                "repeat",
                f"At the same {stations[1]} station the {tags[1]} tag again showed",
                output[state[1]],
                paths[1],
                1,
            )
    elif s in (1, 2, 9):
        count = 1 if basic or (s == 2 and d == 0) else (2, 5, 5)[d]

        name_count = count
        alpha = ("cat bird ice water wind" if validation else "bear fish king snow dog").split()
        length = (1, 2, 3 + family % 2, 5 + family % 4, 9 + family % 4)[family % 5]
        if s == 1:
            length = 1

        names = []
        for i in range(max(count, 2)):
            letters = rng("identity" + str(i)).choices(alpha, k=length - 1)
            names.append(" ".join(letters + [alpha[(i + family) % 5]]))
        if length >= 5 and count > 2:
            names[2:] = alpha[2:count]
        if length == 1:
            names = alpha[family % 5 :] + alpha[: family % 5]
        names[:2] = order.sample(names[:2], 2)
        if edit == "binding":
            names[0], names[1] = names[1], names[0]
        places = rng("place").sample(["east", "west", "front", "back", "side"], count)
        path = []
        for i, place in enumerate(places):
            if missing and not i:
                continue
            text = f"{topic} {place}: {names[i]}."
            old = f"{topic} {place}: sun."
            uid = fact("tag" if not i else str(i), text, old=old if not i else None)
            if not i:
                path.append(uid)
        alias = (s == 9 and d >= 1) or (s == 2 and d == 2)
        if alias:
            path.append(fact("alias", f"{topic} river means {places[0]}.", "semantic"))
        if typ == "irrelevant":
            records.clear()
            push(f"At the {noun} we saw the name {names[0]} on the first tag.")
        context()
        place = "river" if alias else places[0]
        prompt = (
            f"Label ledger | {topic} | {place} | inscription"
            if transfer
            else f"{marker} read the {place} {noun} label aloud. It said"
        )
        if missing:
            observe("missing", f"The {place} label was lost. {marker} asked, Please", "find the label")
        else:
            observe("name" if s == 2 else "owner", prompt, names[0], path)
    elif s in (4, 6, 12):
        path = []
        if s == 12:
            times = 4 if basic else (8, 4, 2)[d]
            rule_count = 1 if basic else 2
            ops = ["bif", "gok"] if not validation else ["vox", "zic"]
            if rng("rule").randrange(2):
                ops.reverse()
            if edit == "binding":
                ops.reverse()
            for i in range(rule_count):
                if not w["memory"]:
                    path.append(fact(str(i), f"{topic} {ops[i]} means move {i + 1} steps.", "procedural"))
            context()
            if not missing:
                for j in range(times):
                    i = j % rule_count
                    push(f"On strip {j + 1}, {marker} tried {ops[i]} and moved {i + 1} steps.")
                a, b = r.sample([0, 1], 2)
                # A newly observed action, never an evaluation arithmetic query.
                if basic:
                    observe("rule", f"On a fresh strip {marker} tried {ops[0]} again and moved", "1 step", path)
                else:
                    observe(
                        "rule",
                        f"Under {ops[a]} then {ops[b]}, the marker moved {a + 1} steps and then",
                        f"{b + 1} steps",
                        path,
                    )
                # Demonstrations alone resolve this local practice.
                events[-1] = replace(events[-1], channel="local", support=())
        else:
            links = 1 if basic else (1, 2, 2)[d] if s == 4 else (2, 3, 3)[d]
            rule_count = links
            route = rng("route").randrange(2) ^ int(edit == "binding")
            source = "paper"
            # Both downstream branches are public. Changing only the starting edge selects another path.
            if d == 2:
                path.append(fact("change", f"{topic} night: use the reverse of the final sign.", "procedural"))
            for j in range(links):
                pair = (("square", "circle"), ("top", "base"), ("red", "blue"))[j]
                if not (missing and j == 0):
                    # Keep downstream facts in canonical order in the matched pair.
                    start = ("square", "top")[j - 1] if j else source
                    end = pair[0] if j else pair[route]
                    path.append(fact(str(j), f"{topic} {start} leads to {end}.", "procedural"))
                if j:
                    other = ("circle", "base")[j - 1]
                    uid = fact("spare" + str(j), f"{topic} {other} leads to {pair[1]}.", "procedural")
                    if route:
                        path[-1] = uid
                source = pair[route]
            context()
            if d == 2:
                source = pair[1 - route]
                path.extend(
                    [f"log/{k}@1" for k in (str(links - 1), "spare" + str(links - 1)) if f"log/{k}@1" not in path]
                )
            time = " at night" if d == 2 else ""
            prompt = (
                f"Route | {noun} | paper{time} | arrival"
                if transfer
                else f"{marker} followed the {noun} paper trail{time} and arrived at the"
            )
            if not missing:
                observe("route", prompt, source, path)
        if missing:
            observe("missing", "The first sign was gone. We stopped to", "ask for directions")
    else:
        prompt, answer = _local(s, d, r, noun)
        if basic:
            person = r.choice(PEOPLE)
            obj = r.choice(ITEMS)
            if s == 0:
                answer = r.choice("bfgk")
                prompt = f'{person} held up the letter "{answer}". The class echoed'
            if s == 3:
                prompt = f"{person} marked one step on the scale and wrote"
                answer = "1"
            if s == 5:
                prompt = f"{person} came first and put down the {obj}. The first badge bore the name"
                answer = person
            if s == 10:
                prompt = f"{person} lent a {obj} to the group. The lender signed"
                answer = person
            if s == 11:
                prompt = f'{person} pointed to the {obj}. "I need the'
                answer = obj
        if transfer:
            prompt = f"Entry for {noun} | " + prompt.replace(". ", " | ")
        observe("local", prompt, answer)
    if w["memory"] and (not records or typ == "irrelevant" or s in (7, 8) or (s != 2 and len(records) < 5)):
        fact("spare", f"{topic}: {'six' if edit == 'irrelevant' else 'four'} pens.")
    order.shuffle(records)
    if edit == "irrelevant" and not any(x.key == "spare" for x in records):
        fact("spare", f"{topic}: six pens.")
    if edit == "order":
        records.reverse()
    book = Book(scope, tuple(records))
    if not w["memory"] and records:
        raise ValueError("Unexpected external dependency")
    if s in (1, 2, 9) and dependent:
        ev = events[0]
        if any(tuple(ids[j : j + len(ev.answer)]) == ev.answer for j in range(ev.start)):
            raise ValueError("Prior local label")
    if missing:
        push(f'{marker} waited. "I cannot tell yet. Could you check?"')
    elif s in (7, 8):
        push(f'{marker} gave the result in one word. "{output[state[1]]}."')
    while (not edit and len(ids) < 1000) or len(ids) < 150:
        if not push(aside(len(parts))):
            break
    text = "\n".join(parts)
    check_text(text)
    if not edit and not 850 <= len(ids) <= 1020:
        raise ValueError("Length failure")
    shape = dict(
        demonstrations=times if s == 12 else 0,
        skill=s,
        operation=("scaffold" if basic else "full"),
        cue_delay=distance,
        goals=(2 if s == 8 and not basic or d and s in (7, 8) else 1),
        perspectives=(1 + d if s == 11 else 0),
        skill_level=d,
        level=d,
        roles=role_count,
        candidates=name_count,
        links=rule_count,
        revision=int(revision),
        format=fmt,
        delay=events[0].start,
        domain=noun,
        channel=events[0].channel,
        scaffold=basic,
    )
    return Scene(text, tuple(ids), book, events, shape)
