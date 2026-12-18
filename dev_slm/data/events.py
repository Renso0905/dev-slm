"""Private construction and checking of observations. Only Scene.public crosses into a batch."""

import random
from dataclasses import asdict, dataclass, replace

from dev_slm.data.variations import CONTEXTS, OPS, SITES, action_phrase, labels, name_phrase, signal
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


def _local(skill, d, r, noun, edit=""):
    a, b, c, e = r.sample(PEOPLE, 4)
    x, y, z = r.sample(ITEMS, 3)
    u, v = r.sample(COLORS, 2)
    if skill == 0:
        label = " ".join(r.choices("bfgk", k=r.randint(1, 4) + 4 * d))
        if edit == "symbol":
            label = label[:-1] + ("f" if label[-1] == "b" else "b")
        delay = [
            "",
            f"{b} crossed the yard with the {x}. ",
            f'{b} read a different code, "g b". {c} took the {x} away. ',
        ][d]
        return f'{a} copied "{label}" on the {noun}. {delay}{a} read back the original:', label
    if skill == 3:
        # An observed race. Only times on the same course enter the finish order.
        runners = [a, b] if d == 0 else [a, b, c]
        seconds = r.sample(range(5, 19), len(runners))
        rank = r.randrange(len(runners))
        if edit == "measurement":
            seconds = seconds[1:] + seconds[:1]
        results = list(zip(seconds, runners, strict=True))
        notes = [f"{person} took {time} seconds." for time, person in results]
        if d == 2:
            notes.insert(r.randrange(4), f"On a separate course {e} took {r.randrange(5, 19)} seconds.")
        place = ("first", "second", "third")[rank]
        return (
            f"We timed a race to the {noun} from a common start. "
            + " ".join(notes)
            + f" The {place} runner across the line was",
            sorted(results)[rank][1],
        )
    if skill == 5:
        reverse = bool(r.randrange(2)) ^ (edit == "relation")
        if d == 2:
            side = r.choice(("left", "right"))
            other = "left" if side == "right" else "right"
            view = "facing each other" if reverse else "facing the same way"
            return (
                f"{a} and {b} stood {view}. The {x} was on the {side} for {a}. From the other seat {b} pointed to the",
                other if reverse else side,
            )
        before, after = ("earlier than", "later than") if d == 0 else ("ahead of", "behind")
        cue = after if reverse else before
        last = r.randrange(2)
        order = "last" if last else "first"
        lead = f"{a} arrived {cue} {b}." if d == 0 else f"{a} stood {cue} {c}. {c} stood {cue} {b}."
        return lead + f" The {order} person in order signed as", (a, b)[last ^ reverse]
    if skill == 10:
        # Vary the role of the first participant independently in both transactions.
        left = r.randrange(2)
        right = r.randrange(2) ^ int(edit == "relation")
        focus = r.randrange(2)

        def deal(p, q, thing, voice):
            if voice:
                return f"{p} borrowed the {thing} from {q}."
            return f"{p} lent the {thing} to {q}."

        extra = f" Later {e} lent the {z} to {b}. We checked only the first two loans." if d == 2 else ""
        lead = deal(a, b, x, left) + " " + deal(c, e, y, right) + extra
        if not d:
            role = "borrower" if focus else "lender"
            return lead + f" The second {role} signed as", (c, e)[right ^ focus]
        return lead + f" In the second loan the same role as {(a, b)[focus]} went to", (c, e)[focus ^ left ^ right]
    if skill == 11:
        swap = r.randrange(2) ^ int(edit == "relation")
        if d == 0:
            return (
                f'{a} and {b} took turns. "I need the {x}," said {(a, b)[swap]}. The speaker signed as',
                (a, b)[swap],
            )
        if d == 1:
            time = ("then", "now")[swap]
            return (
                f'{a} told {b}, "I was by the {x}. I moved to the {y}." '
                f"On the map marked {time} the pin went beside the",
                (x, y)[swap],
            )
        watch = f"{a} watched" if swap else f"{a} was away"
        return (
            f"{a} left the {x} beside the {y}. While {watch}, {b} moved it beside the {z}. "
            f"Later {a} first looked beside the",
            (y, z)[swap],
        )
    return f"{a} handed a {u} {x} to {b}. {b} said, Thanks for the", x


def scene(w, tok, *, edit="", validation=False):
    s = w["skill"]
    if s is not None and s not in POOL[SOURCES.index(w["source"])]:
        raise ValueError("Outside source pool")
    d = w["difficulty"]
    if not 0 <= d <= 2:
        raise ValueError("Unimplemented level")
    # Keep latent draws paired with the audited parent while versioning the public scope.
    family = seed("workshop-3", w["id"], w["source"], validation)

    def rng(name):
        return random.Random(seed(family, name))

    r = rng("words")
    transfer = w.get("delivered", w.get("bucket")) == "transfer"
    preview = w.get("preview")
    basic = bool(w.get("fallback")) and not preview
    style = rng("form").randrange(4) + 4 * int(
        transfer or rng("voice").randrange(4) == 0 and w.get("delivered") != "emerging"
    )
    if transfer:
        style = 4 + rng("form").randrange(4)
    setting = rng("setting").choice(CONTEXTS)
    places = rng("place").sample(SITES, 5)
    typ = channel(w)
    if edit == "missing":
        typ = "missing"
    missing = typ == "missing"
    dependent = typ in ("book", "mixed")
    noun = DOMAINS["train"][family % 4].noun
    loc = "annex" if validation else "bench"
    cue = noun
    topic = f"{noun} {loc}" if validation else noun
    revision = (
        preview != "label"
        and (dependent or missing)
        and (s in (1, 2, 9) and d == 2 or w["retrieval"] % 5 == 1 and s in (1, 2, 7, 8, 9))
    )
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
            visible = list(live.values())
            if s in (1, 2, 9):
                # Candidate order is independent of the requested place and label.
                rng("local record order").shuffle(visible)
            push(" ".join(x.text for x in visible))
            records.clear()

    focus = s if s is not None else -1 - w.get("conversation", w["cursor"]) % 3

    def aside(i):
        if validation:
            return _reserve(r, focus, noun)
        if focus in (7, 8):
            return signal(r, i, s, d, noun, PEOPLE, COLORS, ITEMS)
        header = r.choice(
            (f"{noun.capitalize()} notes.", f"Near the {noun}.", f"By the {noun}.", f"{noun.capitalize()} diary.")
        )
        return header + " " + _line(r, focus, noun, False)

    if validation:
        # Ordinary validation has distinct structures, identities, text, scope and records.
        fact("visit", f"Annex {family}: a visitor recorded the {noun} inspection.", "episodic")
        while len(ids) < 960:
            if not push(_reserve(r, focus, noun)):
                break
        text = "\n".join(parts)
        check_text(text)
        return Scene(text, tuple(ids), Book(scope, tuple(records)), [], dict(skill=s, channel="reserved", level=d))
    redraws = 0
    name_count = 0
    role_count = 1
    rule_count = 0
    order = rng("order")
    marker = r.choice(PEOPLE)
    push(
        f"{marker} visited the {topic} at the {setting}."
        if not transfer
        else f"Inventory | {setting} | {topic} | recorded by {marker}."
    )
    if s == 2 and d < 2 and w.get("layout") == "prefix_lm":
        push(f"The entry we needed was filed under {topic} {places[0]}.")
    # Select the lookup interval without inspecting a label or the success of retrieval.
    distance = 0 if w.get("layout") == "prefix_lm" and family % 2 else 1 + family % (2 if basic else 4)
    if preview == "label" and d < 2 and w.get("layout") == "prefix_lm":
        distance = 0
    block = max(0, distance - 1)
    if w.get("layout") == "prefix_lm" and distance == 1:
        distance = 0
    while len(ids) < block * 128 - 4:
        push(aside(len(parts)))
    push(f"The {topic} log was open. We checked the {noun} page.")
    cutoff = 96 if not distance else distance * 128 - 4
    if preview == "label" and d < 2 and w.get("layout") == "prefix_lm":
        # The same plain lookup is visible to the prefix query and its trailing pool.
        if len(ids) < 42:
            push(aside(len(parts)))
        for person in rng("attendants").sample(PEOPLE, 12):
            if len(ids) >= 76:
                break
            push(
                r.choice(
                    (
                        f"{person} came in.",
                        f"{person} signed in.",
                        f"{person} took notes.",
                        f"{person} waited.",
                        f"{person} looked up.",
                    )
                )
            )
        push(f"Check the {topic} {places[0]} tag.")
    while len(ids) < cutoff:
        push(aside(len(parts)))
    r = rng("primary")
    if s in (7, 8):
        # Two physically independent units. Changing intention cannot alter either sensor.
        output = ("red", "blue")
        links = w.get("links") or (1 if basic else 2 if d == 0 else 3)
        if links not in (1, 2, 3):
            raise ValueError("Bad depth")
        stations = rng("devices").sample(["east", "west", "north", "south", "upper", "lower", "front", "back"], 2)
        options = rng("tags").sample(["gold", "black", "green", "white", "pink", "silver", "yellow", "brown"], 2)
        choices = [rng(f"attempt{j}").randrange(2) ^ int(edit == f"tab{j}") for j in range(2)]
        tags = [options[k] for k in choices]
        goal = rng("goal").randrange(2) ^ int(edit == "goal")
        paths = []
        state = []
        for j, (station, tag) in enumerate(zip(stations, tags)):
            bit = rng(f"binding{j}").randrange(2) ^ int(edit == ("binding" if not j else "remap"))
            rule = rng(f"manual{j}").randrange(2) ^ int(edit == ("manual" if not j else "manual2"))
            material = rng("material").choice(
                [("silk", "iron"), ("wood", "glass"), ("stone", "paper"), ("clay", "steel")]
            )
            traits = rng("traits").choice([("cool", "warm"), ("hard", "soft"), ("thin", "thick"), ("high", "low")])
            pair = material if links > 1 else output[rule:] + output[:rule]
            bridge = (
                (rng("bridge" + str(j)).randrange(2) ^ int(edit == ("bridge" if not j else "bridge2")))
                if links == 3
                else 0
            )
            key = f"tab{j}"
            if missing and not j:
                paths.append([])
                state.append(None)
                continue
            # Both tabs work at either station. Hide neither outcome nor the competing installation.
            entries = [f"{value} gives {pair[bit ^ k]}" for k, value in enumerate(options)]
            rng(f"tab order{j}").shuffle(entries)
            path = [
                fact(key, f"{topic} {station}: {', '.join(entries)}.", old=f"{topic} {station}: panel disconnected.")
            ]
            if links == 3:
                a, b = traits
                lo, hi = material
                if rng("map order" + str(j)).randrange(2):
                    lo, hi = hi, lo
                mapped = dict(zip(material, (traits[bridge], traits[bridge ^ 1]), strict=True))
                path.append(fact(f"map{j}", f"{topic} {station}: {lo} {mapped[lo]}, {hi} {mapped[hi]}.", "semantic"))
            else:
                a, b = pair
            if links > 1:
                left, right = output[rule], output[rule ^ 1]
                if rng("manual order" + str(j)).randrange(2):
                    a, b, left, right = b, a, right, left
                path.append(fact(f"rule{j}", f"{topic} {station}: {a} shows {left}, {b} shows {right}.", "procedural"))
            paths.append(path)
            state.append(bit ^ choices[j] ^ bridge ^ rule)
        rule_count = links
        role_count = 2
        context()
        for j, (station, tag) in enumerate(zip(stations, tags)):
            lead = action_phrase(style, marker, station, tag, noun, output[goal])
            if missing:
                observe("missing", lead, r.choice(("no reading yet", "a delay", "an uncertain result")))
                break
            observe("action", lead, output[state[j]], paths[j], j)
            if s == 8 and not basic or d:
                push(f"The goal changed to {output[goal ^ 1]}. The same indicator still showed {output[state[j]]}.")
                if s == 8 or d == 2:
                    result = "rang" if state[j] != goal else "stayed silent"
                    if not push(f"A chime marked a match with the new goal. It {result}."):
                        raise ValueError("Missing goal consequence")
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
        length = (1, 2, 3 + family % 2, 5 + family % 4, 9 + family % 4)[family % 5]
        if s == 1:
            length = 1
        # Check both prospective names before choosing the intervention. A whole-word
        # comparison alone misses tokens reused at the start of a longer word.
        alias = (s == 9 and d >= 1) or (s == 2 and d == 2)
        # The ordered set of places is itself sampled uniformly. A private sibling
        # can ask for another member while keeping the whole local list unchanged.
        target = int(count > 1 and (edit == "alias" if alias else edit == "place"))
        prompt = name_phrase(style, marker, "river" if alias else places[target], topic)
        retired = rng("retired").choice(
            ("cedar", "willow", "maple", "birch", "spruce", "pine", "oak", "elm", "ash", "juniper")
        )
        if revision:
            push(f"Yesterday the old tag read {retired}. Today the labels were replaced.")
        history = ids + [272] + tok.encode(prompt)

        def occurs(label):
            seq = tok.encode(label)
            return any(history[j : j + len(seq)] == seq for j in range(len(history)))

        for redraws in range(32):
            names = labels(tok, family if not redraws else seed(family, "redraw", redraws), max(2, count), length)
            if not w["memory"] and count > 2 and length > 2:
                # A long label must not stand out from three short distractors.
                for i in range(2, count):
                    for attempt in range(32):
                        candidate = labels(tok, seed(family, "local", i, attempt), 2, length)[0]
                        if candidate not in names[:i]:
                            names[i] = candidate
                            break
            if not (dependent or missing) or not any(map(occurs, names[:2])):
                break
        else:
            raise ValueError("Exhausted collision-free labels")
        names[:2] = order.sample(names[:2], 2)
        if edit == "binding":
            names[0], names[1] = names[1], names[0]
        places = places[:count]
        path = []
        for i, place in enumerate(places):
            if missing and not i:
                if count == 1 and family % 2:
                    for k in order.sample([0, 1], 2):
                        fact(f"claim{k}", f"{topic} {place}: {names[k]}.")
                continue
            text = f"{topic} {place}: {names[i]}."
            old = f"{topic} {place}: {retired}."
            uid = fact("tag" if not i else str(i), text, old=old if not i else None)
            if i == target:
                path.append(uid)
        if alias:
            path.append(fact("alias", f"{topic} river means {places[target]}.", "semantic"))
        if typ == "irrelevant":
            records.clear()
            push(f"At the {noun} we saw the name {names[0]} on the first tag.")
        context()
        if missing:
            observe("missing", prompt, r.choice(("name pending", "no clear name", "another check needed")))
        else:
            observe("name" if s == 2 else "owner", prompt, names[target], path)
    elif s in (4, 6, 12):
        path = []
        if s == 12:
            # Two movements, four plausible assignments. Delay and order are
            # independent of the operations selected for the final observation.
            times = 4 if basic else (8, 6, 4)[d]
            rule_count = 1 if basic else 4
            ops = rng("operators").sample(OPS, 4)
            steps = rng("values").sample((2, 3, 4, 5, 6, 7), 4)
            order_demo = rng("order-demo")
            sequence = (
                [0] * times
                if basic
                else [order_demo.randrange(4) for _ in range(times - 4)] + order_demo.sample(range(4), 4)
            )
            a = rng("pair").randrange(4)
            b = (rng("second-choice").randrange(4) + int(edit == "operator")) % 4
            # Permute only demonstration labels. The observed distances,
            # requested symbols and equality pattern remain identical.
            display = ops.copy()
            if edit in ("assignment", "first_assignment"):
                changed = a if edit == "first_assignment" else b
                spare = next(k for k in range(4) if k not in (a, b))
                display[changed], display[spare] = display[spare], display[changed]
            for j, i in enumerate(sequence):
                push(
                    order_demo.choice(
                        (
                            f"On strip {j + 1}, {marker} tried {display[i]} and moved {steps[i]} steps.",
                            f"The {noun} slid {steps[i]} steps when {marker} called {display[i]}.",
                            f"Move {j + 1} | {display[i]} | {steps[i]} steps.",
                        )
                    )
                )
            if basic:
                observe("rule", f"On a fresh strip {marker} tried {ops[0]} again and moved", f"{steps[0]} steps")
                events[-1] = replace(events[-1], channel="local", support=())
            else:
                lead = (
                    f"Trial | {ops[a]} then {ops[b]} |"
                    if transfer
                    else f"Under {ops[a]} then {ops[b]}, the marker moved"
                )
                first = f"{steps[display.index(ops[a])]} steps"
                last = f"{steps[display.index(ops[b])]} steps"
                prompt = lead + " " + first + (" then" if transfer else " and then")
                base = len(ids) + 1
                observe("movement", prompt, last)
                pos = base + len(tok.encode(lead))
                encoded = tuple(tok.encode(first))
                if ids[pos] == 273 and encoded[0] != 273:
                    pos += 1
                if tuple(ids[pos : pos + len(encoded)]) != encoded:
                    raise ValueError("First movement alignment")
                events.insert(0, Event("rule", pos, encoded, (), "local", cue, 0))
                events[-1] = replace(events[-1], channel="local", mapping=1)
        else:
            links = w.get("links") or (1 if basic else (1, 2, 2)[d] if s == 4 else (2, 3, 3)[d])
            rule_count = links
            route = rng("route").randrange(2) ^ int(edit == "binding")
            pairs = rng("destinations").sample(
                [("square", "circle"), ("top", "base"), ("red", "blue"), ("left", "right")], 3
            )
            if d == 2:
                path.append(fact("change", f"{topic} night: use the reverse of the final sign.", "procedural"))
            for j in range(links):
                pair = pairs[j]
                if not j:
                    if not missing:
                        path.append(fact("0", f"{topic} paper leads to {pair[route]}.", "procedural"))
                else:
                    flip = rng(f"sign{j}").randrange(2) ^ int(edit == f"sign{j}")
                    for side, start in enumerate(pairs[j - 1]):
                        end = pair[side ^ flip]
                        key = str(j) if not side else "spare" + str(j)
                        wording = (
                            f"{topic} {start} leads to {end}."
                            if rng("voice" + key).randrange(2)
                            else f"{topic}: from {start} go to {end}."
                        )
                        uid = fact(key, wording, "procedural")
                        if side == route or (d == 2 and j == links - 1):
                            path.append(uid)
                    route ^= flip
            context()
            source = pair[route ^ int(d == 2)]
            time = " at night" if d == 2 else ""
            prompt = (
                f"Route | {noun} | paper{time} | arrival"
                if transfer
                else f"{marker} checked the {noun} paper trail{time} and listed the destination as"
            )
            if not missing:
                observe("route", prompt, source, path)
        if missing:
            observe("missing", prompt, r.choice(("uncertain", "still unknown", "pending another check")))
    else:
        prompt, answer = _local(s, d, r, noun, edit)
        if s == 0 and not basic and (w.get("delivered") == "recovery" or rng("codes").randrange(2)):
            # Match length and prefix. Edit the requested participant without changing either card.
            who = rng("holders").sample(PEOPLE, 3)
            length = rng("size").randint(1, 4) + 4 * d
            stem = rng("stem").choices("bfgk", k=length - 1)
            codes = [" ".join([*stem, last]) for last in rng("ends").sample("bfgk", 2)]
            chosen = rng("owner").randrange(2) ^ int(edit == "symbol")
            delay = ["", f"{who[2]} checked the {noun}. ", f'{who[2]} read a spare card, "f k". '][d]
            prompt = (
                f'{who[0]} wrote "{codes[0]}". {who[1]} wrote "{codes[1]}". '
                f"{delay}Reading from the same card, {who[chosen]} repeated"
            )
            answer = codes[chosen]
            role_count = 2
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
                reverse = bool(r.randrange(2)) ^ (edit == "relation")
                cue = "after" if reverse else "before"
                prompt = f"{person} arrived {cue} the visitor. The first badge went to"
                answer = "the visitor" if reverse else person
            if s == 10:
                other = r.choice([name for name in PEOPLE if name != person])
                borrower = r.randrange(2) ^ int(edit == "relation")
                prompt = (
                    f"{person} lent a {obj} to {other}." if not borrower else f"{person} borrowed a {obj} from {other}."
                ) + " The lender signed as"
                answer = (person, other)[borrower]
            if s == 11:
                prompt = f'{person} pointed to the {obj}. "I need the'
                answer = obj
        if transfer:
            prompt = f"Entry for {noun} | " + prompt.replace(". ", " | ")
        observe("local", prompt, answer)
    if w["memory"] and (
        not records or typ == "irrelevant" or (s in (7, 8) and links < 3) or (s != 2 and len(records) < 5)
    ):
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
        push(f'{marker} waited. "Could you check the record again?"')
    elif s in (7, 8):
        push(f'{marker} gave the result in one word. "{output[state[1]]}."')
    while (not edit and len(ids) < 1000) or len(ids) < 150:
        if not push(aside(len(parts))):
            break
    text = "\n".join(parts)
    check_text(text)
    if not edit and not 850 <= len(ids) <= 1020:
        raise ValueError("Length failure")
    # Whole-book fit is a V8K construction constraint. The live collator separately
    # enforces the 96-ID limit on every read, including on byte-level test vocabularies.
    if (
        tok.vocab_size == 8192
        and w["memory"]
        and s in (7, 8)
        and sum(len(tok.encode(rec.text)) for rec in records if "disconnected" not in rec.text and rec.key != "spare")
        > 96
    ):
        raise ValueError("Device budget")
    shape = dict(
        label_redraws=redraws,
        preview=preview,
        style=style,
        setting=setting,
        operators=tuple(ops) if s == 12 else None,
        repeat_operator=s == 12 and not basic and a == b,
        attempts=(stations, tags, goal) if s in (7, 8) else None,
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
