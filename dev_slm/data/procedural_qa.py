"""Zero-leakage procedural Plain-English Reading Comprehension & Q&A generator.

Generates diverse Passage / Question / Answer training documents over ordinary non-benchmark
names, objects, places, and relations strictly disjoint from all 6 entailment-lab suites
and all 53 held-out entailment chains. Covers:
1. Single-fact extraction (Who / What / Where / Which)
2. 2-hop chaining in plain English
3. Plain-English opposites
4. Plain-English qualitative & numeric comparisons
5. Plain-English counting (list & additive/total)
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable
from dataclasses import dataclass

from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_relations import collect_entailment_lab_banned_words

_ALPHA_RE = re.compile(r"[A-Za-z]+")

_CANDIDATE_NAMES: tuple[str, ...] = (
    "Toby",
    "Milo",
    "Clara",
    "Bram",
    "Zara",
    "Felix",
    "Vera",
    "Owen",
    "Gideon",
    "Sylvie",
    "Rowan",
    "Maren",
    "Pippin",
    "Orin",
    "Tamsin",
    "Corbin",
    "Lina",
    "Hector",
    "Daria",
    "Jonas",
    "Nadia",
    "Caleb",
    "Freya",
    "Elena",
    "Arthur",
    "Iris",
    "Julian",
    "Hannah",
    "Simon",
    "Beatrice",
)

_CANDIDATE_OBJECTS: tuple[str, ...] = (
    "lantern",
    "satchel",
    "goblet",
    "chalice",
    "spindle",
    "mallet",
    "pulley",
    "pendant",
    "locket",
    "parchment",
    "scroll",
    "quill",
    "flask",
    "carafe",
    "barrel",
    "crate",
    "hammock",
    "banner",
    "anchor",
    "astrolabe",
    "pendulum",
    "sundial",
    "hourglass",
    "journal",
    "padlock",
    "cauldron",
    "compass",
    "flask",
    "lute",
    "oboe",
    "lantern",
    "basket",
    "hamper",
    "clasp",
    "brooch",
    "ledger",
    "chest",
    "pouch",
    "jar",
    "pitcher",
)

_CANDIDATE_CONTAINERS: tuple[str, ...] = (
    "chest",
    "crate",
    "barrel",
    "satchel",
    "pouch",
    "hamper",
    "jar",
    "drawer",
    "trunk",
    "locker",
)

_CANDIDATE_PLACES: tuple[str, ...] = (
    "canyon",
    "glacier",
    "meadow",
    "prairie",
    "tundra",
    "lagoon",
    "estuary",
    "summit",
    "ridge",
    "cavern",
    "grotto",
    "plateau",
    "island",
    "citadel",
    "fortress",
    "pavilion",
    "gazebo",
    "chapel",
    "tavern",
    "mill",
    "granary",
    "foundry",
    "quay",
    "lighthouse",
    "observatory",
    "courtyard",
    "workshop",
    "greenhouse",
    "cellar",
    "attic",
    "pier",
    "cove",
    "headland",
)

_CANDIDATE_TOWNS: tuple[str, ...] = (
    "Korvale",
    "Brindle",
    "Halwick",
    "Tarrow",
    "Fenwick",
    "Vernal",
    "Alderford",
    "Cresthaven",
    "Larkspur",
    "Oakhaven",
    "Bramwell",
    "Thornton",
    "Marlow",
    "Kestrelton",
    "Mirebrook",
    "Stonemoor",
)

_CANDIDATE_ANIMALS: tuple[str, ...] = (
    "otter",
    "badger",
    "falcon",
    "heron",
    "weasel",
    "marmot",
    "ferret",
    "beaver",
    "osprey",
    "puffin",
    "iguana",
    "gecko",
    "trout",
    "walrus",
    "bobcat",
    "coyote",
    "alpaca",
    "donkey",
    "canary",
    "magpie",
    "pelican",
    "lobster",
    "shrimp",
    "beetle",
    "cricket",
    "mantis",
    "hornet",
    "panther",
    "jackal",
    "sparrow",
    "kestrel",
    "greyhound",
)

_CANDIDATE_MATERIALS: tuple[str, ...] = (
    "copper",
    "pewter",
    "bronze",
    "brass",
    "iron",
    "cedar",
    "willow",
    "birch",
    "spruce",
    "linen",
    "velvet",
    "burlap",
    "hemp",
    "granite",
    "basalt",
    "marble",
    "quartz",
    "ivory",
)

_CANDIDATE_COLORS: tuple[str, ...] = (
    "crimson",
    "violet",
    "scarlet",
    "emerald",
    "ivory",
    "indigo",
    "ochre",
    "amber",
    "cobalt",
    "teal",
    "coral",
    "turquoise",
)

_CANDIDATE_TREES_PLANTS: tuple[str, ...] = (
    "cedar",
    "willow",
    "birch",
    "spruce",
    "juniper",
    "thistle",
    "orchid",
    "fern",
    "moss",
    "heather",
    "chamomile",
    "lavender",
    "peppermint",
    "basil",
    "rosemary",
)

_CANDIDATE_ATTRIBUTES: tuple[str, ...] = (
    "brisk",
    "nimble",
    "lucid",
    "vivid",
    "sturdy",
    "keen",
    "placid",
    "crisp",
    "glossy",
    "dense",
    "prompt",
    "steep",
    "shallow",
    "hollow",
    "mellow",
    "savory",
    "ornate",
    "ample",
    "rigid",
    "opaque",
    "steady",
    "humble",
    "thrifty",
    "candid",
    "cheerful",
    "eager",
    "serene",
    "polished",
    "rustic",
    "lively",
    "speckled",
    "weathered",
    "carved",
    "woven",
)

_CANDIDATE_OPPOSITE_PAIRS: tuple[tuple[str, str], ...] = (
    ("brisk", "sluggish"),
    ("nimble", "clumsy"),
    ("lucid", "hazy"),
    ("vivid", "muted"),
    ("sturdy", "frail"),
    ("keen", "blunt"),
    ("placid", "rowdy"),
    ("crisp", "soggy"),
    ("glossy", "matte"),
    ("dense", "sparse"),
    ("prompt", "tardy"),
    ("opaque", "clear"),
    ("steady", "wobbly"),
    ("humble", "boastful"),
    ("thrifty", "lavish"),
    ("candid", "sly"),
    ("cheerful", "gloomy"),
    ("eager", "weary"),
    ("serene", "tense"),
    ("steep", "gentle"),
)

_PET_NAMES: tuple[str, ...] = (
    "Bramble",
    "Pebble",
    "Ripple",
    "Cobalt",
    "Thistle",
    "Cinder",
    "Flicker",
    "Saffron",
    "Nutmeg",
    "Sorrel",
    "Wrenly",
    "Tansy",
)

_NUMBER_WORDS: dict[int, str] = {
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
}


@dataclass(frozen=True)
class PlainEnglishQAConfig:
    """Configuration for zero-leakage Plain-English Reading Comprehension & Q&A generation."""

    seed: int = 101
    multi_question_prob: float = 0.35
    omit_passage_header_prob: float = 0.25
    sentence_answer_prob: float = 0.28


class PlainEnglishQAGenerator:
    """Generates clean, zero-leakage Passage / Question / Answer prose over disjoint words."""

    def __init__(
        self,
        cfg: PlainEnglishQAConfig | None = None,
        *,
        banned_words: Iterable[str] | None = None,
    ) -> None:
        self.cfg = cfg or PlainEnglishQAConfig()
        self._rng = random.Random(self.cfg.seed)
        self._leak_filter = ZeroLeakageParaphraseFilter()

        raw_banned = (
            {w.lower() for w in banned_words}
            if banned_words is not None
            else set(collect_entailment_lab_banned_words())
        )
        for ch in HELD_OUT_CHAIN_SPECS:
            for node in ch.nodes:
                raw_banned.update(w.lower() for w in _ALPHA_RE.findall(node))
        self.banned_words = frozenset(raw_banned)

        def _clean(pool: tuple[str, ...]) -> tuple[str, ...]:
            seen: list[str] = []
            seen_low: set[str] = set()
            for w in pool:
                low = w.lower()
                if low not in self.banned_words and low not in seen_low:
                    seen.append(w)
                    seen_low.add(low)
            return tuple(seen)

        self.names = _clean(_CANDIDATE_NAMES)
        self.objects = _clean(_CANDIDATE_OBJECTS)
        self.containers = _clean(_CANDIDATE_CONTAINERS)
        self.places = _clean(_CANDIDATE_PLACES)
        self.towns = _clean(_CANDIDATE_TOWNS)
        self.animals = _clean(_CANDIDATE_ANIMALS)
        self.materials = _clean(_CANDIDATE_MATERIALS)
        self.colors = _clean(_CANDIDATE_COLORS)
        self.plants = _clean(_CANDIDATE_TREES_PLANTS)
        self.attributes = _clean(_CANDIDATE_ATTRIBUTES)
        self.pet_names = _clean(_PET_NAMES)
        self.opposite_pairs = tuple(
            (a, b)
            for a, b in _CANDIDATE_OPPOSITE_PAIRS
            if a.lower() not in self.banned_words and b.lower() not in self.banned_words
        )
        if min(len(self.names), len(self.objects), len(self.places), len(self.animals), len(self.opposite_pairs)) < 8:
            raise RuntimeError("Insufficient disjoint words for PlainEnglishQAGenerator")

    def _format_passage(self, sentences: list[str]) -> str:
        body = " ".join(sentences)
        if self._rng.random() < self.cfg.omit_passage_header_prob:
            return body
        return f"Passage: {body}"

    def _format_qa(self, qa_pairs: list[tuple[str, str, str]]) -> str:
        """Format 1-2 (question, concise_ans, full_sent_ans) pairs cleanly."""
        blocks: list[str] = []
        for q_text, short_ans, full_ans in qa_pairs:
            ans = full_ans if (full_ans and self._rng.random() < self.cfg.sentence_answer_prob) else short_ans
            blocks.append(f"Question: {q_text}\nAnswer: {ans}")
        return "\n".join(blocks)

    def _gen_single_fact_qa(self) -> str:
        p1, p2, p3 = self._rng.sample(self.names, 3)
        o1, o2, o3 = self._rng.sample(self.objects, 3)
        l1, l2, l3 = self._rng.sample(self.places, 3)
        m1, m2 = self._rng.sample(self.materials, 2)
        c1, c3 = self._rng.sample(self.colors, 2)

        if self._rng.random() < 0.30:
            # Multi-attribute conjunctive discrimination ("Which animal/object is both X and Y?").
            a1, a2, a3, a4 = self._rng.sample(self.attributes, 4)
            an1, an2, an3 = self._rng.sample(self.animals, 3)
            sents = [
                f"Three creatures rested beside the {l1}.",
                f"The {an1} is {a1} and {a2}.",
                f"The {an2} is {a1} and {a3}.",
                f"The {an3} is {a4} and {a2}.",
            ]
            self._rng.shuffle(sents[1:])
            q1 = (
                f"Which creature beside the {l1} is both {a1} and {a2}?",
                an1,
                f"The {an1} is both {a1} and {a2}.",
            )
            q2 = (
                f"Which creature is both {a1} and {a3}?",
                an2,
                f"The {an2} is both {a1} and {a3}.",
            )
            pairs = [q1, q2] if self._rng.random() < self.cfg.multi_question_prob else [q1]
            return f"{self._format_passage(sents)}\n{self._format_qa(pairs)}"

        sents = [
            f"{p1} carried a {c1} {o1} up to the {l1}.",
            f"Meanwhile, {p2} stayed by the {l2} holding a {m2} {o2}.",
            f"Before dusk, {p3} placed a {c3} {o3} beside the {m1} {l3}.",
        ]
        self._rng.shuffle(sents)
        candidates = [
            (
                f"Who carried the {c1} {o1} up to the {l1}?",
                p1,
                f"{p1} carried the {c1} {o1} up to the {l1}.",
            ),
            (
                f"What did {p2} hold by the {l2}?",
                f"{m2} {o2}",
                f"{p2} held a {m2} {o2} by the {l2}.",
            ),
            (
                f"Where did {p3} place the {c3} {o3}?",
                f"beside the {m1} {l3}",
                f"{p3} placed it beside the {m1} {l3}.",
            ),
            (
                f"What color was the {o1} that {p1} carried?",
                c1,
                f"The {o1} was {c1}.",
            ),
        ]
        self._rng.shuffle(candidates)
        n_q = 2 if self._rng.random() < self.cfg.multi_question_prob else 1
        return f"{self._format_passage(sents)}\n{self._format_qa(candidates[:n_q])}"

    def _gen_two_hop_qa(self) -> str:
        variant = self._rng.randrange(4)
        if variant == 0:
            p1, p2, p3 = self._rng.sample(self.names, 3)
            o1, o2 = self._rng.sample(self.objects, 2)
            c1, c2 = self._rng.sample(self.colors, 2)
            l1, l2 = self._rng.sample(self.places, 2)
            sents = [
                f"{p1} handed a {c1} {o1} to {p2} outside the {l2}.",
                f"Later that afternoon, {p2} carried that {c1} {o1} into the {l1}.",
                f"Earlier, {p3} had left a {c2} {o2} on the steps of the {l2}.",
            ]
            self._rng.shuffle(sents)
            q1 = (
                f"Where did {p1}'s {c1} {o1} end up?",
                f"in the {l1}",
                f"{p1}'s {c1} {o1} ended up in the {l1}.",
            )
            q2 = (
                f"Who carried {p1}'s {c1} {o1} into the {l1}?",
                p2,
                f"{p2} carried it into the {l1}.",
            )
            pairs = [q1, q2] if self._rng.random() < self.cfg.multi_question_prob else [q1]
            return f"{self._format_passage(sents)}\n{self._format_qa(pairs)}"

        if variant == 1:
            m1, m2 = self._rng.sample(self.materials, 2)
            ct1, ct2 = self._rng.sample(self.containers, 2)
            c1 = self._rng.choice(self.colors)
            o1, o2 = self._rng.sample([o for o in self.objects if o not in (ct1, ct2)], 2)
            l1 = self._rng.choice(self.places)
            sents = [
                f"A sturdy {m1} {ct1} sits on a shelf in the {l1}.",
                f"Inside that {m1} {ct1} rests a {m2} {ct2}.",
                f"Hidden in the {m2} {ct2} is a {c1} {o1}, while a {o2} leans against the wall.",
            ]
            self._rng.shuffle(sents)
            q1 = (
                f"What is hidden in the {m1} {ct1}'s {ct2}?",
                f"{c1} {o1}",
                f"A {c1} {o1} is hidden there.",
            )
            q2 = (
                f"Where is the {m1} {ct1} kept?",
                f"in the {l1}",
                f"It is kept in the {l1}.",
            )
            pairs = [q1, q2] if self._rng.random() < self.cfg.multi_question_prob else [q1]
            return f"{self._format_passage(sents)}\n{self._format_qa(pairs)}"

        if variant == 2:
            p1, p2, p3 = self._rng.sample(self.names, 3)
            an1, an2 = self._rng.sample(self.animals, 2)
            pn1, pn2 = self._rng.sample(self.pet_names, 2)
            adj1 = self._rng.choice(self.attributes)
            sents = [
                f"{p1} rescued a {adj1} {an1} beside the creek and gave it to {p2}.",
                f"{p2} happily named the {an1} {pn1}.",
                f"Nearby, {p3} adopted a spotted {an2} and named it {pn2}.",
            ]
            self._rng.shuffle(sents)
            q1 = (
                f"What did {p2} name {p1}'s {an1}?",
                pn1,
                f"{p2} named the {an1} {pn1}.",
            )
            return f"{self._format_passage(sents)}\n{self._format_qa([q1])}"

        t1, t2, t3 = self._rng.sample(self.towns, 3)
        c1, c2 = self._rng.sample(self.colors, 2)
        pl1, pl2 = self._rng.sample(self.plants, 2)
        sents = [
            f"The morning ferry from {t1} sails directly to {t2}.",
            f"Travelers visit {t2} for its {c1} {pl1} gardens.",
            f"Meanwhile, the cart from {t3} delivers {c2} {pl2} bundles.",
        ]
        self._rng.shuffle(sents)
        q1 = (
            f"What kind of gardens is the ferry destination from {t1} known for?",
            f"{c1} {pl1}",
            f"It is known for {c1} {pl1} gardens.",
        )
        return f"{self._format_passage(sents)}\n{self._format_qa([q1])}"

    def _gen_opposite_qa(self) -> str:
        (a1, b1), (a2, b2) = self._rng.sample(self.opposite_pairs, 2)
        p1, p2 = self._rng.sample(self.names, 2)
        l1 = self._rng.choice(self.places)
        o1, o2 = self._rng.sample(self.objects, 2)

        if self._rng.random() < 0.55:
            sents = [
                f"Near the {l1}, {p1} lifted a {a1} {o1}, whereas {p2} found a {b1} {o2}.",
                f"Everyone noticed that {b1} felt completely the opposite of {a1}.",
                f"By contrast, the {a2} trail stayed dry.",
            ]
            self._rng.shuffle(sents)
            if self._rng.random() < 0.5:
                q_tuple = (
                    f"Which word in the passage means the opposite of {a1}?",
                    b1,
                    f"The opposite of {a1} is {b1}.",
                )
            else:
                q_tuple = (
                    f"Which word in the passage means the opposite of {b1}?",
                    a1,
                    f"The opposite of {b1} is {a1}.",
                )
            return f"{self._format_passage(sents)}\n{self._format_qa([q_tuple])}"

        # 2-step state reversal in plain English.
        sents = [
            f"At dawn the wind across the {l1} felt {a1}.",
            f"By midday, the breeze shifted to become {b1}, the opposite of {a1}.",
            f"After sunset, the wind became the opposite of {b1} once more.",
        ]
        q_tuple = (
            "How did the wind feel after sunset?",
            a1,
            f"After sunset, the wind felt {a1} again.",
        )
        return f"{self._format_passage(sents)}\n{self._format_qa([q_tuple])}"

    def _gen_comparison_qa(self) -> str:
        if self._rng.random() < 0.55:
            # Qualitative 3-item chain in natural prose.
            pl1, pl2, pl3 = self._rng.sample(self.plants, 3)
            l1 = self._rng.choice(self.places)
            rel_kind = self._rng.randrange(2)
            if rel_kind == 0:
                sents = [
                    f"Along the sunny ridge above the {l1}, the {pl1} grows taller than the {pl2}.",
                    f"In the same soil, the {pl2} grows taller than the {pl3}.",
                ]
                self._rng.shuffle(sents)
                q1 = (
                    "Which plant grows the tallest along the ridge?",
                    pl1,
                    f"The {pl1} grows the tallest.",
                )
                q2 = (
                    f"Which plant grows shorter than the {pl2}?",
                    pl3,
                    f"The {pl3} grows shorter than the {pl2}.",
                )
            else:
                an1, an2, an3 = self._rng.sample(self.animals, 3)
                sents = [
                    f"Across the grassy {l1}, the {an1} runs faster than the {an2}.",
                    f"Along the same path, the {an2} runs faster than the {an3}.",
                ]
                self._rng.shuffle(sents)
                q1 = (
                    "Which creature runs the fastest across the terrain?",
                    an1,
                    f"The {an1} runs the fastest.",
                )
                q2 = (
                    f"Which creature runs slower than the {an2}?",
                    an3,
                    f"The {an3} runs slower than the {an2}.",
                )
            pairs = [q1, q2] if self._rng.random() < self.cfg.multi_question_prob else [q1]
            return f"{self._format_passage(sents)}\n{self._format_qa(pairs)}"

        # Numeric comparison over 3 people.
        p1, p2, p3 = self._rng.sample(self.names, 3)
        nums = sorted(self._rng.sample(range(3, 19), 3))
        lo_n, mid_n, hi_n = nums[0], nums[1], nums[2]
        unit = self._rng.choice(("miles", "coins", "pounds", "minutes"))
        if unit == "miles":
            lines = [f"{p1} walked {hi_n} miles", f"{p2} walked {mid_n} miles", f"{p3} walked {lo_n} miles"]
            q_hi = ("Who walked the farthest?", p1, f"{p1} walked {hi_n} miles, the farthest.")
            q_lo = (f"Who walked fewer miles than {p2}?", p3, f"{p3} walked fewer miles than {p2}.")
        elif unit == "coins":
            lines = [f"{p1} saved {hi_n} coins", f"{p2} saved {mid_n} coins", f"{p3} saved {lo_n} coins"]
            q_hi = ("Who saved the most coins?", p1, f"{p1} saved the most coins.")
            q_lo = (f"Who saved fewer coins than {p2}?", p3, f"{p3} saved fewer coins than {p2}.")
        elif unit == "pounds":
            lines = [
                f"{p1}'s crate weighs {hi_n} pounds",
                f"{p2}'s crate weighs {mid_n} pounds",
                f"{p3}'s crate weighs {lo_n} pounds",
            ]
            q_hi = ("Whose crate is the heaviest?", p1, f"{p1}'s crate is the heaviest.")
            q_lo = (f"Whose crate weighs less than {p2}'s?", p3, f"{p3}'s crate weighs less.")
        else:
            lines = [
                f"{p1} practiced for {hi_n} minutes",
                f"{p2} practiced for {mid_n} minutes",
                f"{p3} practiced for {lo_n} minutes",
            ]
            q_hi = ("Who practiced the longest?", p1, f"{p1} practiced the longest.")
            q_lo = (f"Who practiced for fewer minutes than {p2}?", p3, f"{p3} practiced less.")
        self._rng.shuffle(lines)
        sents = [f"{lines[0]}, {lines[1]}, and {lines[2]}."]
        pairs = [q_hi, q_lo] if self._rng.random() < self.cfg.multi_question_prob else [q_hi]
        return f"{self._format_passage(sents)}\n{self._format_qa(pairs)}"

    def _gen_counting_qa(self) -> str:
        p1, p2 = self._rng.sample(self.names, 2)
        variant = self._rng.randrange(3)
        if variant == 0:
            # List counting (3..6 distinct items).
            k = self._rng.randint(3, 6)
            objs = self._rng.sample(self.objects, k)
            mat = self._rng.choice(self.materials)
            l1 = self._rng.choice(self.places)
            items_str = ", ".join(f"a {o}" for o in objs[:-1]) + f", and a {objs[-1]}"
            sents = [
                f"Before heading to the {l1}, {p1} packed {items_str} into a {mat} satchel.",
                f"Meanwhile, {p2} stayed behind to sweep the porch.",
            ]
            ans_str = _NUMBER_WORDS[k] if self._rng.random() < 0.45 else str(k)
            q1 = (
                f"How many items did {p1} pack into the {mat} satchel?",
                ans_str,
                f"{p1} packed {ans_str} items.",
            )
            return f"{self._format_passage(sents)}\n{self._format_qa([q1])}"

        if variant == 1:
            # Additive counting of one item type across two moments.
            n1 = self._rng.randint(2, 6)
            n2 = self._rng.randint(2, 6)
            tot = n1 + n2
            obj = self._rng.choice(["pebbles", "jars", "spindles", "scrolls", "lanterns", "goblets"])
            if obj in self.banned_words or obj.rstrip("s") in self.banned_words:
                obj = "pebbles"
            l1 = self._rng.choice(self.places)
            sents = [
                f"In the morning, {p1} gathered {n1} {obj} along the edge of the {l1}.",
                f"After lunch, {p1} found {n2} more {obj} nearby, while {p2} sketched maps.",
            ]
            ans_str = _NUMBER_WORDS[tot] if (tot in _NUMBER_WORDS and self._rng.random() < 0.4) else str(tot)
            q1 = (
                f"How many {obj} did {p1} gather in total?",
                ans_str,
                f"{p1} gathered {ans_str} {obj} in total.",
            )
            return f"{self._format_passage(sents)}\n{self._format_qa([q1])}"

        # Shelf inventory counting (either specific item or sum).
        n1, n2, n3 = self._rng.sample(range(2, 7), 3)
        o1, o2, o3 = self._rng.sample(("lanterns", "goblets", "flasks", "scrolls", "crystals", "pulleys"), 3)
        m1 = self._rng.choice(self.materials)
        sents = [
            f"On the {m1} shelf stood {n1} {o1}, {n2} {o2}, and {n3} {o3}.",
            f"{p1} dusted every item carefully before sunset.",
        ]
        if self._rng.random() < 0.55:
            ans_str = _NUMBER_WORDS[n2] if self._rng.random() < 0.4 else str(n2)
            q_tuple = (
                f"How many {o2} stood on the {m1} shelf?",
                ans_str,
                f"There were {ans_str} {o2} on the shelf.",
            )
        else:
            tot = n1 + n2 + n3
            ans_str = _NUMBER_WORDS[tot] if (tot in _NUMBER_WORDS and self._rng.random() < 0.35) else str(tot)
            q_tuple = (
                f"How many items stood on the {m1} shelf altogether?",
                ans_str,
                f"There were {ans_str} items altogether.",
            )
        return f"{self._format_passage(sents)}\n{self._format_qa([q_tuple])}"

    def generate_doc(self) -> str:
        """Generate one zero-leakage Plain-English Reading Comprehension & Q&A document."""
        for _ in range(16):
            kind = self._rng.choices(
                ("single_fact", "two_hop", "opposite", "comparison", "counting"),
                weights=(0.25, 0.25, 0.17, 0.17, 0.16),
                k=1,
            )[0]
            if kind == "single_fact":
                doc = self._gen_single_fact_qa()
            elif kind == "two_hop":
                doc = self._gen_two_hop_qa()
            elif kind == "opposite":
                doc = self._gen_opposite_qa()
            elif kind == "comparison":
                doc = self._gen_comparison_qa()
            else:
                doc = self._gen_counting_qa()

            if self._leak_filter.is_safe_document(doc):
                return doc
        raise RuntimeError("Failed to generate a zero-leakage Plain-English Q&A document.")

    def iter_docs(self, count: int | None = None) -> Iterable[str]:
        """Yield `count` documents (or infinite stream if count is None)."""
        emitted = 0
        while count is None or emitted < count:
            yield self.generate_doc()
            emitted += 1
