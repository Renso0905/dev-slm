"""Deterministic developmental worlds. Training exports contain observations only."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, replace

import numpy as np

from dev_slm.data.collator import CollatedBatch, build_prefix_lm_allow_mask
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.memory.store import HELD_OUT_CHAIN_NODE_WORDS, extract_index_terms

VERSION = "worlds-v1"
FILTER = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
LEVELS = (
    "symbols",
    "discrimination",
    "naming",
    "observable",
    "arbitrary",
    "inverse",
    "composition",
    "function",
    "context",
    "network",
    "analogy",
    "perspective",
    "acquisition",
)


@dataclass(frozen=True)
class Domain:
    noun: str
    goals: tuple[str, str]
    traits: tuple[str, str]


# Each domain is a binary choice in a local convention, never a claim about the real world.
DOMAINS = {
    "train": (
        Domain("kite", ("soar", "land"), ("light", "heavy")),
        Domain("lamp", ("glow", "rest"), ("warm", "cold")),
        Domain("drum", ("beat", "pause"), ("round", "flat")),
        Domain("wagon", ("roll", "halt"), ("loose", "tight")),
    ),
    "development": (
        Domain("lock", ("open", "close"), ("smooth", "rough")),
        Domain("bell", ("ring", "mute"), ("wide", "thin")),
        Domain("wheel", ("turn", "stop"), ("free", "fixed")),
        Domain("boatman", ("sail", "dock"), ("full", "empty")),
    ),
    "confirmation": (
        Domain("loom", ("weave", "unroll"), ("fine", "coarse")),
        Domain("beacon", ("flash", "fade"), ("clear", "dark")),
        Domain("crane", ("lift", "drop"), ("strong", "weak")),
        Domain("flute", ("whistle", "hush"), ("long", "small")),
    ),
}


def check_text(text: str) -> None:
    if not FILTER.is_safe_document(text):
        raise ValueError("Generated world failed the 53-chain filter")


def check_name(name: str) -> None:
    if set(re.findall("[a-z]+", name.lower())) & HELD_OUT_CHAIN_NODE_WORDS:
        raise ValueError("Reserved benchmark entity")


@dataclass(frozen=True)
class Book:
    scope: Scope
    records: tuple[Record, ...]

    def __post_init__(self):
        if len({r.uid for r in self.records}) != len(self.records):
            raise ValueError("Repeated source key")
        for r in self.records:
            check_text(r.text)


@dataclass(frozen=True)
class Experience:
    """Safe input to a future collator. No solved queries, graph edges or correctness fields."""

    level: str
    book: Book
    prefix: str
    continuation: str

    def __post_init__(self):
        if self.book.scope.split != "train" or not self.continuation.strip():
            raise ValueError("Training observations only")
        check_text(self.prefix + self.continuation)
        if any(self.continuation.strip().casefold() in r.text.casefold() for r in self.book.records):
            raise ValueError("Continuation present in evidence")

    def as_batch(self, tokenizer):
        """One isolated prefix-LM row. Supervise only observed continuation IDs and EOS."""
        prefix = tokenizer.encode(self.prefix)
        tail = tokenizer.encode(self.continuation, add_eos=True)
        boundary = len(prefix) + len(tokenizer.reg_ids) - 1
        sequence = np.array(prefix + list(tokenizer.reg_ids) + tail, dtype=np.int64)
        length = len(sequence) - 1
        if length > 128 or not prefix:
            raise ValueError("Use one nonempty prefix and one bounded world per pool")
        labels = np.full((4, length), -100, dtype=np.int64)
        for ahead in range(1, 5):
            labels[ahead - 1, boundary : length + 1 - ahead] = sequence[boundary + ahead :]
        batch = CollatedBatch(
            "prefix_lm",
            sequence[None, :-1],
            labels[None, 0],
            labels[None, 1:],
            len(prefix),
            build_prefix_lm_allow_mask(length, len(prefix)),
        )
        with MemoryManager(tokenizer) as manager:
            manager.publish(self.book.scope, self.book.records)
            read = manager.read(self.book.scope, self.prefix)
            for h in read.hits:
                if any(tuple(sequence[i : i + len(h.ids)]) == h.ids for i in range(len(sequence))):
                    raise ValueError("Source duplicated inside its own window")
            return batch, manager.pack(read)

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True)


@dataclass(frozen=True)
class World:
    scope: Scope
    domain: Domain
    names: tuple[str, str]
    classes: tuple[str, str]
    binding: int
    property_map: int
    rule: int
    goal: int
    order: tuple[int, ...]
    style: int

    def change(self, intervention: str) -> World:
        if intervention == "binding":
            return replace(self, binding=1 - self.binding, scope=replace(self.scope, edition=self.scope.edition + 1))
        if intervention == "goal":
            return replace(self, goal=1 - self.goal)
        if intervention == "order":
            order = tuple(1 - i if i in (0, 1) else i for i in self.order)
            return replace(self, order=order)
        if intervention == "wording":
            return replace(self, style=1 - self.style)
        if intervention == "original":
            return self
        raise ValueError(intervention)

    def book(self) -> Book:
        d = self.domain
        rows = []
        for i, name in enumerate(self.names):
            label = self.classes[i ^ self.binding]
            text = {
                "train": f"The {d.noun} tag {name} is a {label}.",
                "development": f"{name} is a {label} for the {d.noun}.",
                "confirmation": f"At the {d.noun}, {name} belongs to {label}.",
            }[self.scope.split]
            rows.append(Record("scene", str(i), "episodic", text, "observations", version=self.scope.edition))
        for i, label in enumerate(self.classes):
            trait = d.traits[i ^ self.property_map]
            text = {
                "train": f"Every {label} feels {trait}.",
                "development": f"A {label} is {trait}.",
                "confirmation": f"The {label} kind is always {trait}.",
            }[self.scope.split]
            rows.append(Record("facts", str(i), "semantic", text, "catalog"))
        for i, action in enumerate(d.goals):
            trait = d.traits[i ^ self.rule]
            text = {
                "train": f"To {action}, pick a {trait} tag.",
                "development": f"Use a {trait} tag to {action}.",
                "confirmation": f"Only {trait} tags let you {action}.",
            }[self.scope.split]
            rows.append(Record("manual", str(i), "procedural", text, "guide"))
        return Book(self.scope, tuple(rows[i] for i in self.order))

    @property
    def query(self):
        d = self.domain
        action = d.goals[self.goal]
        if self.style:
            return f"Which tag lets the {d.noun} {action}?"
        return f"The {d.noun} must {action}. Which tag should I use?"


class WorldGenerator:
    """Split is fixed before choosing names, events, wording or counterfactuals."""

    def __init__(self, seed: int, split: str = "development"):
        if split not in DOMAINS:
            raise ValueError(split)
        self.seed = seed
        self.split = split

    def rng(self, domain: int, index: int, stream: str) -> random.Random:
        key = f"{VERSION}/{self.split}/{self.seed}/{domain}/{index}/{stream}"
        return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest(), "big"))

    def names(self, domain: int, index: int, count: int, size: int = 3) -> tuple[str, ...]:
        # Different consonant prefixes keep even the shortest nonce names apart across splits.
        if not 1 <= count <= 24 or not 3 <= size <= 24:
            raise ValueError("Invalid number or length of invented names")
        initials = {"train": "bfgk", "development": "djmp", "confirmation": "nrvz"}[self.split]
        rng = self.rng(domain, index, f"names-{size}")
        result = []
        while len(result) < count:
            word = rng.choice(initials) + "".join(
                rng.choice("aeiou" if i % 2 else "bcdfgklmnprstvxz") for i in range(1, size)
            )
            if (
                word not in result
                and word not in HELD_OUT_CHAIN_NODE_WORDS
                and extract_index_terms(word)
                and word not in {"tag", "use", "you", "has", "may", "can", "did", "red", "new", "end", "let", "per"}
            ):
                result.append(word)
        return tuple(result)

    def world(self, domain: int, index: int) -> World:
        if domain not in range(4) or index < 0:
            raise ValueError("Invalid world address")
        rng = self.rng(domain, index, "structure")
        scope = Scope(f"{VERSION}-{self.split}-{self.seed}-{domain}-{index}", self.split)
        a, b, c, d = self.names(domain, index, 4)
        spec = DOMAINS[self.split][domain]
        for label in (a, b, c, d, spec.noun, *spec.goals, *spec.traits):
            check_name(label)
        binding, prop, goal = (rng.randrange(2) for _ in range(3))
        # Paired indices counterbalance the action. Neither the index nor the graph enters the prompt.
        side = (index % 2) ^ self.rng(domain, index // 2, "side").randrange(2)
        return World(
            scope,
            spec,
            (a, b),
            (c, d),
            binding,
            prop,
            side ^ binding ^ prop ^ goal,
            goal,
            tuple(rng.sample(range(6), 6)),
            rng.randrange(2),
        )

    def experience(self, index: int, level: int, domain: int = 0) -> Experience:
        if self.split != "train" or level not in range(len(LEVELS)):
            raise ValueError("Choose a training world and a level from 0 through 12")
        w = self.world(domain, index)
        a, b = w.names
        x, y = w.classes
        noun = w.domain.noun
        label = self.names(domain, index, 1, 4 + 2 * (index % 5))[0]
        # The observed event is the only target. No generated inverse, chain answer or correct action.
        local = {
            0: (f'I heard "{label}". I echoed the sound.', f' "{label}."'),
            3: (f"{a} rang twice. {b} rang once.", f" {a} rang twice again."),
            5: (f"{a} arrived ahead of {x}.", f" {x} waved from the doorway."),
            6: (f"{a} walked ahead of {x}. {x} walked ahead of {b}.", f" {b} carried a map."),
            10: (f"{a} guides {x} along a path.", f" At the river, {b} guides {y} along a stream."),
            11: (f'{a} said, "I am at the mill." {b} stayed home.', f' {b} wrote, "I am home."'),
        }
        rng = self.rng(domain, index, "experience")
        if level not in local:
            book = w.book()
            # Consequences follow attempted actions. Never supply a solved choice or inferred relation.
            person = rng.randrange(2)
            owner = w.names[person]
            mark = w.classes[person ^ w.binding]
            goal = w.domain.goals[w.goal]
            outcome = "lit up" if (person ^ w.binding ^ w.property_map) == (w.goal ^ w.rule) else "stayed dark"
            if level == 1:
                book = Book(w.scope, tuple(r for r in book.records if r.collection == "episodic"))
                prefix = f"I checked both tags. The one named {owner} carried the mark"
                continuation = f" {mark}. I set it down."
            elif level == 2:
                book = Book(w.scope, (Record("scene", "tag", "episodic", f"The {noun} is called {label}.", "log"),))
                prefix = f"I called the {noun} by name."
                continuation = f' "{label}!" I called.'
            elif level == 4:
                prefix = f"I checked the log for {owner} at the {noun}. The mark read"
                continuation = f" {mark}. I closed the log."
            elif level == 7:
                prefix = f"I tried {owner} at the {noun} to {goal}. The success lamp"
                continuation = f" {outcome}. I recorded the result."
            elif level == 8:
                previous = "lit up" if outcome == "stayed dark" else "stayed dark"
                prefix = (
                    f"I used {owner} to {w.domain.goals[1 - w.goal]} at the {noun}. The lamp {previous}. "
                    f"I kept the tag and tried to {goal}. The lamp"
                )
                continuation = f" {outcome}. I ended the round."
            elif level == 9:
                alias = self.names(domain, index, 1, 5)[0]
                book = Book(
                    w.scope, book.records + (Record("observed", "alias", "episodic", f"{alias} names {owner}.", "log"),)
                )
                prefix = f"I looked up the tag called {alias}. Its mark read"
                continuation = f" {mark}. I put it back."
            else:
                steps = 1 + rng.randrange(4)
                book = Book(
                    w.scope,
                    (Record("guide", "move", "procedural", f"Here {label} means move {steps} steps.", "instructions"),),
                )
                prefix = f"I tried {label} once and moved"
                continuation = f" {steps} steps. My turn ended."
        else:
            book = Book(w.scope, ())
            prefix, continuation = local[level]
        intro = rng.choice(["", "In my notes, I wrote this. ", "Here is what happened. ", "At noon, we began. "])
        return Experience(LEVELS[level], book, intro + prefix, continuation)


def training_stream(seed: int, count: int):
    """Finite, reproducible development preview. Consumption never launches an optimizer."""
    gen = WorldGenerator(seed, "train")
    for i in range(count):
        yield gen.experience(i, i % len(LEVELS), (i // len(LEVELS)) % 4)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--count", type=int, default=52)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Choose a positive row count")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as output:
        for experience in training_stream(args.seed, args.count):
            output.write(experience.to_json() + "\n")
    print(f"Wrote {args.count} observation rows. No model loaded.")
