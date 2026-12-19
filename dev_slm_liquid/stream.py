"""Synthetic transition logs. Only the visible record renderer creates event metadata."""

import re
from copy import copy
from dataclasses import dataclass, replace
from random import Random

from dev_slm.data.development_stream import Observation, collate, observation
from dev_slm.data.worlds import DOMAINS, Book, check_text
from dev_slm.memory.library import Scope
from dev_slm.train.development import digest, seed
from dev_slm.train.trainer import development_loss as base_loss

from .contexts import Event
from .scan import Row


def subject_span(tok, text, ids, start, end):
    """Map an observed noun to the same filtered positions used by the cell."""
    left, right = tok.encode(text[:start].rstrip()), tok.encode(text[:end])
    if ids[: len(left)] != left or ids[: len(right)] != right:
        raise ValueError("Unstable subject boundary")
    return sum(i >= 16 for i in left), sum(i >= 16 for i in right)


@dataclass(frozen=True)
class ObservationText:
    """A completed external observation. Unrecognized text gets no fabricated outcome."""

    text: str
    categories: tuple[str, ...] = ()

    def encode(self, tok, uid, *, allow_correction=False):
        check_text(self.text)
        ids = tok.encode(self.text)
        if not ids or len(ids) > 1024 or any(i < 16 and i != 11 for i in ids):
            raise ValueError("Empty, overlong or control-bearing observation")
        # Corrections require an explicit authorized revision. A sentence cannot grant authority.
        parsed = re.fullmatch(
            r"(?P<cue>[\w-]+) panel\. (?P<correct>Correction\. )?At the (?P<obj>[\w-]+), "
            r"(?:to light the indicator )?I press "
            r"(?P<button>[\w-]+)\nThe indicator is (?P<label>[\w-]+)\n?",
            self.text,
        )
        if not parsed or parsed["correct"] and not allow_correction:
            return ids, Event(uid, 0, len(ids))
        cue = tok.encode(parsed["cue"])
        if not cue or ids[: len(cue)] != cue:
            raise ValueError("Unstable cue tokens")
        label = parsed["label"]
        if self.categories:
            outcome = label if label in self.categories else None
        else:
            outcome = {"on": True, "off": False}.get(label)
        return ids, Event(
            uid,
            0,
            len(ids),
            len(cue),
            parsed["obj"],
            parsed["button"],
            "indicator",
            outcome,
            categories=self.categories,
            subject=subject_span(tok, self.text, ids, *parsed.span("obj")),
            action_span=subject_span(tok, self.text, ids, *parsed.span("button")),
            correction=bool(parsed["correct"]),
        )


@dataclass(frozen=True)
class Reading:
    panel: str
    device: str
    button: str
    lit: bool
    demonstration: bool = False
    correction: bool = False

    def text(self):
        lead = "Correction. " if self.correction else ""
        action = "to light the indicator I press" if self.demonstration else "I press"
        return (
            f"{self.panel} panel. {lead}At the {self.device}, {action} {self.button}\n"
            f"The indicator is {'on' if self.lit else 'off'}\n"
        )

    def encode(self, tok, uid, start=0):
        text = self.text()
        check_text(text)
        ids = tok.encode(text)
        cue = tok.encode(self.panel)
        if any(i < 16 and i != 11 for i in ids):
            raise ValueError("Unexpected control ID")
        if not cue or ids[: len(cue)] != cue:
            raise ValueError("Unstable visible cue")
        noun = text.index("At the ") + len("At the ")
        action = text.index("I press ") + len("I press ")
        event = Event(
            uid,
            start,
            start + len(ids),
            start + len(cue),
            self.device,
            self.button,
            "indicator",
            self.lit,
            correction=self.correction,
            subject=subject_span(tok, text, ids, noun, noun + len(self.device)),
            action_span=subject_span(tok, text, ids, action, action + len(self.button)),
        )
        return ids, event


def observations(index, split="train"):
    if split not in ("train", "development"):
        raise ValueError("Synthetic development only")
    rng = Random(seed("switch-v1", split, index))
    a, b = rng.sample(["Striped", "Dotted", "Plain", "Checked"], 2)
    red, blue, other = rng.sample(["red", "blue", "green", "white"], 3)
    noun = DOMAINS[split][index % 4].noun
    return a, b, red, blue, other, noun


def trajectory(tok, index, layout="causal_ntp", *, memory=False):
    """Repeat, isolated noise, genuine reversal, repaint-only and authoritative update."""
    a, b, red, blue, other, noun = observations(index)
    scenario = (index // 4) % 4
    scope = Scope(f"liquid/train/{index}", "train")
    readings = [Reading(a, noun, red, True, True), Reading(a, "valve", other, True, True)]
    readings.extend(Reading(a, noun, red, True) for _ in range(13))
    panel = a if scenario in (0, 3) else b
    for j in range(5):
        success = (scenario == 0 and j != 0) or scenario == 2
        readings.append(Reading(panel, noun, red, success, correction=scenario == 3 and j == 0))
    selected = blue if scenario in (1, 3) else red
    readings.extend([Reading(panel, noun, selected, True, True), Reading(panel, "valve", other, True, True)] * 2)
    readings.extend(
        [Reading(a, noun, red if scenario != 3 else blue, True, True), Reading(a, "valve", other, True)] * 12
    )
    ids, events = [], []
    for j, reading in enumerate(readings):
        chunk, e = reading.encode(tok, str(j), len(ids))
        if len(ids) + len(chunk) > 1020:
            break
        ids.extend(chunk)
        events.append(e)
    check_text(tok.decode(ids))
    row = Observation(Book(scope, ()), tuple(ids), "actions" if index % 2 else "conventions", layout, memory)
    return row, tuple(events)


def plan(row, events):
    prefix = 96 if row.layout == "prefix_lm" else 0
    mapped = []
    for e in events:
        if e.end > len(row.ids):
            raise ValueError("Observation extends into padding")
        if e.start < 96 < e.end and prefix:
            continue
        shift = 4 if e.start >= 96 else 0
        mapped.append(
            replace(
                e,
                start=e.start + shift,
                end=e.end + (4 if e.end > 96 else 0),
                cue_end=e.cue_end + (4 if e.cue_end > 96 else 0) if e.cue_end else 0,
            )
        )
    return Row(row.book.scope, tuple(mapped), prefix)


@dataclass(frozen=True)
class Delivery:
    prepared: object
    rows: tuple
    fingerprint: str


def batch(tok, items):
    observations, events = zip(*items)
    # Validate visible facts before inserting registers. The renderer may provide offsets
    # and provenance, never a consequence absent from the actual text.
    for row, spans in zip(observations, events, strict=True):
        for event in spans:
            if not (event.kind or event.object or event.action or event.correction or event.outcome is not None):
                continue
            ids = list(row.ids[event.start : event.end])
            encoded, visible = ObservationText(tok.decode(ids), event.categories).encode(
                tok, event.uid, allow_correction=True
            )
            if (
                ids != encoded
                or event.key != visible.key
                or (event.subject is not None and event.subject != visible.subject)
                or (event.action_span is not None and event.action_span != visible.action_span)
                or visible.outcome != event.outcome
                or event.cue_end != event.start + visible.cue_end
                or visible.correction != event.correction
            ):
                raise ValueError("Observation metadata differs from visible text")
    rows = tuple(plan(o, es) for o, es in zip(observations, events))
    if len({r.scope for r in rows}) != len(rows):
        raise ValueError("Repeated world in a batch")
    prepared = collate(observations, tok)
    return Delivery(prepared, rows, digest([repr(observations), repr(rows)]))


def matched_update(plan, tok, documents, *, size=8):
    """Render an already frozen planner ticket once for all arms, retaining original source charges."""
    windows = plan["windows"]
    start = (plan["update"] - 1) * 32
    if (
        size not in (4, 8)
        or [w["id"] for w in windows] != list(range(start + 1, start + 33))
        or sum(w["layout"] == "prefix_lm" for w in windows) != 8
        or plan["positions"] != (start + 32) * 1024
    ):
        raise ValueError("Invalid frozen update")
    items = []
    for w in windows:
        original = observation(w, tok, documents)
        if (original.source, original.layout, original.allowed) != (w["source"], w["layout"], w["memory"]):
            raise ValueError("Original delivery drift")
        if (
            original.source in ("actions", "conventions")
            and not original.allowed
            and not original.segments
            and not original.fixture
        ):
            # Replace only local workshop experiences. No private decision labels are passed to the cell.
            row, events = trajectory(tok, w["id"], w["layout"])
            items.append((replace(row, source=w["source"]), events))
        else:
            items.append((original, ()))
    deliveries = [batch(tok, items[i : i + size]) for i in range(0, 32, size)]
    if sum(d.prepared.stats["enabled"] for d in deliveries) != sum(w["memory"] for w in windows):
        raise ValueError("Memory opportunity drift")
    return deliveries


def development_loss(model, delivery, loops):
    # The original trainer calls compute_loss separately for each additional prose segment.
    # Only the primary collated window carries an observation plan.
    view = copy(model)
    view.training_rows = delivery.rows
    return base_loss(view, delivery.prepared, loops)
