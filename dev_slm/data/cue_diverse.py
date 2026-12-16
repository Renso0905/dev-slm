"""M10-1b. Diverse-phrasing, multi-length cue-contrast curriculum for register transfer.

Extends M10-A (cue_contrast.py) without adding parameters or benchmark supervision:
- Wide surface phrasing diversity (direct clozes, short notes, colon/newline cards,
  indirect descriptions, and multi-block few-shot-style prose separated by '\\n\\n').
- Variable prefix lengths across the 4 micro-batches (12, 20, 32, 64 tokens) so the
  learned relational circuit is not tied to a single RoPE position or 3 fixed intros.
- Includes 1-link mutual-entailment switch pairs (all 7 frames) alongside within-group
  1-link direction/relation contrast, 2-link frequency-balanced immediate-vs-derived
  contrast, and 2-link 4-variant switch cubes.
- Zero benchmark headers ('TASK:', 'ARRAY:', 'ANSWER:', 'Question:', 'Answer:', '?').
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np

from dev_slm.data.cue_contrast import CUBE_FRAMES, ORDERED_FRAMES
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES, collect_entailment_lab_banned_words
from dev_slm.memory import TokenIdEpisodicStore, extract_index_terms, pack_chunk_episodes
from dev_slm.memory.association import evidence_groups

TARGET = 6
MICRO_PREFIX_LENS: tuple[int, ...] = (14, 24, 40, 72)
MICRO_BATCH_ROWS = 128

_SHORT_TEMPLATES: tuple[str, ...] = (
    "What {cue} {a} is",
    "The one that {cue} {a} is",
    "For {a}, what {cue} {a}:",
    "Note: what {cue} {a}:",
    "Look for what {cue} {a}:",
    "Check {a}: what {cue} it is",
)

# Short natural cue noun/label variants for diverse phrasing (no benchmark tokens).
_DIRECT_TEMPLATES: tuple[str, ...] = (
    "From the notes, the one that {cue} {a} is",
    "Checking {a}, the word that {cue} {a} is",
    "In the record, what {cue} {a} is",
    "For {a}, the entry that {cue} {a} is",
    "Looking at {a}, the match that {cue} {a} is",
    "Regarding {a}, the item that {cue} it is",
    "Starting from {a}, what {cue} it is",
    "Notes on {a}.\nWhat {cue} {a}:",
    "Item: {a}\nLook for: what {cue} {a}\nMatch:",
    "Focus on {a}.\nFind the one that {cue} {a}\nResult:",
    "We checked which item {cue} {a} and wrote:",
    "Someone asked which one {cue} {a}. The note says",
    "Comparing the pairs for {a}, the one that {cue} {a} is",
    "On the card for {a}, what {cue} {a} is listed as",
)

# Direct anchor-first clozes for 1-link / standard cue predicates (e.g. "otter comes after").
_CLOZE_TEMPLATES: tuple[str, ...] = (
    "In the list, {a} {inv_cue}",
    "According to the notes, {a} {inv_cue}",
    "The card shows that {a} {inv_cue}",
    "From the ledger: {a} {inv_cue}",
)

# Padding leads prepended when a micro-batch requires a longer prefix window.
_PAD_LEADS: tuple[str, ...] = (
    "The clerk opened the ledger on the wooden table, sorted the small paper cards carefully, and checked each note. ",
    (
        "We gathered the slips from the shelf, compared the markings in the notebook, "
        "and read through every entry slowly. "
    ),
    (
        "Earlier in the afternoon we copied the labels into a fresh booklet "
        "and laid all the cards side by side on the desk. "
    ),
    (
        "After reviewing the old pages from yesterday, I set the spare slips aside "
        "and turned to the active line in the book. "
    ),
)

# Unrelated completed example blocks for multi-block ('\n\n'-separated) prefixes (prefix_len == 64).
_EXAMPLE_BLOCKS: tuple[str, ...] = (
    "Item: {x}\nLook for: what {cue} {x}\nMatch: {y}",
    "Notes on {x}.\nWhat {cue} {x}: {y}",
    "From the notes, the one that {cue} {x} is {y}.",
    "Focus on {x}.\nFind the one that {cue} {x}\nResult: {y}",
    "Checking {x}, the word that {cue} {x} is {y}.",
)

# Diverse closing continuations (period, newline, and comma boundaries right after Token 0).
_CLOSERS: tuple[str, ...] = (
    "{ans}.\nNext we moved on to another page.",
    "{ans}\nThe next line starts a fresh note.",
    "{ans}. That finishes the short entry cleanly.",
    "{ans}, which settles the record on the page.",
    "{ans}\nLater we checked the remaining cards.",
    "{ans}. Nothing else changed in the ledger.",
)

# Inverse predicate map for anchor-first cloze: if target T satisfies "T {cue} a", then "a {inv} T".
_CLOZE_INV: dict[str, str] = {
    "comes after": "comes before",
    "comes before": "comes after",
    "is smaller than": "is bigger than",
    "is bigger than": "is smaller than",
    "is slower than": "is faster than",
    "is faster than": "is slower than",
    "is inside": "contains",
    "contains": "is inside",
    "is right of": "is left of",
    "is left of": "is right of",
    "means the same as": "means the same as",
    "is the opposite of": "is the opposite of",
}


@dataclass(frozen=True)
class DiverseAccount:
    facts: tuple[str, ...]
    prefix: str
    active_query: str
    text: str
    answer: str
    foil: str
    kind: str


def _format_active_prompt(
    cue: str, anchor: str, rng: random.Random, *, allow_cloze: bool = True, short_only: bool = False
) -> str:
    if allow_cloze and cue in _CLOZE_INV and rng.random() < 0.25:
        tpl = rng.choice(_CLOZE_TEMPLATES)
        return tpl.format(a=anchor, inv_cue=_CLOZE_INV[cue])
    pool = _SHORT_TEMPLATES if short_only else _DIRECT_TEMPLATES
    tpl = rng.choice(pool)
    return tpl.format(cue=cue, a=anchor)


def _format_full_prefix(
    active_prompt: str,
    target_prefix_len: int,
    tok,
    *,
    pad_lead: str,
    demo_tpl: str,
    filler_names: list[str],
    demo_cue: str,
) -> str:
    """Build a natural prefix of at least `target_prefix_len` tokens ending cleanly in `active_prompt`."""
    if target_prefix_len >= 56 and len(filler_names) >= 8:
        # Multi-block few-shot-style prefix: 4 unrelated completed notes separated by '\n\n'.
        blocks = [
            demo_tpl.format(x=filler_names[i], y=filler_names[i + 1], cue=demo_cue) for i in range(0, 8, 2)
        ]
        blocks.append(active_prompt)
        candidate = "\n\n".join(blocks)
        if len(tok.encode(candidate)) >= target_prefix_len:
            return candidate
        return pad_lead + "\n\n" + candidate

    candidate = active_prompt
    if len(tok.encode(candidate)) >= target_prefix_len:
        return candidate
    candidate = pad_lead + active_prompt
    if len(tok.encode(candidate)) >= target_prefix_len:
        return candidate
    return _PAD_LEADS[0] + _PAD_LEADS[1] + active_prompt


def _make_text(answer: str, rng: random.Random) -> str:
    return rng.choice(_CLOSERS).format(ans=answer)


def one_link_mutual_pair(
    names: tuple[str, ...], frame_idx: int, rng: random.Random, *, short_only: bool = False
) -> list[DiverseAccount]:
    """Two disjoint 1-link pairs (a pred b; d pred e), swapping target link (restores & broadens M9 mutual)."""
    a, d, b, e = names[:4]
    # A single edge needs its own inverse. The cube's cues compose two edges,
    # so the cube maps two oppositions to sameness even though one is symmetric.
    pred = CUBE_FRAMES[frame_idx][0]
    fwd_cue, rev_cue = _CLOZE_INV[pred], pred
    reverse = bool(rng.randrange(2))
    # When querying in reverse from b (given a pred b), answer is a.
    if reverse:
        anchor = b
        cue = rev_cue
        prompt = _format_active_prompt(cue, anchor, rng, short_only=short_only)
        pairs = [
            ((f"{a} {pred} {b}.", f"{d} {pred} {e}."), a, d),
            ((f"{d} {pred} {b}.", f"{a} {pred} {e}."), d, a),
        ]
    else:
        anchor = a
        cue = fwd_cue
        prompt = _format_active_prompt(cue, anchor, rng, short_only=short_only)
        pairs = [
            ((f"{a} {pred} {b}.", f"{d} {pred} {e}."), b, e),
            ((f"{a} {pred} {e}.", f"{d} {pred} {b}."), e, b),
        ]
    flip_ord = rng.random() < 0.5
    out: list[DiverseAccount] = []
    for raw_facts, ans, foil in pairs:
        facts = (raw_facts[1], raw_facts[0]) if flip_ord else raw_facts
        out.append(DiverseAccount(facts, prompt, prompt, _make_text(ans, rng), ans, foil, "1link_mut"))
    return out


def one_link_direction_pair(
    names: tuple[str, ...], frame_idx: int, rng: random.Random, *, short_only: bool = False
) -> list[DiverseAccount]:
    """Same anchor a, two 1-hop facts (a fwd b; c fwd a). Cue flips between rev(a)->b and fwd(a)->c."""
    a, b, c, u, v = names[:5]
    fwd, rev = ORDERED_FRAMES[frame_idx][:2]
    facts = [f"{a} {fwd} {b}.", f"{c} {fwd} {a}."]
    filler_mode = rng.randrange(3)
    if filler_mode == 1:
        facts.extend([f"{b} is near {u}.", f"{c} is near {v}."])
    elif filler_mode == 2:
        facts.append(f"{u} is near {v}.")
    rng.shuffle(facts)
    ft = tuple(facts)
    p0 = _format_active_prompt(rev, a, rng, short_only=short_only)
    p1 = _format_active_prompt(fwd, a, rng, short_only=short_only)
    return [
        DiverseAccount(ft, p0, p0, _make_text(b, rng), b, c, "1link_dir"),
        DiverseAccount(ft, p1, p1, _make_text(c, rng), c, b, "1link_dir"),
    ]


def one_link_relation_pair(
    names: tuple[str, ...], rng: random.Random, *, short_only: bool = False
) -> list[DiverseAccount]:
    """Same anchor a, two distinct 1-hop relations (a opposite b; a same c). Cue flips relation."""
    a, b, c, u, v = names[:5]
    f_opp = f"{a} is the opposite of {b}." if rng.random() < 0.5 else f"{b} is the opposite of {a}."
    f_same = f"{a} means the same as {c}." if rng.random() < 0.5 else f"{c} means the same as {a}."
    facts = [f_opp, f_same]
    if rng.random() < 0.5:
        facts.extend([f"{b} is near {u}.", f"{c} is near {v}."])
    rng.shuffle(facts)
    ft = tuple(facts)
    p0 = _format_active_prompt("is the opposite of", a, rng, short_only=short_only)
    p1 = _format_active_prompt("means the same as", a, rng, short_only=short_only)
    return [
        DiverseAccount(ft, p0, p0, _make_text(b, rng), b, c, "1link_rel"),
        DiverseAccount(ft, p1, p1, _make_text(c, rng), c, b, "1link_rel"),
    ]


def two_link_cue_pair(
    names: tuple[str, ...], rng: random.Random, *, short_only: bool = False
) -> list[DiverseAccount]:
    """Same 2-link chain (a->mid->end) with frequency-balanced filler. Cue flips mid vs. end."""
    a, mid, end, u, v = names[:5]
    use_opp = rng.random() < 0.5
    if use_opp:
        f1 = f"{a} is the opposite of {mid}."
        f2 = f"{mid} is the opposite of {end}."
        imm_cue, der_cue = "is the opposite of", "means the same as"
        kind = "2link_opp_cue"
        allow_cloze = True
    else:
        f_idx = rng.randrange(len(ORDERED_FRAMES))
        fwd, _, _, imm_after, far_after, imm_before, far_before = ORDERED_FRAMES[f_idx]
        if rng.random() < 0.5:
            f1, f2 = f"{mid} {fwd} {a}.", f"{end} {fwd} {mid}."
            imm_cue, der_cue = imm_before, far_before
        else:
            f1, f2 = f"{a} {fwd} {mid}.", f"{mid} {fwd} {end}."
            imm_cue, der_cue = imm_after, far_after
        kind = "2link_ord_cue"
        allow_cloze = False

    facts = [f1, f2]
    freq_mode = rng.randrange(4)
    if freq_mode == 1:
        facts.append(f"{end} is near {u}.")
    elif freq_mode == 2:
        facts.extend([f"{end} is near {u}.", f"{end} is near {v}."])
    elif freq_mode == 3:
        facts.extend([f"{a} is near {u}.", f"{end} is near {v}."])
    rng.shuffle(facts)
    ft = tuple(facts)
    p0 = _format_active_prompt(imm_cue, a, rng, allow_cloze=allow_cloze, short_only=short_only)
    p1 = _format_active_prompt(der_cue, a, rng, allow_cloze=allow_cloze, short_only=short_only)
    return [
        DiverseAccount(ft, p0, p0, _make_text(mid, rng), mid, end, kind),
        DiverseAccount(ft, p1, p1, _make_text(end, rng), end, mid, kind),
    ]


def two_link_switch_cube(
    names: tuple[str, ...], frame_idx: int, rng: random.Random, *, short_only: bool = False
) -> list[DiverseAccount]:
    """Four-variant balanced switch cube holding prefix, option set, and sentence order fixed."""
    start, other, mid, spare, end, foil = names[:6]
    pred, fwd_cue, rev_cue = CUBE_FRAMES[frame_idx]
    reverse = bool(rng.randrange(2))
    cue = rev_cue if reverse else fwd_cue
    order = rng.sample(range(4), 4)
    prompt = _format_active_prompt(cue, start, rng, short_only=short_only)
    rows: list[DiverseAccount] = []
    for sw0, sw1 in product((0, 1), repeat=2):
        left, right = (spare, mid) if sw0 else (mid, spare)
        ends = (foil, end) if sw1 else (end, foil)
        edges = [(start, left), (other, right), (mid, ends[0]), (spare, ends[1])]
        if reverse:
            edges = [(y, x) for x, y in edges]
        facts = tuple(f"{edges[k][0]} {pred} {edges[k][1]}." for k in order)
        ans, alt = ends[sw0], ends[1 - sw0]
        rows.append(DiverseAccount(facts, prompt, prompt, _make_text(ans, rng), ans, alt, "2link_cube"))
    return rows


def memory_spans(account: DiverseAccount, encode, mode: str, budget: int) -> list[tuple[int, ...]]:
    """Pack intact M5 evidence groups ('bound') or span-length & multiset-matched unbound spans ('roles')."""
    rows = [tuple(encode(f)) for f in account.facts]
    if sum(map(len, rows)) > budget:
        raise ValueError("Observations exceed memory budget")
    store = TokenIdEpisodicStore(max_episodes=max(2, len(rows)))
    for fact, row in zip(account.facts, rows, strict=True):
        store.add_episode(fact, row)
    groups = evidence_groups(store, store.all_episode_ids(), account.active_query, budget=budget)
    bound_spans = [tuple(t for eid in g for t in store.get(eid).token_ids) for g in groups]
    if sum(map(len, bound_spans)) != sum(map(len, rows)):
        raise ValueError("Truncated M10-1b evidence")
    if mode == "bound":
        return bound_spans
    if mode != "roles":
        raise ValueError(f"Unknown M10-1b condition: {mode}")
    all_sorted = sorted(t for span in bound_spans for t in span)
    out: list[tuple[int, ...]] = []
    cursor = 0
    for span in bound_spans:
        n = len(span)
        out.append(tuple(all_sorted[cursor : cursor + n]))
        cursor += n
    return out


class DiverseCueContrast:
    """M10-1b generator: 4 micro-batches per step with distinct prefix lengths (12, 20, 32, 64)."""

    def __init__(self, depths, seed: int, mode: str, tok, *, banned=None):
        if mode not in ("bound", "roles") or not depths or len(depths) % 4:
            raise ValueError("M10-1b requires bound or roles and a positive multiple of four steps")
        self.plan = {i for i in range(len(depths)) if i % 4 >= 2}
        self.seed, self.mode = seed, mode
        deny = collect_entailment_lab_banned_words() if banned is None else banned
        self.names = [
            w
            for w in _CANDIDATE_ENTITIES
            if w not in deny
            and len(tok.encode(w)) == 1
            and len(tok.encode(" " + w)) == 1
            and extract_index_terms(w) == (w,)
        ]
        if len(self.names) < 12:
            raise ValueError("Need at least twelve safe single-token names")
        self.filter = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
        self.counts = Counter()
        self.exposure, self.packing = hashlib.sha256(), hashlib.sha256()
        self.batches = 0

    def _sample_quartet(self, rng: random.Random, *, short_only: bool = False) -> list[DiverseAccount]:
        pick = rng.randrange(5)
        if pick == 0:
            n1 = tuple(rng.sample(self.names, 5))
            n2 = tuple(rng.sample(self.names, 5))
            return [
                *one_link_direction_pair(n1, rng.randrange(len(ORDERED_FRAMES)), rng, short_only=short_only),
                *one_link_relation_pair(n2, rng, short_only=short_only),
            ]
        if pick == 1:
            n1 = tuple(rng.sample(self.names, 5))
            n2 = tuple(rng.sample(self.names, 5))
            return [
                *two_link_cue_pair(n1, rng, short_only=short_only),
                *two_link_cue_pair(n2, rng, short_only=short_only),
            ]
        if pick == 2:
            n1 = tuple(rng.sample(self.names, 4))
            n2 = tuple(rng.sample(self.names, 5))
            second = (
                one_link_direction_pair(n2, rng.randrange(len(ORDERED_FRAMES)), rng, short_only=short_only)
                if rng.random() < 0.5
                else one_link_relation_pair(n2, rng, short_only=short_only)
            )
            return [
                *one_link_mutual_pair(n1, rng.randrange(len(CUBE_FRAMES)), rng, short_only=short_only),
                *second,
            ]
        if pick == 3:
            n1 = tuple(rng.sample(self.names, 4))
            n2 = tuple(rng.sample(self.names, 5))
            return [
                *one_link_mutual_pair(n1, rng.randrange(len(CUBE_FRAMES)), rng, short_only=short_only),
                *two_link_cue_pair(n2, rng, short_only=short_only),
            ]
        n_cube = tuple(rng.sample(self.names, 6))
        return two_link_switch_cube(n_cube, rng.randrange(len(CUBE_FRAMES)), rng, short_only=short_only)

    def micro_batches(self, step: int, tok, targets: int, budget: int, *, micro_rows: int = MICRO_BATCH_ROWS):
        """Yield (windows, memory, foils, prefix_len) micro-batches totaling exactly `targets` tokens."""
        if step not in self.plan or targets <= 0 or targets % (4 * TARGET):
            raise ValueError("Use complete quartets on designated M10-1b steps")
        rng = random.Random((self.seed << 32) + step)
        total_rows = targets // TARGET
        n_micro = max(1, (total_rows + micro_rows - 1) // micro_rows)
        out = []

        for mb_idx in range(n_micro):
            mb_count = min(micro_rows, total_rows - mb_idx * micro_rows)
            if mb_count % 4 != 0:
                raise ValueError("Micro-batch row count must be divisible by 4")
            p_len = MICRO_PREFIX_LENS[(step + mb_idx) % len(MICRO_PREFIX_LENS)]
            demo_cue = rng.choice(
                ("comes after", "comes before", "is bigger than", "is the opposite of", "means the same as")
            )
            scratch = TokenIdEpisodicStore(max_episodes=mb_count * budget)
            windows: list[list[int]] = []
            packed: list[list[list[int]]] = []
            foils: list[int] = []

            for _ in range(mb_count // 4):
                quartet = self._sample_quartet(rng, short_only=(p_len < 22))
                # Share unrelated filler names, pad lead, and demo template across the entire quartet
                # so paired switch variants share identical context and differ only in facts/cue.
                used = {tok_w for acc in quartet for tok_w in (acc.answer, acc.foil)}
                avail = [w for w in self.names if w not in used]
                filler_names = rng.sample(avail, 8)
                pad_lead = rng.choice(_PAD_LEADS)
                demo_tpl = rng.choice(_EXAMPLE_BLOCKS)
                for acc in quartet:
                    full_prefix = _format_full_prefix(
                        acc.active_query,
                        p_len,
                        tok,
                        pad_lead=pad_lead,
                        demo_tpl=demo_tpl,
                        filler_names=filler_names,
                        demo_cue=demo_cue,
                    )
                    if not self.filter.is_safe_document("\n".join((*acc.facts, full_prefix + " " + acc.text))):
                        raise ValueError("Unsafe M10-1b account")
                    spans = memory_spans(acc, tok.encode, self.mode, budget)
                    active_ids = tok.encode(acc.active_query)
                    pre = tok.encode(full_prefix)[-p_len:]
                    txt = tok.encode(acc.text)[:TARGET]
                    ans_tok = tok.encode(acc.answer)
                    foil_tok = tok.encode(acc.foil)
                    if (
                        len(pre) != p_len
                        or len(active_ids) > p_len
                        or len(txt) != TARGET
                        or txt[:1] != ans_tok
                        or len(foil_tok) != 1
                    ):
                        raise ValueError("Invalid M10-1b token boundary")
                    windows.append(pre + txt)
                    packed.append([[scratch.add_episode("", s) for s in spans]])
                    foils.append(foil_tok[0])
                    bag = sorted(t for span in spans for t in span)
                    self.exposure.update(np.asarray([p_len, *pre, *txt, -1, *bag, -2], dtype="<i4").tobytes())
                    for span in spans:
                        self.packing.update(np.asarray([*span, -1], dtype="<i4").tobytes())
                    self.packing.update(b"|")
                    self.counts[acc.kind] += 1
                    self.counts[f"prefix_{p_len}"] += 1
                    self.counts["memory_tokens"] += len(bag)

            chunk_size = p_len + TARGET + len(tok.reg_ids)
            memory = pack_chunk_episodes(scratch, packed, chunk_size=chunk_size, k_mem=budget, pad_id=tok.pad_id)
            out.append((np.asarray(windows, dtype=np.int64), memory, np.asarray(foils, dtype=np.int64), p_len))

        self.batches += 1
        return out

    def audit(self):
        return dict(
            cue_version=2,
            mode=self.mode,
            batches=self.batches,
            rows=dict(self.counts),
            prefix_lens=list(MICRO_PREFIX_LENS),
            target=TARGET,
            exposure_sha256=self.exposure.hexdigest(),
            packing_sha256=self.packing.hexdigest(),
        )
