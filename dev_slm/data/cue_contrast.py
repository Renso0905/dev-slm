"""M10-A. Within-group cue-contrast and compact endpoint binding curriculum.

Pure next-token prediction prose (no benchmark prompts, choice arrays, or
classification labels). Every group holds the memory token multiset fixed across
paired cue switches or link switches, forcing cue-conditioned readout inside the
same M5 evidence group rather than group-membership or frequency copying.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np

from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES, collect_entailment_lab_banned_words
from dev_slm.memory import TokenIdEpisodicStore, extract_index_terms, pack_chunk_episodes
from dev_slm.memory.association import evidence_groups

PREFIX, TARGET = 20, 6
MICRO_BATCH_ROWS = 128

# Ordered frames: (forward_fact, reverse_cue, forward_cue, imm_after, far_after, imm_before, far_before)
ORDERED_FRAMES: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "comes before",
        "comes after",
        "comes before",
        "comes right after",
        "comes last after",
        "comes right before",
        "comes first before",
    ),
    (
        "is bigger than",
        "is smaller than",
        "is bigger than",
        "is right below",
        "is smallest below",
        "is right above",
        "is largest above",
    ),
    (
        "is faster than",
        "is slower than",
        "is faster than",
        "is right behind",
        "is slowest behind",
        "is right ahead of",
        "is fastest ahead of",
    ),
    (
        "contains",
        "is inside",
        "contains",
        "is right inside",
        "is deepest inside",
        "is right around",
        "is outermost around",
    ),
    (
        "is left of",
        "is right of",
        "is left of",
        "is right next to",
        "is farthest right of",
        "is just left of",
        "is farthest left of",
    ),
)

# All 7 frames for 2-link parallel switch cubes: (fact_predicate, forward_lead, reverse_lead)
CUBE_FRAMES: tuple[tuple[str, str, str], ...] = (
    ("comes before", "comes after", "comes before"),
    ("is bigger than", "is smaller than", "is bigger than"),
    ("is faster than", "is slower than", "is faster than"),
    ("contains", "is inside", "contains"),
    ("is left of", "is right of", "is left of"),
    ("means the same as", "means the same as", "means the same as"),
    ("is the opposite of", "means the same as", "means the same as"),
)

_LEAD_INTROS: tuple[str, ...] = (
    "We sat by the desk, opened the small notebook, checked every card in the ledger, and read the entry that",
    "The quiet clerk sorted the paper slips on the wooden table and carefully copied down the mark that",
    "After checking every single slip inside the wooden box, I looked down at the record for the item that",
)

_CLOSERS: tuple[str, ...] = (
    "{ans}. That finishes the short note in the ledger.",
    "{ans}. That completes the entry in the small book.",
    "{ans}. That settles the record on the page.",
)


@dataclass(frozen=True)
class CueAccount:
    facts: tuple[str, ...]
    prefix: str
    text: str
    answer: str
    foil: str
    kind: str


def _make_prefix(style: int, cue_clause: str) -> str:
    return f"{_LEAD_INTROS[style % len(_LEAD_INTROS)]} {cue_clause} is"


def _make_text(style: int, answer: str) -> str:
    return _CLOSERS[style % len(_CLOSERS)].format(ans=answer)


def one_link_direction_pair(names: tuple[str, ...], frame_idx: int, style: int, rng: random.Random) -> list[CueAccount]:
    """Same anchor a, two 1-hop facts (a fwd b; c fwd a). Cue flips between rev(a)->b and fwd(a)->c."""
    a, b, c, u, v = names[:5]
    fwd, rev = ORDERED_FRAMES[frame_idx][:2]
    facts = [f"{a} {fwd} {b}.", f"{c} {fwd} {a}."]
    # Randomly add balanced unrelated filler so token frequency carries no signal.
    filler_mode = rng.randrange(3)
    if filler_mode == 1:
        facts.append(f"{b} is near {u}.")
        facts.append(f"{c} is near {v}.")
    elif filler_mode == 2:
        facts.append(f"{u} is near {v}.")
    rng.shuffle(facts)
    ft = tuple(facts)
    return [
        CueAccount(ft, _make_prefix(style, f"{rev} {a}"), _make_text(style, b), b, c, "1link_dir"),
        CueAccount(ft, _make_prefix(style, f"{fwd} {a}"), _make_text(style, c), c, b, "1link_dir"),
    ]


def one_link_relation_pair(names: tuple[str, ...], style: int, rng: random.Random) -> list[CueAccount]:
    """Same anchor a, two distinct 1-hop relations (a opposite b; a same c). Cue flips relation."""
    a, b, c, u, v = names[:5]
    if rng.random() < 0.5:
        f_opp = f"{a} is the opposite of {b}."
    else:
        f_opp = f"{b} is the opposite of {a}."
    if rng.random() < 0.5:
        f_same = f"{a} means the same as {c}."
    else:
        f_same = f"{c} means the same as {a}."
    facts = [f_opp, f_same]
    if rng.random() < 0.5:
        facts.extend([f"{b} is near {u}.", f"{c} is near {v}."])
    rng.shuffle(facts)
    ft = tuple(facts)
    return [
        CueAccount(ft, _make_prefix(style, f"is the opposite of {a}"), _make_text(style, b), b, c, "1link_rel"),
        CueAccount(ft, _make_prefix(style, f"means the same as {a}"), _make_text(style, c), c, b, "1link_rel"),
    ]


def two_link_cue_pair(names: tuple[str, ...], style: int, rng: random.Random) -> list[CueAccount]:
    """Same 2-link chain (a->mid->end) with frequency-balanced filler. Cue flips mid vs. end."""
    a, mid, end, u, v = names[:5]
    use_opp = rng.random() < 0.5
    if use_opp:
        f1 = f"{a} is the opposite of {mid}."
        f2 = f"{mid} is the opposite of {end}."
        imm_cue = f"is the opposite of {a}"
        der_cue = f"means the same as {a}"
        kind = "2link_opp_cue"
    else:
        f_idx = rng.randrange(len(ORDERED_FRAMES))
        fwd, _, _, imm_after, far_after, imm_before, far_before = ORDERED_FRAMES[f_idx]
        reverse = rng.random() < 0.5
        if reverse:
            # Chain end -> mid -> a, querying backward from a.
            f1 = f"{mid} {fwd} {a}."
            f2 = f"{end} {fwd} {mid}."
            imm_cue = f"{imm_before} {a}"
            der_cue = f"{far_before} {a}"
        else:
            f1 = f"{a} {fwd} {mid}."
            f2 = f"{mid} {fwd} {end}."
            imm_cue = f"{imm_after} {a}"
            der_cue = f"{far_after} {a}"
        kind = "2link_ord_cue"

    facts = [f1, f2]
    # Actively break the frequency shortcut: equalize or invert mention counts between mid and end.
    freq_mode = rng.randrange(4)
    if freq_mode == 1:
        facts.append(f"{end} is near {u}.")  # mid=2, end=2
    elif freq_mode == 2:
        facts.extend([f"{end} is near {u}.", f"{end} is near {v}."])  # mid=2, end=3
    elif freq_mode == 3:
        facts.extend([f"{a} is near {u}.", f"{end} is near {v}."])  # a=2, mid=2, end=2
    rng.shuffle(facts)
    ft = tuple(facts)
    return [
        CueAccount(ft, _make_prefix(style, imm_cue), _make_text(style, mid), mid, end, kind),
        CueAccount(ft, _make_prefix(style, der_cue), _make_text(style, end), end, mid, kind),
    ]


def two_link_switch_cube(names: tuple[str, ...], frame_idx: int, style: int, rng: random.Random) -> list[CueAccount]:
    """Four-variant balanced switch cube holding prefix, option set, and sentence order fixed."""
    start, other, mid, spare, end, foil = names[:6]
    pred, fwd_cue, rev_cue = CUBE_FRAMES[frame_idx]
    reverse = bool(rng.randrange(2))
    cue = rev_cue if reverse else fwd_cue
    order = rng.sample(range(4), 4)
    prefix = _make_prefix(style, f"{cue} {start}")
    rows: list[CueAccount] = []
    for sw0, sw1 in product((0, 1), repeat=2):
        left, right = (spare, mid) if sw0 else (mid, spare)
        ends = (foil, end) if sw1 else (end, foil)
        edges = [(start, left), (other, right), (mid, ends[0]), (spare, ends[1])]
        if reverse:
            edges = [(y, x) for x, y in edges]
        facts = tuple(f"{edges[k][0]} {pred} {edges[k][1]}." for k in order)
        ans = ends[sw0]
        alt = ends[1 - sw0]
        rows.append(CueAccount(facts, prefix, _make_text(style, ans), ans, alt, "2link_cube"))
    return rows


def memory_spans(account: CueAccount, encode, mode: str, budget: int) -> list[tuple[int, ...]]:
    """Pack intact M5 evidence groups ('bound') or token-multiset-matched unbound spans ('roles')."""
    rows = [tuple(encode(f)) for f in account.facts]
    if sum(map(len, rows)) > budget:
        raise ValueError("Observations exceed memory budget")
    store = TokenIdEpisodicStore(max_episodes=max(2, len(rows)))
    for fact, row in zip(account.facts, rows, strict=True):
        store.add_episode(fact, row)
    groups = evidence_groups(store, store.all_episode_ids(), account.prefix, budget=budget)
    bound_spans = [tuple(t for eid in g for t in store.get(eid).token_ids) for g in groups]
    if sum(map(len, bound_spans)) != sum(map(len, rows)):
        raise ValueError("Truncated M10 evidence")
    if mode == "bound":
        return bound_spans
    if mode != "roles":
        raise ValueError(f"Unknown M10 condition: {mode}")
    # Preserve exact token multiset AND exact span lengths while destroying entity-relation binding.
    all_sorted = sorted(t for span in bound_spans for t in span)
    out: list[tuple[int, ...]] = []
    cursor = 0
    for span in bound_spans:
        n = len(span)
        out.append(tuple(all_sorted[cursor : cursor + n]))
        cursor += n
    return out


class CueContrast:
    """M10-A procedural batch generator with matched exposure between intact ('bound') and unbound ('roles')."""

    def __init__(self, depths, seed: int, mode: str, tok, *, banned=None):
        if mode not in ("bound", "roles") or not depths or len(depths) % 4:
            raise ValueError("M10 requires bound or roles and a positive multiple of four steps")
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
        if len(self.names) < 6:
            raise ValueError("Need at least six safe single-token names")
        self.filter = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
        self.counts = Counter()
        self.exposure, self.packing = hashlib.sha256(), hashlib.sha256()
        self.batches = 0

    def _sample_quartet(self, rng: random.Random) -> list[CueAccount]:
        """Always emit exactly 4 rows (either two paired cue switches or one 4-variant switch cube)."""
        pick = rng.randrange(4)
        style = rng.randrange(len(_LEAD_INTROS))
        if pick == 0:
            # Two 1-link cue pairs (one directional, one opposition-vs-equivalence)
            n1 = tuple(rng.sample(self.names, 5))
            n2 = tuple(rng.sample(self.names, 5))
            return [
                *one_link_direction_pair(n1, rng.randrange(len(ORDERED_FRAMES)), style, rng),
                *one_link_relation_pair(n2, (style + 1) % len(_LEAD_INTROS), rng),
            ]
        if pick == 1:
            # Two 2-link cue pairs (immediate vs. derived on fixed frequency-balanced memory)
            n1 = tuple(rng.sample(self.names, 5))
            n2 = tuple(rng.sample(self.names, 5))
            return [
                *two_link_cue_pair(n1, style, rng),
                *two_link_cue_pair(n2, (style + 1) % len(_LEAD_INTROS), rng),
            ]
        if pick == 2:
            # Mix: one 1-link pair + one 2-link cue pair
            n1 = tuple(rng.sample(self.names, 5))
            n2 = tuple(rng.sample(self.names, 5))
            first = (
                one_link_direction_pair(n1, rng.randrange(len(ORDERED_FRAMES)), style, rng)
                if rng.random() < 0.5
                else one_link_relation_pair(n1, style, rng)
            )
            return [*first, *two_link_cue_pair(n2, (style + 1) % len(_LEAD_INTROS), rng)]
        # One 4-variant 2-link switch cube across all 7 frames (ordered + same + opp->same)
        n_cube = tuple(rng.sample(self.names, 6))
        return two_link_switch_cube(n_cube, rng.randrange(len(CUBE_FRAMES)), style, rng)

    def micro_batches(self, step: int, tok, targets: int, budget: int, *, micro_rows: int = MICRO_BATCH_ROWS):
        """Yield (windows, memory, foil_tok_ids) micro-batches totaling exactly `targets` scored tokens."""
        if step not in self.plan or targets <= 0 or targets % (4 * TARGET):
            raise ValueError("Use complete quartets on designated M10 steps")
        rng = random.Random((self.seed << 32) + step)
        total_rows = targets // TARGET
        all_rows: list[tuple[list[int], list[tuple[int, ...]], int]] = []

        for _ in range(total_rows // 4):
            quartet = self._sample_quartet(rng)
            for acc in quartet:
                if not self.filter.is_safe_document("\n".join((*acc.facts, acc.prefix + " " + acc.text))):
                    raise ValueError("Unsafe M10 account")
                spans = memory_spans(acc, tok.encode, self.mode, budget)
                pre = tok.encode(acc.prefix)[-PREFIX:]
                txt = tok.encode(acc.text)[:TARGET]
                ans_tok = tok.encode(acc.answer)
                foil_tok = tok.encode(acc.foil)
                if len(pre) != PREFIX or len(txt) != TARGET or txt[:1] != ans_tok or len(foil_tok) != 1:
                    raise ValueError("Invalid M10 token boundary")
                all_rows.append((pre + txt, spans, foil_tok[0]))
                bag = sorted(t for span in spans for t in span)
                self.exposure.update(np.asarray([*pre, *txt, -1, *bag, -2], dtype="<i4").tobytes())
                for span in spans:
                    self.packing.update(np.asarray([*span, -1], dtype="<i4").tobytes())
                self.packing.update(b"|")
                self.counts[acc.kind] += 1
                self.counts["memory_tokens"] += len(bag)

        self.batches += 1
        chunk_size = PREFIX + TARGET + len(tok.reg_ids)
        out = []
        for start in range(0, total_rows, micro_rows):
            chunk = all_rows[start : start + micro_rows]
            scratch = TokenIdEpisodicStore(max_episodes=len(chunk) * budget)
            windows = [row[0] for row in chunk]
            packed = [[[scratch.add_episode("", span) for span in row[1]]] for row in chunk]
            foils = np.asarray([row[2] for row in chunk], dtype=np.int64)
            memory = pack_chunk_episodes(scratch, packed, chunk_size=chunk_size, k_mem=budget, pad_id=tok.pad_id)
            out.append((np.asarray(windows, dtype=np.int64), memory, foils))
        return out

    def audit(self):
        return dict(
            mode=self.mode,
            batches=self.batches,
            rows=dict(self.counts),
            prefix=PREFIX,
            target=TARGET,
            exposure_sha256=self.exposure.hexdigest(),
            packing_sha256=self.packing.hexdigest(),
        )
