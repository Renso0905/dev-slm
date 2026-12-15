"""Pure-Python, zero-leakage PFN-style procedural relational worlds generator (P2).

Generates varied natural-English multi-hop relational paragraphs, messy-separator lists,
and natural fact-to-question prose over ordinary non-benchmark English words strictly
disjoint from all 6 unmodified entailment-lab suites and all 53 held-out chains.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable
from dataclasses import dataclass

from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter

# Ordinary non-benchmark English words verified disjoint from all 6 entailment-lab suites.
# Using real English morphemes avoids bloating V=4096 BPE with artificial nonce tokens.
_CANDIDATE_ENTITIES: tuple[str, ...] = (
    # Living creatures (non-benchmark)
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
    "salmon",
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
    # Objects & tools (non-benchmark)
    "lantern",
    "whistle",
    "anvil",
    "kettle",
    "compass",
    "satchel",
    "goblet",
    "chalice",
    "spindle",
    "chisel",
    "mallet",
    "pulley",
    "buckle",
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
    "cushion",
    "banner",
    "shield",
    "helmet",
    "saddle",
    "stirrup",
    "anchor",
    # Nature & places (non-benchmark)
    "canyon",
    "glacier",
    "meadow",
    "prairie",
    "tundra",
    "lagoon",
    "estuary",
    "harbor",
    "summit",
    "ridge",
    "cavern",
    "grotto",
    "plateau",
    "island",
    "peninsula",
    "orchids",
    "cedar",
    "willow",
    "birch",
    "maple",
    "spruce",
    "juniper",
    "clover",
    "thistle",
    "pebble",
    "granite",
    "quartz",
    "basalt",
    "amber",
    "cobalt",
    # Everyday nouns / concepts (non-benchmark)
    "velvet",
    "linen",
    "burlap",
    "canvas",
    "copper",
    "nickel",
    "bronze",
    "pewter",
    "cinder",
    "emberly",
    "breeze",
    "squall",
    "drizzle",
    "monsoon",
    "aurora",
    "eclipse",
    "comet",
    "nebula",
    "quasar",
    "beacon",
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
)

# Disjoint adjective-like states for binary opposition worlds (non-benchmark).
_CANDIDATE_ADJECTIVES: tuple[str, ...] = (
    "brisk",
    "sluggish",
    "nimble",
    "clumsy",
    "lucid",
    "hazy",
    "vivid",
    "muted",
    "sturdy",
    "frail",
    "keen",
    "blunt",
    "calm",
    "frantic",
    "placid",
    "rowdy",
    "crisp",
    "soggy",
    "glossy",
    "matte",
    "dense",
    "sparse",
    "prompt",
    "tardy",
    "spry",
    "steep",
    "gentle",
    "narrow",
    "broad",
    "shallow",
    "hollow",
    "mellow",
    "tart",
    "savory",
    "bland",
    "ornate",
    "plain",
    "scarce",
    "ample",
    "rigid",
    "pliable",
    "opaque",
    "clear",
    "steady",
    "wobbly",
    "humble",
    "boastful",
    "thrifty",
    "lavish",
    "candid",
    "sly",
    "cheerful",
    "gloomy",
    "eager",
    "weary",
    "serene",
    "tense",
    "polished",
    "rustic",
    "lively",
)

# Include realistic multi-space messy delimiters so pinned multi-space tokens get pretraining coverage.
_MESSY_DELIMS: tuple[str, ...] = (
    " | ",
    "   |  ",
    " // ",
    "  // ",
    " ; ",
    " ;  ",
    " -- ",
    "   --  ",
    ", ",
    " · ",
    "   ·   ",
)
# Invented non-benchmark code words (strictly disjoint from all English spoken letter names).
_CODE_LABELS: tuple[str, ...] = (
    "kora",
    "velo",
    "mira",
    "talu",
    "sena",
    "daro",
    "pilo",
    "nema",
    "zora",
    "baku",
    "luma",
    "faro",
    "rova",
    "tika",
    "sola",
    "maku",
    "bira",
    "nora",
    "vaku",
    "zela",
)
_ALPHA_RE = re.compile(r"[A-Za-z]+")


def collect_entailment_lab_banned_words(seed: int = 42) -> frozenset[str]:
    """Collect every alpha word appearing in any entailment-lab eval suite + 53 held-out chains."""
    banned: set[str] = set()
    for ch in HELD_OUT_CHAIN_SPECS:
        for node in ch.nodes:
            banned.update(w.lower() for w in _ALPHA_RE.findall(node))

    try:
        from entailment_lab import entailment, intraverbal, lrffc, reading, vpmts  # type: ignore[import-not-found]
    except ImportError:
        return frozenset(banned)

    suites = (
        vpmts.build_vpmts_suite(seed=seed),
        vpmts.build_vpmts_sorting_suite(seed=seed),
        lrffc.build_lrffc_suite(seed=seed),
        intraverbal.build_intraverbal_suite(seed=seed),
        reading.build_reading_suite(seed=seed),
        entailment.build_entailment_suite(seed=seed),
    )
    for suite in suites:
        for episodes in suite.eval_rungs.values():
            for ep in episodes:
                for attr in ("sample_word", "target_word", "target_letter", "reference_answer"):
                    val = getattr(ep, attr, None)
                    if val:
                        banned.update(w.lower() for w in _ALPHA_RE.findall(str(val)))
                for ch_word in getattr(ep, "choices", ()):
                    banned.update(w.lower() for w in _ALPHA_RE.findall(str(ch_word)))
                for sw in getattr(ep, "shuffled_words", ()):
                    banned.update(w.lower() for w in _ALPHA_RE.findall(str(sw)))
    return frozenset(banned)


@dataclass(frozen=True)
class ProceduralWorldConfig:
    """Configuration for PFN-style procedural relational micro-world generation."""

    seed: int = 42
    include_messy_lists: bool = True
    include_qa_variation_sets: bool = True
    include_distractor_premises: bool = True
    latent_hop_prob: float = 0.45
    multi_turn_prob: float = 0.40
    min_chain_len: int = 3
    max_chain_len: int = 5


class ProceduralRelationalWorldGenerator:
    """Generates infinite zero-leakage relational deduction episodes (phi_r >= 4).

    Never uses any benchmark word from the 6 entailment-lab suites, never emits
    TASK:/ARRAY: evaluation prompt templates, and never pairs protected relational
    symbols (>, <, !=, etc.) with English relation words (preventing coord_sym_* leaks).
    """

    def __init__(self, cfg: ProceduralWorldConfig | None = None, *, banned_words: Iterable[str] | None = None) -> None:
        self.cfg = cfg or ProceduralWorldConfig()
        self._rng = random.Random(self.cfg.seed)
        self._leak_filter = ZeroLeakageParaphraseFilter()

        banned = (
            frozenset(w.lower() for w in banned_words)
            if banned_words is not None
            else collect_entailment_lab_banned_words(seed=self.cfg.seed)
        )
        self.banned_words = banned
        self.entities: tuple[str, ...] = tuple(w for w in _CANDIDATE_ENTITIES if w.lower() not in banned)
        self.adjectives: tuple[str, ...] = tuple(w for w in _CANDIDATE_ADJECTIVES if w.lower() not in banned)
        self.code_labels: tuple[str, ...] = tuple(w for w in _CODE_LABELS if w.lower() not in banned)
        if len(self.entities) < 20:
            raise RuntimeError(f"Insufficient disjoint procedural entities ({len(self.entities)} < 20)")
        if len(self.adjectives) < 12:
            raise RuntimeError(f"Insufficient disjoint procedural adjectives ({len(self.adjectives)} < 12)")
        if len(self.code_labels) < 10:
            raise RuntimeError(f"Insufficient disjoint procedural code labels ({len(self.code_labels)} < 10)")

    def _sample_nodes(self, n: int, *, use_adj: bool = False) -> list[str]:
        pool = self.adjectives if use_adj else self.entities
        return self._rng.sample(pool, n)

    def _sample_distractor_premises(self, exclude: set[str], *, use_adj: bool = False) -> list[str]:
        """Emit 1-2 unrelated premise sentences so the model must filter distractors in-context."""
        if not self.cfg.include_distractor_premises or self._rng.random() >= 0.65:
            return []
        pool = [w for w in (self.adjectives if use_adj else self.entities) if w not in exclude]
        if len(pool) < 4:
            return []
        n_dist = self._rng.randint(1, 2)
        picks = self._rng.sample(pool, n_dist * 2)
        templates = (
            "{a} is the opposite of {b}."
            if use_adj
            else self._rng.choice(
                (
                    "{a} is bigger than {b}.",
                    "{a} contains {b}.",
                    "{a} comes before {b}.",
                    "{a} means the same as {b}.",
                )
            )
        )
        return [templates.format(a=picks[2 * k], b=picks[2 * k + 1]) for k in range(n_dist)]

    def _pick_headers(self) -> tuple[str, str]:
        """Return varied Title-Case or ALL-CAPS (options_hdr, answer_hdr) without benchmark templates."""
        if self._rng.random() < 0.35:
            return self._rng.choice((("OPTIONS:", "REPLY:"), ("CANDIDATES:", "ANSWER:"), ("CHOICES:", "ANSWER:")))
        return self._rng.choice((("Choices:", "Answer:"), ("Options:", "Answer:")))

    def _format_options_block(self, opts: list[str]) -> str:
        """Render candidate options as clean numbered/bulleted lists or messy multi-space arrays."""
        roll = self._rng.random()
        if roll < 0.40:
            return "\n" + "\n".join(f"{idx + 1}. {opt}" for idx, opt in enumerate(opts))
        if roll < 0.55:
            return "\n" + "\n".join(f"- {opt}" for opt in opts)
        sep = self._rng.choice(_MESSY_DELIMS) if self.cfg.include_messy_lists else ", "
        if self._rng.random() < 0.50:
            # Multi-line messy layout without parentheses (mirrors cluttered prose/table separators).
            mid = max(1, len(opts) // 2)
            lead = " " * self._rng.randint(1, 3)
            return f"\n{lead}{sep.join(opts[:mid])}\n{lead}{sep.join(opts[mid:])}"
        return f" ({sep.join(opts)})"

    def _assemble_world(
        self,
        premises: list[str],
        derived: list[str],
        qa_line: str | None,
    ) -> str:
        """Combine premises, optional explicit derivation, and Q&A with natural newline structure.

        With probability `latent_hop_prob` (when `qa_line` is present), omits the spoon-fed
        derivation paragraph so the model must deduce inversions and multi-hop answers directly
        from the shuffled premises instead of copying from the sentence right above the question.
        """
        use_newlines = self._rng.random() < 0.70
        sep_inner = "\n" if (use_newlines and self._rng.random() < 0.60) else " "
        para_sep = "\n\n" if use_newlines else " "

        blocks: list[str] = [sep_inner.join(premises)]
        skip_derivation = qa_line is not None and (self._rng.random() < self.cfg.latent_hop_prob)
        if derived and not skip_derivation:
            blocks.append(" ".join(derived))
        if qa_line is not None:
            blocks.append(qa_line)
        return para_sep.join(blocks)

    def _render_coordination(self, nodes: list[str]) -> str:
        premises = [f"{nodes[i]} means the same as {nodes[i + 1]}." for i in range(len(nodes) - 1)]
        premises.extend(self._sample_distractor_premises(set(nodes)))
        if self._rng.random() < 0.7:
            self._rng.shuffle(premises)

        derived: list[str] = []
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i + 1]
            derived.append(f"Because {a} means the same as {b}, {b} means the same as {a}.")
        for i in range(len(nodes)):
            for j in range(i + 2, len(nodes)):
                a, z = nodes[i], nodes[j]
                derived.append(f"Following the chain, {a} means the same as {z}, and {z} also means the same as {a}.")
        self._rng.shuffle(derived)
        derived = derived[:4]

        qa_line: str | None = None
        if self.cfg.include_qa_variation_sets and self._rng.random() < 0.80:
            # Mix 1-hop mutual reversals (B -> A) and multi-hop combinatorial queries (A <-> Z).
            if self._rng.random() < 0.45:
                i = self._rng.randrange(len(nodes) - 1)
                query_node, ans_node = nodes[i + 1], nodes[i]
            elif self._rng.random() < 0.5:
                query_node, ans_node = nodes[0], nodes[-1]
            else:
                query_node, ans_node = nodes[-1], nodes[0]
            distractors = self._rng.sample([e for e in self.entities if e not in nodes], 3)
            opts = [ans_node, *distractors]
            self._rng.shuffle(opts)
            opt_str = self._format_options_block(opts)
            opt_hdr, ans_hdr = self._pick_headers()
            qa_line = f"{opt_hdr}{opt_str}\nWhich word means the same as {query_node}?\n{ans_hdr} {ans_node}"
        return self._assemble_world(premises, derived, qa_line)

    def _render_comparative(self, nodes: list[str]) -> str:
        if self._rng.random() < 0.5:
            fwd, inv = "is bigger than", "is smaller than"
        else:
            fwd, inv = "is faster than", "is slower than"

        premises = [f"{nodes[i]} {fwd} {nodes[i + 1]}." for i in range(len(nodes) - 1)]
        premises.extend(self._sample_distractor_premises(set(nodes)))
        if self._rng.random() < 0.7:
            self._rng.shuffle(premises)

        derived: list[str] = []
        for i in range(len(nodes) - 1):
            derived.append(f"Therefore, {nodes[i + 1]} {inv} {nodes[i]}.")
        for i in range(len(nodes)):
            for j in range(i + 2, len(nodes)):
                a, z = nodes[i], nodes[j]
                if self._rng.random() < 0.5:
                    derived.append(f"Putting the facts together, {a} {fwd} {z}, so {z} {inv} {a}.")
                else:
                    derived.append(f"Since the order continues across steps, {z} {inv} {a} and {a} {fwd} {z}.")
        self._rng.shuffle(derived)
        derived = derived[:4]

        qa_line: str | None = None
        if self.cfg.include_qa_variation_sets and self._rng.random() < 0.80:
            # Mix 1-hop mutual inversions (B inv A) and full-chain multi-hop queries in both directions.
            if self._rng.random() < 0.40:
                i = self._rng.randrange(len(nodes) - 1)
                hi, lo = nodes[i], nodes[i + 1]
            else:
                hi, lo = nodes[0], nodes[-1]
            distractors = self._rng.sample([e for e in self.entities if e not in nodes], 3)
            opt_hdr, ans_hdr = self._pick_headers()
            if self._rng.random() < 0.5:
                opts = [hi, *distractors]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhich one {fwd} {lo}?\n{ans_hdr} {hi}"
            else:
                opts = [lo, *distractors]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhich one {inv} {hi}?\n{ans_hdr} {lo}"
        return self._assemble_world(premises, derived, qa_line)

    def _render_opposition(self, nodes: list[str]) -> str:
        # Enforce alternating parity: A != B, B != C, [C != D] -> A == C, B == D, A != D!
        premises = [f"{nodes[i]} is the opposite of {nodes[i + 1]}." for i in range(len(nodes) - 1)]
        premises.extend(self._sample_distractor_premises(set(nodes), use_adj=True))
        if self._rng.random() < 0.7:
            self._rng.shuffle(premises)

        derived: list[str] = []
        for i in range(len(nodes) - 1):
            derived.append(f"In reverse, {nodes[i + 1]} is the opposite of {nodes[i]}.")
        for i in range(len(nodes) - 2):
            a, mid, c = nodes[i], nodes[i + 1], nodes[i + 2]
            derived.append(
                f"Because {a} is the opposite of {mid} and {mid} is the opposite of {c}, "
                f"{a} means the same as {c} and {c} means the same as {a}, not {mid}."
            )
        if len(nodes) >= 4:
            a, d = nodes[0], nodes[3]
            derived.append(f"Across three flips, {a} is the opposite of {d} and {d} is the opposite of {a}.")

        qa_line: str | None = None
        if self.cfg.include_qa_variation_sets and self._rng.random() < 0.85:
            a, mid, c = nodes[0], nodes[1], nodes[2]
            distractors = self._rng.sample([w for w in self.adjectives if w not in nodes], 3)
            opt_hdr, ans_hdr = self._pick_headers()
            r = self._rng.random()
            if r < 0.45:
                # 2-hop double-opposite -> same-as (`c` is unique same-as `a`; `mid` is true opposite trap).
                opts = [c, mid, *distractors[:2]]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhich word means the same as {a}?\n{ans_hdr} {c}"
            elif r < 0.78 or len(nodes) < 4:
                # 1-hop mutual reversal (`mid != a`): exclude `c` (also opposite of `mid`!) so `a` is unique.
                # When len(nodes) >= 4, `nodes[3]` has the SAME polarity as `mid`, serving as a clean trap.
                if len(nodes) >= 4:
                    opts = [a, nodes[3], *distractors[:2]]
                else:
                    opts = [a, *distractors[:3]]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhich word is the opposite of {mid}?\n{ans_hdr} {a}"
            else:
                # 3-hop parity flip (`a != d`): exclude `mid` (also opposite of `a`!) and keep `c` as same-as trap.
                d = nodes[3]
                opts = [d, c, *distractors[:2]]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhich word is the opposite of {a}?\n{ans_hdr} {d}"
        return self._assemble_world(premises, derived, qa_line)

    def _render_hierarchical(self, nodes: list[str]) -> str:
        premises = [f"{nodes[i]} contains {nodes[i + 1]}." for i in range(len(nodes) - 1)]
        premises.extend(self._sample_distractor_premises(set(nodes)))
        if self._rng.random() < 0.7:
            self._rng.shuffle(premises)

        derived: list[str] = []
        for i in range(len(nodes) - 1):
            derived.append(f"So {nodes[i + 1]} is inside {nodes[i]}.")
        for i in range(len(nodes)):
            for j in range(i + 2, len(nodes)):
                outer, inner = nodes[i], nodes[j]
                derived.append(f"By containment, {outer} contains {inner}, and {inner} is inside {outer}.")
        self._rng.shuffle(derived)
        derived = derived[:4]

        qa_line: str | None = None
        if self.cfg.include_qa_variation_sets and self._rng.random() < 0.80:
            if self._rng.random() < 0.40:
                i = self._rng.randrange(len(nodes) - 1)
                outer, inner = nodes[i], nodes[i + 1]
            else:
                outer, inner = nodes[0], nodes[-1]
            distractors = self._rng.sample([e for e in self.entities if e not in nodes], 3)
            opt_hdr, ans_hdr = self._pick_headers()
            if self._rng.random() < 0.55:
                opts = [outer, *distractors]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhat is {inner} inside?\n{ans_hdr} {outer}"
            else:
                opts = [inner, *distractors]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhat does {outer} contain?\n{ans_hdr} {inner}"
        return self._assemble_world(premises, derived, qa_line)

    def _render_temporal(self, nodes: list[str]) -> str:
        premises = [f"{nodes[i]} comes before {nodes[i + 1]}." for i in range(len(nodes) - 1)]
        premises.extend(self._sample_distractor_premises(set(nodes)))
        if self._rng.random() < 0.7:
            self._rng.shuffle(premises)

        derived: list[str] = []
        for i in range(len(nodes) - 1):
            derived.append(f"Thus {nodes[i + 1]} comes after {nodes[i]}.")
        for i in range(len(nodes)):
            for j in range(i + 2, len(nodes)):
                early, late = nodes[i], nodes[j]
                derived.append(f"In sequence, {early} comes before {late}, and {late} comes after {early}.")
        self._rng.shuffle(derived)
        derived = derived[:4]

        qa_line: str | None = None
        if self.cfg.include_qa_variation_sets and self._rng.random() < 0.80:
            if self._rng.random() < 0.40:
                i = self._rng.randrange(len(nodes) - 1)
                early, late = nodes[i], nodes[i + 1]
            else:
                early, late = nodes[0], nodes[-1]
            distractors = self._rng.sample([e for e in self.entities if e not in nodes], 3)
            opt_hdr, ans_hdr = self._pick_headers()
            if self._rng.random() < 0.55:
                opts = [late, *distractors]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhich happens after {early}?\n{ans_hdr} {late}"
            else:
                opts = [early, *distractors]
                self._rng.shuffle(opts)
                opt_str = self._format_options_block(opts)
                qa_line = f"{opt_hdr}{opt_str}\nWhich comes before {late}?\n{ans_hdr} {early}"
        return self._assemble_world(premises, derived, qa_line)

    def _render_messy_identical_and_category_set(self) -> str:
        """Varied natural-English list matching & multi-attribute decoy passages (helps VP-MTS/LRFFC)."""
        opt_hdr, ans_hdr = self._pick_headers()
        roll = self._rng.random()
        if roll < 0.35:
            chosen = self._rng.sample(self.entities, 6)
            target = chosen[0]
            shuffled = list(chosen)
            self._rng.shuffle(shuffled)
            opt_str = self._format_options_block(shuffled)
            return f"Items listed:{opt_str}\nFind the exact match for {target} in the list.\n{ans_hdr} {target}"

        # Multi-attribute conjunction passage with partial-match decoys (2 or 3 attributes).
        chosen = self._rng.sample(self.entities, 6)
        adjs = self._rng.sample(self.adjectives, 6)
        if roll < 0.70:
            desc_lines = [
                f"The {chosen[0]} is {adjs[0]} and {adjs[1]}.",
                f"The {chosen[1]} is {adjs[0]} and {adjs[2]}.",
                f"The {chosen[2]} is {adjs[3]} and {adjs[1]}.",
                f"The {chosen[3]} is {adjs[2]} and {adjs[3]}.",
            ]
            question = f"Which one is both {adjs[0]} and {adjs[1]}?"
        else:
            # 3-component conjunction with partial-match sibling decoys inside a short scene paragraph.
            desc_lines = [
                f"Near the edge sits a {adjs[0]}, {adjs[1]}, and {adjs[2]} {chosen[0]}.",
                f"Beside it rests a {adjs[0]}, {adjs[1]}, and {adjs[3]} {chosen[1]}.",
                f"Further along lies a {adjs[0]}, {adjs[4]}, and {adjs[2]} {chosen[2]}.",
                f"At the corner waits a {adjs[5]}, {adjs[1]}, and {adjs[2]} {chosen[3]}.",
            ]
            question = f"Which one is {adjs[0]}, {adjs[1]}, and {adjs[2]}?"
        self._rng.shuffle(desc_lines)
        opts = chosen[:5]
        self._rng.shuffle(opts)
        opt_str2 = self._format_options_block(opts)
        ctx_hdr = self._rng.choice(("Context:\n", "CONTEXT:\n", ""))
        return f"{ctx_hdr}" + "\n".join(desc_lines) + f"\n\n{opt_hdr}{opt_str2}\n{question}\n{ans_hdr} {chosen[0]}"

    def _render_symbol_indirection(self) -> str:
        """Case-sensitive symbolic label-to-letter indirection using invented non-benchmark code words."""
        import string as _string

        n_pairs = self._rng.randint(3, 5)
        codes = self._rng.sample(self.code_labels, n_pairs)
        letters = self._rng.sample(list(_string.ascii_uppercase), n_pairs)
        facts = [
            f"The code {code} stands for uppercase {ch} and lowercase {ch.lower()}."
            for code, ch in zip(codes, letters, strict=True)
        ]
        self._rng.shuffle(facts)
        use_upper = self._rng.random() < 0.5
        target_code = codes[0]
        target_ch = letters[0] if use_upper else letters[0].lower()
        case_word = "uppercase" if use_upper else "lowercase"
        pool_letters = [ch if use_upper else ch.lower() for ch in letters]
        self._rng.shuffle(pool_letters)
        opt_str = self._format_options_block(pool_letters)
        opt_hdr, ans_hdr = self._pick_headers()
        return (
            "\n".join(facts)
            + f"\n\n{opt_hdr}{opt_str}\nFind the {case_word} letter for {target_code}.\n{ans_hdr} {target_ch}"
        )

    def _generate_single_world(self, kind: str) -> str:
        chain_len = self._rng.randint(self.cfg.min_chain_len, self.cfg.max_chain_len)
        if kind == "coordination":
            return self._render_coordination(self._sample_nodes(chain_len))
        if kind == "comparative":
            return self._render_comparative(self._sample_nodes(chain_len))
        if kind == "opposition":
            return self._render_opposition(self._sample_nodes(min(4, chain_len), use_adj=True))
        if kind == "hierarchical":
            return self._render_hierarchical(self._sample_nodes(chain_len))
        if kind == "temporal":
            return self._render_temporal(self._sample_nodes(chain_len))
        if kind == "symbol_indirection":
            return self._render_symbol_indirection()
        return self._render_messy_identical_and_category_set()

    def generate_doc(self) -> str:
        """Generate one zero-leakage relational deduction document verified by ZeroLeakageParaphraseFilter."""
        for _ in range(16):
            kind = self._rng.choices(
                (
                    "coordination",
                    "comparative",
                    "opposition",
                    "hierarchical",
                    "temporal",
                    "list_conjunction",
                    "symbol_indirection",
                ),
                weights=(0.15, 0.19, 0.20, 0.14, 0.12, 0.12, 0.08),
                k=1,
            )[0]
            # Bundle 2-3 episodes separated by \n\n to train multi-shot in-context task induction natively.
            n_turns = self._rng.randint(2, 3) if self._rng.random() < self.cfg.multi_turn_prob else 1
            parts = [self._generate_single_world(kind) for _ in range(n_turns)]
            doc = "\n\n".join(parts)

            if self._leak_filter.is_safe_document(doc):
                return doc
        raise RuntimeError("Failed to generate a zero-leakage procedural relational document.")

    def iter_docs(self, count: int | None = None) -> Iterable[str]:
        """Yield `count` documents (or infinite stream if count is None)."""
        emitted = 0
        while count is None or emitted < count:
            yield self.generate_doc()
            emitted += 1
