"""Sentence-level 53-chain zero-leakage paraphrase filter for external pretraining corpora."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from dev_slm.tokenizer.pretokenizer import PROTECTED_RELATIONAL_SYMBOLS

# Five held-out entailment chains that naturally have |i-j| >= 2 lexical co-occurrences
# inside entailment-lab's own unmodified lrffc word_prediction_corpus.
CROSS_SUITE_COOCCURRING_CHAIN_IDS: frozenset[str] = frozenset(
    {
        "hier_bakery",
        "hier_clinic",
        "coord_ocean",
        "hier_orchard",
        "temp_bread_life",
    }
)


@dataclass(frozen=True)
class HeldOutChainSpec:
    """Minimal specification of one held-out entailment chain for zero-leakage filtering."""

    chain_id: str
    frame: str
    inverse_rel: str
    nodes: tuple[str, ...]


# Canonical snapshot of all 53 held-out chains from entailment_lab.entailment.relations
# (verified against live entailment_lab in tests when available; also enables CPU-only CI).
HELD_OUT_CHAIN_SPECS: tuple[HeldOutChainSpec, ...] = (
    # 9 Symbol Coordination chains (sym_eq is MET warm-up)
    HeldOutChainSpec("coord_sym_gt", "coordination", "SAME_AS", (">", "bigger", "greater")),
    HeldOutChainSpec("coord_sym_lt", "coordination", "SAME_AS", ("<", "smaller", "less")),
    HeldOutChainSpec("coord_sym_fast", "coordination", "SAME_AS", (">>", "faster", "swifter")),
    HeldOutChainSpec("coord_sym_slow", "coordination", "SAME_AS", ("<<", "slower", "gradual")),
    HeldOutChainSpec("coord_sym_opp", "coordination", "SAME_AS", ("!=", "opposite", "contrary")),
    HeldOutChainSpec("coord_sym_contains", "coordination", "SAME_AS", ("⊃", "contains", "holds")),
    HeldOutChainSpec("coord_sym_inside", "coordination", "SAME_AS", ("⊂", "inside", "within")),
    HeldOutChainSpec("coord_sym_before", "coordination", "SAME_AS", ("->", "before", "earlier")),
    HeldOutChainSpec("coord_sym_after", "coordination", "SAME_AS", ("<-", "after", "later")),
    # 10 Word Coordination chains (seat, stone are MET warm-up)
    HeldOutChainSpec("coord_rabbit", "coordination", "SAME_AS", ("bunny", "rabbit", "hare")),
    HeldOutChainSpec("coord_bucket", "coordination", "SAME_AS", ("pail", "bucket", "tub")),
    HeldOutChainSpec("coord_woods", "coordination", "SAME_AS", ("woods", "forest", "timberland")),
    HeldOutChainSpec("coord_car", "coordination", "SAME_AS", ("car", "auto", "sedan")),
    HeldOutChainSpec("coord_ocean", "coordination", "SAME_AS", ("ocean", "sea", "deep")),
    HeldOutChainSpec("coord_boat", "coordination", "SAME_AS", ("boat", "vessel", "craft")),
    HeldOutChainSpec("coord_doctor", "coordination", "SAME_AS", ("doctor", "physician", "medic")),
    HeldOutChainSpec("coord_baby", "coordination", "SAME_AS", ("baby", "infant", "newborn")),
    HeldOutChainSpec("coord_hat", "coordination", "SAME_AS", ("cap", "hat", "headgear")),
    HeldOutChainSpec("coord_cup", "coordination", "SAME_AS", ("mug", "cup", "tumbler")),
    # 10 Comparative chains (mammal, air are MET warm-up)
    HeldOutChainSpec("size_predator", "comparative", "SMALLER_THAN", ("bear", "wolf", "fox")),
    HeldOutChainSpec("size_road", "comparative", "SMALLER_THAN", ("bus", "van", "bike")),
    HeldOutChainSpec("size_landform", "comparative", "SMALLER_THAN", ("mountain", "hill", "mound")),
    HeldOutChainSpec("size_waterbody", "comparative", "SMALLER_THAN", ("lake", "pond", "puddle")),
    HeldOutChainSpec("size_plant", "comparative", "SMALLER_THAN", ("oak", "shrub", "sprout")),
    HeldOutChainSpec("size_bird", "comparative", "SMALLER_THAN", ("eagle", "crow", "wren")),
    HeldOutChainSpec("size_fruit", "comparative", "SMALLER_THAN", ("watermelon", "apple", "grape")),
    HeldOutChainSpec("size_dwelling", "comparative", "SMALLER_THAN", ("mansion", "cottage", "tent")),
    HeldOutChainSpec("speed_runner", "comparative", "SLOWER_THAN", ("cheetah", "deer", "turtle")),
    HeldOutChainSpec("speed_rail", "comparative", "SLOWER_THAN", ("train", "scooter", "snail")),
    # 8 Opposition chains (size, speed are MET warm-up)
    HeldOutChainSpec("opp_mood", "opposition", "OPPOSITE_OF", ("happy", "sad", "glad")),
    HeldOutChainSpec("opp_light", "opposition", "OPPOSITE_OF", ("bright", "dim", "radiant")),
    HeldOutChainSpec("opp_sound", "opposition", "OPPOSITE_OF", ("loud", "quiet", "noisy")),
    HeldOutChainSpec("opp_order", "opposition", "OPPOSITE_OF", ("clean", "dirty", "tidy")),
    HeldOutChainSpec("opp_moisture", "opposition", "OPPOSITE_OF", ("wet", "dry", "damp")),
    HeldOutChainSpec("opp_texture", "opposition", "OPPOSITE_OF", ("hard", "soft", "solid")),
    HeldOutChainSpec("opp_height", "opposition", "OPPOSITE_OF", ("tall", "short", "high")),
    HeldOutChainSpec("opp_courage", "opposition", "OPPOSITE_OF", ("brave", "timid", "bold")),
    # 8 Hierarchical chains (nation, school are MET warm-up)
    HeldOutChainSpec("hier_grove", "hierarchical", "INSIDE", ("park", "grove", "tree", "leaf")),
    HeldOutChainSpec("hier_coast", "hierarchical", "INSIDE", ("bay", "reef", "tidepool", "shell")),
    HeldOutChainSpec("hier_library", "hierarchical", "INSIDE", ("library", "wing", "shelf", "book")),
    HeldOutChainSpec("hier_clinic", "hierarchical", "INSIDE", ("hospital", "floor", "ward", "bed")),
    HeldOutChainSpec("hier_orchard", "hierarchical", "INSIDE", ("farm", "orchard", "branch", "peach")),
    HeldOutChainSpec("hier_bakery", "hierarchical", "INSIDE", ("bakery", "kitchen", "oven", "loaf")),
    HeldOutChainSpec("hier_railcar", "hierarchical", "INSIDE", ("locomotive", "coach", "cabin", "seat")),
    HeldOutChainSpec("hier_globe", "hierarchical", "INSIDE", ("planet", "continent", "valley", "village")),
    # 8 Temporal chains (day, seasons are MET warm-up)
    HeldOutChainSpec("temp_tree_life", "temporal", "AFTER", ("acorn", "seedling", "sapling", "timber")),
    HeldOutChainSpec("temp_frog_life", "temporal", "AFTER", ("spawn", "tadpole", "froglet", "frog")),
    HeldOutChainSpec("temp_moth_life", "temporal", "AFTER", ("egg", "caterpillar", "cocoon", "butterfly")),
    HeldOutChainSpec("temp_bread_life", "temporal", "AFTER", ("flour", "dough", "rising", "bread")),
    HeldOutChainSpec("temp_fire_life", "temporal", "AFTER", ("spark", "flame", "ember", "ash")),
    HeldOutChainSpec("temp_human_life", "temporal", "AFTER", ("toddler", "child", "teen", "adult")),
    HeldOutChainSpec("temp_weekdays", "temporal", "AFTER", ("monday", "tuesday", "wednesday", "thursday")),
    HeldOutChainSpec("temp_months", "temporal", "AFTER", ("january", "february", "march", "april")),
)

INVERSE_RELATION_CUES: dict[str, frozenset[str]] = {
    "SAME_AS": frozenset({"same", "equals", "equal", "means", "synonym", "also", "called", "="}),
    "SMALLER_THAN": frozenset({"smaller", "tinier", "littler", "less", "shorter", "<"}),
    "SLOWER_THAN": frozenset({"slower", "gradual", "behind", "<<"}),
    "OPPOSITE_OF": frozenset({"opposite", "antonym", "contrary", "not", "unlike", "!="}),
    "INSIDE": frozenset({"inside", "within", "in", "part", "belongs", "⊂"}),
    "AFTER": frozenset({"after", "later", "follows", "following", "behind", "next", "then", "<-"}),
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_INTRA_LINE_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NEWLINE_RUN_RE = re.compile(r"(\n+)")
_TERM_RE = re.compile(
    r"(" + "|".join(re.escape(s) for s in PROTECTED_RELATIONAL_SYMBOLS) + r"|[A-Za-z]+)"
)


def load_held_out_chains() -> tuple[HeldOutChainSpec, ...]:
    """Load the 53 held-out chains dynamically from entailment_lab if installed, else snapshot."""
    try:
        from entailment_lab.entailment.relations import ALL_RELATIONAL_CHAINS  # type: ignore[import-not-found]
    except ImportError:
        return HELD_OUT_CHAIN_SPECS

    return tuple(
        HeldOutChainSpec(
            chain_id=c.chain_id,
            frame=c.frame.value,
            inverse_rel=c.inverse_rel,
            nodes=tuple(c.nodes),
        )
        for c in ALL_RELATIONAL_CHAINS
        if not c.is_met_warmup
    )


def extract_lexical_terms(sentence: str) -> list[str]:
    """Extract lowercase alpha words and protected relational symbols in order."""
    return [tok.lower() if tok[0].isalpha() else tok for tok in _TERM_RE.findall(sentence)]


@dataclass
class FilterStats:
    total_sentences: int = 0
    retained_sentences: int = 0
    dropped_combinatorial: int = 0
    dropped_mutual_inverse: int = 0

    @property
    def dropped_total(self) -> int:
        return self.dropped_combinatorial + self.dropped_mutual_inverse

    def to_dict(self) -> dict[str, int]:
        return {
            "total_sentences": self.total_sentences,
            "retained_sentences": self.retained_sentences,
            "dropped_combinatorial": self.dropped_combinatorial,
            "dropped_mutual_inverse": self.dropped_mutual_inverse,
            "dropped_total": self.dropped_total,
        }


class ZeroLeakageParaphraseFilter:
    """Removes sentences containing derived combinatorial pairs or inverse paraphrases."""

    def __init__(self, chains: Sequence[HeldOutChainSpec] | None = None) -> None:
        self.chains: tuple[HeldOutChainSpec, ...] = tuple(chains) if chains is not None else load_held_out_chains()
        # Index: term -> list of chain indices containing that term (fast O(sentence_len) check).
        self._term_to_chains: dict[str, list[int]] = {}
        self._normalized_nodes: list[tuple[str, ...]] = []
        for idx, ch in enumerate(self.chains):
            norm_nodes = tuple(n.lower() if n[0].isalpha() else n for n in ch.nodes)
            self._normalized_nodes.append(norm_nodes)
            for node in norm_nodes:
                self._term_to_chains.setdefault(node, []).append(idx)

    def check_sentence(self, sentence: str) -> str | None:
        """Return leak reason ('combinatorial:<chain_id>' or 'mutual_inverse:<chain_id>') or None."""
        terms = extract_lexical_terms(sentence)
        if len(terms) < 2:
            return None

        # Map each present term to its first & last positions in the sentence.
        positions: dict[str, tuple[int, int]] = {}
        for pos, term in enumerate(terms):
            if term in positions:
                positions[term] = (positions[term][0], pos)
            else:
                positions[term] = (pos, pos)

        candidate_chains: set[int] = set()
        for term in positions:
            if term in self._term_to_chains:
                candidate_chains.update(self._term_to_chains[term])

        if not candidate_chains:
            return None

        term_set = set(positions.keys())

        for idx in candidate_chains:
            ch = self.chains[idx]
            nodes = self._normalized_nodes[idx]
            present_indices = [i for i, node in enumerate(nodes) if node in positions]
            if len(present_indices) < 2:
                continue

            # 1. Any |i - j| >= 2 derived combinatorial pair in the same sentence.
            if present_indices[-1] - present_indices[0] >= 2:
                return f"combinatorial:{ch.chain_id}"

            # 2. Adjacent reverse pair (nodes[i+1] appearing before nodes[i]) with inverse cue.
            cues = INVERSE_RELATION_CUES.get(ch.inverse_rel, frozenset())
            if term_set & cues:
                for i in range(len(nodes) - 1):
                    a, b = nodes[i], nodes[i + 1]
                    if a in positions and b in positions:
                        # b appears strictly before a -> inverse ordering (B ... inv_cue ... A)
                        if positions[b][0] < positions[a][1]:
                            return f"mutual_inverse:{ch.chain_id}"
        return None

    def filter_document(self, text: str, stats: FilterStats | None = None) -> str:
        """Filter out leaking sentences from a document while preserving clean sentences and newlines."""
        parts = _NEWLINE_RUN_RE.split(text)
        out_chunks: list[str] = []
        pending_sep = ""

        for part in parts:
            if not part:
                continue
            if part[0] == "\n":
                if out_chunks:
                    sep = "\n\n" if len(part) >= 2 else "\n"
                    if len(sep) > len(pending_sep):
                        pending_sep = sep
                continue

            raw_sents = [s.strip() for s in _INTRA_LINE_SENT_SPLIT_RE.split(part) if s.strip()]
            kept_line: list[str] = []
            for sent in raw_sents:
                if stats is not None:
                    stats.total_sentences += 1
                reason = self.check_sentence(sent)
                if reason is None:
                    kept_line.append(sent)
                    if stats is not None:
                        stats.retained_sentences += 1
                elif stats is not None:
                    if reason.startswith("combinatorial:"):
                        stats.dropped_combinatorial += 1
                    else:
                        stats.dropped_mutual_inverse += 1

            if kept_line:
                if out_chunks:
                    out_chunks.append(pending_sep or "\n")
                out_chunks.append(" ".join(kept_line))
                pending_sep = ""

        return "".join(out_chunks)

    def is_safe_document(self, text: str) -> bool:
        """Return True iff zero sentences in text trigger combinatorial or mutual-inverse leakage."""
        stats = FilterStats()
        self.filter_document(text, stats=stats)
        return stats.dropped_combinatorial == 0 and stats.dropped_mutual_inverse == 0

    def filter_documents(self, docs: Iterable[str]) -> tuple[list[str], FilterStats]:
        """Filter an iterable of documents and return cleaned non-empty docs + audit stats."""
        stats = FilterStats()
        cleaned: list[str] = []
        for doc in docs:
            out = self.filter_document(doc, stats=stats)
            if out:
                cleaned.append(out)
        return cleaned, stats
