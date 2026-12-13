"""Onset-invariant, single-space-absorbing pre-tokenizer for V=4096 BPE + ByteFallback."""

from __future__ import annotations

import re
import string
from collections.abc import Sequence

ONSET_MARKER = "\u2581"  # '▁'

# All 10 entailment-lab relational symbols (longest-match-first order in regex).
PROTECTED_RELATIONAL_SYMBOLS: tuple[str, ...] = (
    ">>",
    "<<",
    "!=",
    "->",
    "<-",
    "⊃",
    "⊂",
    "=",
    ">",
    "<",
)
ONSET_SYMBOL_SET: frozenset[str] = frozenset(PROTECTED_RELATIONAL_SYMBOLS)

# 16 reserved control tokens (IDs 0..15) so Phase 2 never retrains the tokenizer.
CONTROL_TOKENS: tuple[str, ...] = (
    "<bos>",
    "<eos>",
    "<pad>",
    "<reg_0>",
    "<reg_1>",
    "<reg_2>",
    "<reg_3>",
    "<mem_start>",
    "<mem_end>",
    "<prefix_end>",
    "<ctrl_10>",
    "<ctrl_11>",
    "<ctrl_12>",
    "<ctrl_13>",
    "<ctrl_14>",
    "<ctrl_15>",
)

PINNED_ONSET_SYMBOLS: tuple[str, ...] = tuple(f"{ONSET_MARKER}{sym}" for sym in PROTECTED_RELATIONAL_SYMBOLS)
PINNED_ONSET_LETTERS: tuple[str, ...] = tuple(
    f"{ONSET_MARKER}{ch}" for ch in (string.ascii_uppercase + string.ascii_lowercase)
)
PINNED_DIGITS: tuple[str, ...] = tuple(string.digits)

_TOKEN_RE = re.compile(
    r"(>>|<<|!=|->|<-|⊃|⊂|=|>|<|--|//|\n| +|[A-Za-z]+|[0-9]|[^\sA-Za-z0-9])"
)


def _is_alpha_word(tok: str) -> bool:
    return bool(tok) and tok[0].isascii() and tok[0].isalpha()


def _is_onset_target(tok: str) -> bool:
    return _is_alpha_word(tok) or tok in ONSET_SYMBOL_SET


def pretokenize_pieces(text: str) -> list[str]:
    """Split text into onset-invariant pieces before intra-piece BPE.

    Invariants:
    - Absorbs a single leading space onto any `[A-Za-z]+` word or protected relational
      symbol (`'The cat'` -> `['▁The', '▁cat']`, zero wasted standalone space tokens).
    - Emits identical `▁`-prefixed word/symbol pieces after BOF, `' '`, `'\\n'`,
      multi-space runs (`'   wolf'` -> `['  ', '▁wolf']`), or non-joining punctuation
      (`'ANSWER:wolf'` -> `['▁ANSWER', ':', '▁wolf']`).
    - Keeps internal `alpha'alpha` and `alpha-alpha` trailing segments bare
      (`"can't"` -> `['▁can', "'", 't']`, `'double-u'` -> `['▁double', '-', 'u']`)
      so `'u'` in `'double-u'` never collides with standalone `'▁u'`.
    - Protects all 10 relational symbols and messy multi-char delimiters (`--`, `//`).
    """
    if not text:
        return []

    raw = _TOKEN_RE.findall(text)
    out: list[str] = []
    i = 0
    n = len(raw)

    while i < n:
        tok = raw[i]

        # Absorb at most one trailing space from a space run onto a following word or symbol.
        if tok[0] == " " and i + 1 < n and _is_onset_target(raw[i + 1]):
            if len(tok) > 1:
                out.append(" " * (len(tok) - 1))
            out.append(f"{ONSET_MARKER}{raw[i + 1]}")
            i += 2
            continue

        if _is_onset_target(tok):
            # Internal alpha-joiner-alpha (e.g. can't, John's, double-u, pull-out): keep trailing bare.
            is_internal_alpha_join = (
                _is_alpha_word(tok)
                and i >= 2
                and raw[i - 1] in ("'", "-")
                and _is_alpha_word(raw[i - 2])
            )
            if is_internal_alpha_join:
                out.append(tok)
            else:
                out.append(f"{ONSET_MARKER}{tok}")
        else:
            out.append(tok)
        i += 1

    return out


def detokenize_pieces(pieces: Sequence[str]) -> str:
    """Reconstruct readable plain text from onset-normalized pieces."""
    parts: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if piece.startswith(ONSET_MARKER):
            body = piece[len(ONSET_MARKER) :]
            if not parts or parts[-1].endswith("\n"):
                parts.append(body)
            else:
                parts.append(" " + body)
        else:
            parts.append(piece)
    return "".join(parts)
