"""V=4096 onset-invariant BPE + ByteFallback tokenizer wrapper."""

from __future__ import annotations

import json
import re
import string
from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Split
from tokenizers.trainers import BpeTrainer

from dev_slm.tokenizer.pretokenizer import (
    CAPS_TOKEN,
    CONTROL_TOKENS,
    ONSET_MARKER,
    PINNED_EXTRA_DELIMITERS,
    PINNED_ONSET_LETTERS,
    PINNED_ONSET_SYMBOLS,
    detokenize_pieces,
    pretokenize_pieces,
)

_PIECE_SENTINEL = "\u0000"
_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-F]{2})>$")
_BYTE_TOKENS: tuple[str, ...] = tuple(f"<0x{b:02X}>" for b in range(256))


def _required_pinned_merges() -> list[tuple[str, str]]:
    """Return ordered BPE merge pairs required to materialize all pinned symbols, letters, and delimiters."""
    merges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(pair: tuple[str, str]) -> None:
        if pair not in seen:
            seen.add(pair)
            merges.append(pair)

    for target in (*PINNED_ONSET_SYMBOLS, *PINNED_ONSET_LETTERS):
        cur = target[0]
        for ch in target[1:]:
            _add((cur, ch))
            cur = cur + ch

    # Exact BPE merge dependencies for messy delimiters & multi-space runs:
    # BPE applies (' ', ' ') first across '    ' -> ['  ', '  '], so '    ' requires ('  ', '  ').
    for delim in PINNED_EXTRA_DELIMITERS:
        if delim == "    ":
            _add((" ", " "))
            _add(("  ", "  "))
        else:
            cur = delim[0]
            for ch in delim[1:]:
                _add((cur, ch))
                cur = cur + ch
    return merges


def _ensure_pinned_merges(tok: Tokenizer, *, vocab_size: int, initial_alphabet: Sequence[str]) -> Tokenizer:
    """Guarantee every pinned symbol & letter exists as a single BPE merge at exact vocab_size."""
    data = json.loads(tok.to_str())
    vocab: dict[str, int] = data["model"]["vocab"]
    raw_merges = data["model"]["merges"]
    is_list_merge = bool(raw_merges and isinstance(raw_merges[0], list))
    merges: list[tuple[str, str]] = [
        (m[0], m[1]) if isinstance(m, list) else tuple(m.split(" ", 1))  # type: ignore[misc]
        for m in raw_merges
    ]

    req_merges = _required_pinned_merges()
    existing_pairs = set(merges)
    missing_merges = [p for p in req_merges if p not in existing_pairs]
    if not missing_merges and len(vocab) <= vocab_size:
        return tok

    # Any token needed by controls, byte fallback, initial alphabet, or pinned merges cannot be dropped.
    protected: set[str] = set(CONTROL_TOKENS) | set(_BYTE_TOKENS) | set(initial_alphabet)
    for a, b in req_merges:
        protected.add(a)
        protected.add(b)
        protected.add(a + b)

    need_to_free = max(0, (len(vocab) + len(missing_merges)) - vocab_size)
    kept_merges: list[tuple[str, str]] = []
    removed_tokens: set[str] = set()

    # Walk backwards to preserve topological dependencies of kept merges.
    for a, b in reversed(merges):
        merged = a + b
        if need_to_free > 0 and merged not in protected:
            removed_tokens.add(merged)
            need_to_free -= 1
        else:
            kept_merges.append((a, b))
            protected.add(a)
            protected.add(b)
    kept_merges.reverse()

    ordered_tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1]) if t not in removed_tokens]
    token_set = set(ordered_tokens)
    for a, b in missing_merges:
        kept_merges.append((a, b))
        merged = a + b
        if merged not in token_set:
            ordered_tokens.append(merged)
            token_set.add(merged)

    if len(ordered_tokens) > vocab_size:
        raise ValueError(
            f"Requested vocab_size={vocab_size} is too small for controls + bytes + pinned merges "
            f"(minimum required: {len(ordered_tokens)})"
        )

    data["model"]["vocab"] = {t: i for i, t in enumerate(ordered_tokens)}
    data["model"]["merges"] = (
        [[a, b] for a, b in kept_merges] if is_list_merge else [f"{a} {b}" for a, b in kept_merges]
    )
    return Tokenizer.from_str(json.dumps(data))


class DevelopmentalTokenizer:
    """Onset-invariant BPE + ByteFallback tokenizer for dev-slm (supports V=4096 / V=8192 + `<caps>`)."""

    def __init__(self, backend: Tokenizer) -> None:
        self._tok = backend
        self._caps_id: int | None = self._tok.token_to_id(CAPS_TOKEN)
        self._use_caps_shift: bool = self._caps_id is not None
        # Include legacy "<ctrl_11>" so old V=4096 tokenizers still skip ID 11 cleanly on decode.
        control_names = (*CONTROL_TOKENS, "<ctrl_11>")
        self._control_id_set = frozenset(
            tid for tok in control_names if (tid := self._tok.token_to_id(tok)) is not None
        )
        # Never strip `<caps>` during decode(..., skip_special_tokens=True) so detokenize_pieces restores casing.
        self._skip_control_id_set = (
            self._control_id_set - frozenset((self._caps_id,))
            if self._caps_id is not None
            else self._control_id_set
        )

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> DevelopmentalTokenizer:
        """Fit BPE merges strictly on the provided pretraining texts with exact pinned tokens."""
        backend = Tokenizer(BPE(byte_fallback=True))
        backend.pre_tokenizer = Split(_PIECE_SENTINEL, behavior="removed")

        # Omit unused control whitespace (\t, \r, \x0b, \x0c) already covered by ByteFallback.
        initial_alphabet = list(
            dict.fromkeys(
                [
                    ONSET_MARKER,
                    "\n",
                    " ",
                    "·",
                    "⊃",
                    "⊂",
                    *list(string.digits),
                    *list(string.ascii_letters),
                    *list(string.punctuation),
                ]
            )
        )
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[*CONTROL_TOKENS, *_BYTE_TOKENS],
            initial_alphabet=initial_alphabet,
        )
        # Strip CAPS_TOKEN from BPE training stream (already registered via special_tokens) so
        # BpeTrainer never splits "<caps>" into phantom character merges like ["<", "c"] / ["aps", ">"].
        backend.train_from_iterator(
            (
                _PIECE_SENTINEL.join(p for p in pretokenize_pieces(t, use_caps_shift=True) if p != CAPS_TOKEN)
                for t in texts
                if t
            ),
            trainer=trainer,
        )
        backend = _ensure_pinned_merges(backend, vocab_size=vocab_size, initial_alphabet=initial_alphabet)
        return cls(backend)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out))
        return out

    @classmethod
    def load(cls, path: str | Path) -> DevelopmentalTokenizer:
        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._tok.id_to_token(token_id)

    @property
    def bos_id(self) -> int:
        tid = self._tok.token_to_id("<bos>")
        assert tid is not None
        return tid

    @property
    def eos_id(self) -> int:
        tid = self._tok.token_to_id("<eos>")
        assert tid is not None
        return tid

    @property
    def pad_id(self) -> int:
        tid = self._tok.token_to_id("<pad>")
        assert tid is not None
        return tid

    @property
    def reg_ids(self) -> tuple[int, int, int, int]:
        ids = tuple(self._tok.token_to_id(f"<reg_{i}>") for i in range(4))
        assert all(x is not None for x in ids)
        return ids  # type: ignore[return-value]

    @property
    def boundary_token_ids(self) -> tuple[int, ...]:
        """Natural sentence/clause boundary token IDs used for Causal NTP <reg> insertion."""
        candidates = (".", "?", "!", "\n")
        return tuple(tid for tok in candidates if (tid := self._tok.token_to_id(tok)) is not None)

    @property
    def uses_caps_shift(self) -> bool:
        return self._use_caps_shift

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        pieces = pretokenize_pieces(text, use_caps_shift=self._use_caps_shift)
        ids = self._tok.encode(_PIECE_SENTINEL.join(pieces)).ids if pieces else []
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def encode_batch(self, texts: Sequence[str], *, add_bos: bool = False, add_eos: bool = False) -> list[list[int]]:
        joined = [_PIECE_SENTINEL.join(pretokenize_pieces(t, use_caps_shift=self._use_caps_shift)) for t in texts]
        encs = self._tok.encode_batch(joined)
        out: list[list[int]] = []
        for enc in encs:
            ids = list(enc.ids)
            if add_bos:
                ids = [self.bos_id, *ids]
            if add_eos:
                ids = [*ids, self.eos_id]
            out.append(ids)
        return out

    def encode_word(self, word_or_symbol: str) -> tuple[int, ...]:
        """Encode an isolated word/symbol/compound (stripping leading whitespace/newline tokens if passed)."""
        pieces = pretokenize_pieces(word_or_symbol, use_caps_shift=self._use_caps_shift)
        while pieces and pieces[0].isspace():
            pieces.pop(0)
        while pieces and pieces[-1].isspace():
            pieces.pop()
        if not pieces:
            return ()
        return tuple(self._tok.encode(_PIECE_SENTINEL.join(pieces)).ids)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into UTF-8 text with byte-fallback and onset reconstruction."""
        pieces: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                pieces.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if skip_special_tokens and tid in self._skip_control_id_set:
                # Prevent a dangling <caps> before a skipped control token (e.g. <eos>) from bleeding over.
                if pieces and pieces[-1] == CAPS_TOKEN:
                    pieces.pop()
                continue
            tok = self._tok.id_to_token(int(tid))
            if tok is None:
                continue
            m = _BYTE_TOKEN_RE.match(tok)
            if m:
                byte_buf.append(int(m.group(1), 16))
            else:
                flush_bytes()
                pieces.append(tok)
        flush_bytes()
        return detokenize_pieces(pieces)
