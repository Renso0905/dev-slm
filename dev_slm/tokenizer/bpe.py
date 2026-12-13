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
    CONTROL_TOKENS,
    ONSET_MARKER,
    PINNED_ONSET_LETTERS,
    PINNED_ONSET_SYMBOLS,
    detokenize_pieces,
    pretokenize_pieces,
)

_PIECE_SENTINEL = "\u0000"
_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-F]{2})>$")
_BYTE_TOKENS: tuple[str, ...] = tuple(f"<0x{b:02X}>" for b in range(256))


def _required_pinned_merges() -> list[tuple[str, str]]:
    """Return ordered BPE merge pairs required to materialize all 10 symbols + 52 letters."""
    merges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for target in (*PINNED_ONSET_SYMBOLS, *PINNED_ONSET_LETTERS):
        cur = target[0]
        for ch in target[1:]:
            pair = (cur, ch)
            if pair not in seen:
                seen.add(pair)
                merges.append(pair)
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
    """Onset-invariant V=4096 BPE + ByteFallback tokenizer for dev-slm."""

    def __init__(self, backend: Tokenizer) -> None:
        self._tok = backend
        self._control_id_set = frozenset(
            tid for tok in CONTROL_TOKENS if (tid := self._tok.token_to_id(tok)) is not None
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

        initial_alphabet = list(
            dict.fromkeys([ONSET_MARKER, "\n", " ", "·", "⊃", "⊂", *list(string.printable)])
        )
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[*CONTROL_TOKENS, *_BYTE_TOKENS],
            initial_alphabet=initial_alphabet,
        )
        backend.train_from_iterator(
            (_PIECE_SENTINEL.join(pretokenize_pieces(t)) for t in texts if t),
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

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        pieces = pretokenize_pieces(text)
        ids = self._tok.encode(_PIECE_SENTINEL.join(pieces)).ids if pieces else []
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def encode_batch(self, texts: Sequence[str], *, add_bos: bool = False, add_eos: bool = False) -> list[list[int]]:
        joined = [_PIECE_SENTINEL.join(pretokenize_pieces(t)) for t in texts]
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
        """Encode an isolated word/symbol (stripping leading whitespace/newline tokens if passed)."""
        pieces = pretokenize_pieces(word_or_symbol)
        if not pieces:
            return ()
        return tuple(self._tok.encode(pieces[-1]).ids)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into UTF-8 text with byte-fallback and onset reconstruction."""
        pieces: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                pieces.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if skip_special_tokens and tid in self._control_id_set:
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
