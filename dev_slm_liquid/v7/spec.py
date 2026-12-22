"""v7.0 inference ledger. Count tied parameters exactly once."""

from dataclasses import dataclass

from dev_slm.data.development_sources import TOKENIZER

SCHEMA = "baca-v7.0.1"
PIN = TOKENIZER


@dataclass(frozen=True)
class Spec:
    width: int = 1024
    head: int = 64
    ff: int = 2688
    slot_ff: int = 1728
    vocab: int = 8192
    slots: int = 16
    layers: int = 5
    seed: int = 7101

    def __post_init__(self):
        if (
            min(self.width, self.ff, self.slot_ff, self.head, self.slots, self.vocab, self.layers) <= 0
            or self.head % 2
            or self.width % (4 * self.head)
        ):
            raise ValueError("Invalid grouped attention or model shape")

    def ledger(self):
        d = self.width
        attention = 2 * d * d + 2 * d * (d // 4) + 2 * self.head

        def block(f):
            return attention + 2 * d + 3 * d * f

        return dict(
            language=self.vocab * d + d + 2 * block(self.ff),
            core=self.layers * block(self.ff),
            matcher=65 * d,
            workspace=block(self.slot_ff) + self.slots * d + 2 * (attention + d) + 384 * d,
            routing=6 * d * 256 + 3 * d,
            event=2 * d * 64 + 128 + 2 * 128 * 64 + 2 * 64**2 + 64 + 32 * 64,
        )

    def count(self):
        return sum(self.ledger().values())

    @classmethod
    def tiny(cls):
        return cls(width=64, head=16, ff=96, slot_ff=64, vocab=128, slots=4, layers=2)
