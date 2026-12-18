"""Closed synthetic workload. No corpus, benchmark, checkpoint or external text input."""

from curriculum5q.allocation import check
from curriculum5q.delivery import attach
from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Record, Scope


def inputs(tok, width, update):
    check(width in (4, 8) and update in (1, 2, 3), "Unknown synthetic probe")
    batches = []
    for start in range(0, 32, width):
        rows = []
        for i in range(start, start + width):
            n = 100 * update + i
            title = f"Inventory slip {n}"
            seq = tuple(tok.encode(f"{title} lists the parts in a box. The clerk reads {title} and checks the shelf. "))
            ids = (seq * 100)[:1020]
            book = Book(
                Scope(f"synthetic-{n}", "train"),
                (Record("lab", "tag", "semantic", f"{title}: the current shelf is numbered {n + 37}.", "log"),),
            )
            source = "naming"
            segments = ()
            if i == 9:
                source = "workshop"
                ids = ids[:400]
            if i == 25:
                source = "replay"
                book = Book(book.scope, ())
                ids = ids[:300]
                segments = tuple((seq * 4)[j : j + 48] for j in range(15))
            rows.append(Observation(book, ids, source, "prefix_lm" if i < 8 else "causal_ntp", True, True, segments))
        b = collate(rows, tok)
        if start <= 9 < start + width:
            tails = tuple(
                (tuple(tok.encode(f"The log for series {update} includes number {k}. ")) * 50)[:310] for k in (7, 9)
            )
            b = attach(b, 9 - start, rows[9 - start], tails, tok)
        check(b.stats["hits"] and not b.stats["duplicates"] and b.stats["fixture"], "Missing synthetic memory")
        batches.append(b)
    check(
        sum(b.stats["positives"] for b in batches) == 8 and sum(b.stats["padding"] for b in batches) == 0, "Probe shape"
    )
    return batches
