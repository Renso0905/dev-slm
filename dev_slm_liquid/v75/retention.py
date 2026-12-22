"""Independent cold/warm memory controls and equal-time same-address interference."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v73.audit import book
from dev_slm_liquid.v73.spec import Options as OldOptions

from .model import V75
from .session import generate, memory_for
from .spec import Options


@torch.no_grad()
def interference(tok, model, *, protect=True):
    """Compare the first key with itself under two independent loads."""
    props = [
        "color|blue",
        "size|large",
        "shape|round",
        "owner|ada",
        "weight|light",
        "material|wood",
        "price|low",
        "state|closed",
    ]
    keys = []
    hook = model.private.key.register_forward_hook(
        lambda module, args, out: keys.append(F.normalize(out.float(), dim=0))
    )
    opts = Options(protect_keys=protect) if isinstance(model, V75) else OldOptions()
    output = {}
    try:
        for same in (False, True):
            records = ["button|" + props[0]]
            records.extend(("button" if same else f"item {j}") + "|" + p for j, p in enumerate(props[1:]))
            x = torch.tensor(tok.encode("button color", add_bos=True))
            samples = {}
            for count in (1, 2, 4, 8):
                keys.clear()
                r = model(x, len(x) - 1, book(tok, records[:count], gap=0), opts, tokenizer=tok)
                if len(r.trace[0]["packed"]) != count or len(r.banks) != (1 if same else count):
                    raise RuntimeError("Inconsistent load")
                state = next(iter(r.banks.values()))
                matrix = state.matrix
                if count == 1:
                    key = keys[0]
                    initial = key @ matrix
                current = key @ matrix
                samples[count] = dict(
                    cosine=float(F.cosine_similarity(initial, current, dim=0).clamp(-1, 1)),
                    relative_drift=float((current - initial).norm() / initial.norm().clamp_min(1e-9)),
                    supported=r.support.accepts(tok.encode("blue")),
                    emitted=r.support.accepts(model.decoder.choose(model, r, 8)[0]),
                )
            output["same_subject" if same else "different_subjects"] = samples
    finally:
        hook.remove()
    return output


@torch.no_grad()
def retention(tok, model):
    scope = Scope("audit", time=100, session="first")

    def ask(db, subject="hammer", scope=scope):
        r = generate(model, db, scope, subject + " red", options=Options(grounded=True, coupled=(("red", "blue"),)))
        return tok.decode(r.ids) if r.verified else r.action

    with TemporaryDirectory() as directory:
        path = Path(directory) / "demo.db"
        with MemoryManager(tok, path) as db:
            rows = ["hammer|red|on", "hammer|blue|off", "lock|red|on"]
            commit(
                db, scope, [Record("lab", str(i), "episodic", text, "fixture", start=i) for i, text in enumerate(rows)]
            )
            initial = ask(db)
            cache = memory_for(db)
            before = cache.current
            warm = ask(db)
            if cache.current is not before:
                raise RuntimeError("Repeated request replayed the journal")
            commit(
                db,
                scope,
                [Record("lab", f"d{i}", "episodic", f"item {i}|owner|bob", "fixture", start=i + 5) for i in range(24)],
            )
            loaded = ask(db)
            if cache.writes != 27:
                raise RuntimeError("Incremental write count")
            commit(db, scope, [Record("lab", "r", "episodic", "hammer|red|off", "fixture", start=50)])
            pending = ask(db)
            commit(db, scope, [Record("lab", "b", "episodic", "hammer|blue|on", "fixture", start=51)])
            changed = ask(db)
            unaffected = ask(db, "lock")
        with MemoryManager(tok, path) as db:
            restored = ask(db)
            blank = ask(db, scope=Scope("audit", time=100, session="second"))
    return dict(
        initial=initial,
        warm=warm,
        after_24_distractors=loaded,
        one_contradiction=pending,
        complementary_revision=changed,
        unrelated_lock=unaffected,
        restart=restored,
        other_session=blank,
    )
