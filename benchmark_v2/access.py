"""Fresh, public development catalogs. Only selected text and the prompt enter the reader."""

from dataclasses import dataclass, replace
from hashlib import sha256

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer

from .forms import reorder
from .reference import View


def tokenizer(path):
    if sha(path) != TOKENIZER:
        raise ValueError("Wrong reference tokenizer")
    return DevelopmentalTokenizer.load(path)


@dataclass(frozen=True)
class Delivery:
    view: View
    supported: bool | None
    visible: tuple[str, ...]
    calls: int
    tokens: int
    prompt_ids: int
    active_ids: int
    packed_sha256: str


def deliver(t, tok, manager, history=""):
    scope = Scope("public-demo", "development", session="visitor")
    hidden = Scope("public-demo", "development", session="other")
    if history and t.variant != "restored":
        raise ValueError("Unexpected turn history")
    for target, denied in ((scope, False), (hidden, True)):
        rows = [
            Record("paper", c.key, "semantic", c.text, "publication", version=c.version)
            for c in t.cards
            if c.denied == denied
        ]
        if rows:
            manager.publish(target, rows)
    # Private sessions get namespaced by the library. Translate only for the evaluator.
    prefix = sha256(scope.session.encode()).hexdigest() + "."
    denied_rows = {i for i, session in manager.db.execute("SELECT id,session FROM spans") if session != scope.session}
    if t.variant == "scope" and not denied_rows:
        raise ValueError("Missing scope challenge")
    if t.access == "supplied":
        read = manager.supplied(scope, [prefix + uid for uid in t.supplied])
    elif t.access == "local":
        read = manager.supplied(scope, [])
    else:
        read = manager.read(scope, t.question, calls=4, budget=96)
    # Rank once, then intervene only on displayed order, independently of what is relevant.
    if t.variant == "irrelevant" and reorder(t.world):
        read = replace(read, hits=read.hits[::-1])
    if (
        read.scope != scope
        or any(h.row in denied_rows or h.record.session != scope.session for h in read.hits)
        or any(not key.startswith(prefix) for key in read.visible)
        or any(not key.startswith(prefix) for s in read.searches for key in s["candidates"])
    ):
        raise ValueError("Unauthorized scope")
    visible = tuple(h.record.uid.removeprefix(prefix) for h in read.hits)
    live = {
        c.uid: c
        for c in t.cards
        if not c.denied and not any(x.key == c.key and not x.denied and x.version > c.version for x in t.cards)
    }
    for key, hit in zip(visible, read.hits, strict=True):
        if key not in live or hit.record.text != live[key].text or tuple(tok.encode(hit.record.text)) != hit.ids:
            raise ValueError("Stale or inconsistent record")
    if len(visible) != len(set(visible)) or (t.access == "supplied" and set(t.supplied) != set(visible)):
        raise ValueError("Unexpected packed records")
    batch = manager.pack(read)
    ids = [i for h in read.hits for i in h.ids]
    if batch is not None:
        valid = batch.chunk_tok_valid[0, 0]
        selected = batch.chunk_tok_flat_idx[0, 0][valid]
        if batch.unique_ep_ids.flatten()[selected].tolist() != ids:
            raise ValueError("Packing drift")
    fields = t.world.fields[:1] if t.variant == "direct_lookup" else t.world.fields
    view = View(t.question, tuple(sorted(fields)), tuple(h.record.text for h in read.hits), t.local, history)
    n = len(tok.encode(view.prompt))
    if n > 1004 or read.tokens > 96 or read.tokens != len(ids) or len(read.searches) > 4:
        raise ValueError("Outside V2 reference budget")
    if t.variant in ("decoy", "scope", "no_source"):
        supported = None
    else:
        supported = t.required <= set(visible) and view.local == t.local
    active = sum(len(tok.encode(c.text)) for c in live.values())
    fingerprint = sha256(repr([(h.ids, h.record.version) for h in read.hits]).encode()).hexdigest()
    return Delivery(view, supported, visible, len(read.searches), read.tokens, n, active, fingerprint), read


def inspect(t, tok, history=""):
    with MemoryManager(tok) as manager:
        return deliver(t, tok, manager, history)[0]
