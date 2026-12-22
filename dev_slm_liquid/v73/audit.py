"""Reproduce v7.3 step-zero controls on the actual exports. Never take an optimizer step."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v71.verify import digest
from dev_slm_liquid.v72.export import restore as previous
from dev_slm_liquid.v72.spec import Options as Prior

from .export import restore
from .model import V73
from .spec import Options


def book(tok, lines, gap=1):
    return Book(
        tuple(
            Passage(str(i), tuple(tok.encode(s)), "fixture", i * gap if gap is not None else None)
            for i, s in enumerate(lines)
        )
    )


def read(model, tok, prompt, data, **opts):
    x = torch.tensor(tok.encode(prompt, add_bos=True))
    opt = Options if isinstance(model, V73) else Prior
    return model(x, len(x) - 1, data, opt(**opts), tokenizer=tok)


A = "button|color|blue"
B = "blue|means|open"
C = "button|color|green"
QUESTION = "button color means"


def distractors(n):
    return [A, B] + [f"item {k}|owner|person {k}" for k in range(n)]


@torch.no_grad()
def integrity(tok, old, model):
    fresh = V73.scratch().eval()
    for (a, p), (b, q) in zip(model.named_parameters(), old.named_parameters(), strict=True):
        if a != b or not torch.equal(p, q):
            raise RuntimeError(f"Different initialization in {a}")
    for name, v in model.state_dict().items():
        if not torch.equal(v, fresh.state_dict()[name]):
            raise RuntimeError(f"Export mismatch in {name}")
    for data in (Book(), book(tok, [A, B])):
        p, q = [m.probabilities(read(m, tok, QUESTION, data)) for m in (model, fresh)]
        if not torch.equal(p, q):
            raise RuntimeError("Reload differs")
    return dict(
        exact_v72_parameter_match=True, exact_scratch_reload=True, threshold_buffers=model.event.thresholds.numel()
    )


@torch.no_grad()
def liquid(tok, model):
    def trial(lines, **opts):
        return read(model, tok, "button color", book(tok, lines), grounded=True, **opts)

    def first(r):
        return next(iter(r.banks.values()))

    old = [A] * 8
    base = trial(old)
    state = first(base)
    changes = {}
    for key in ("liquid_write", "habituation", "desensitization", "retention"):
        other = first(trial(old, **{key: False}))
        changes[key] = float((state.matrix - other.matrix).abs().max())
    contexts = [A, "lever|size|large", "lamp|color|red"]
    mixed = trial(contexts)
    hard = trial(contexts, soft_context=False)
    disabled = trial(contexts, prototypes=False)

    def info(r):
        return r.trace[0]["liquid"]

    weights = info(mixed)["context_weights"]
    if (
        not all(changes.values())
        or (weights > 0).sum() < 2
        or info(hard)["context_weights"].count_nonzero() != 1
        or info(disabled)["prototypes"]
    ):
        raise RuntimeError("Inactive liquid mechanism")
    pending = trial(old + [C, C])
    if pending.action != "clarify" or not torch.equal(base.hidden, pending.hidden):
        raise RuntimeError("Tentative observation affected confirmed replay")
    events = {}
    for key, rows, opts in [
        ("probe", [C, C], {}),
        ("rollback", [C, A], {}),
        ("split", [C] * 3, {}),
        ("restore", [C] * 8 + [A] * 3, {}),
        ("no_restoration", [C] * 8 + [A] * 3, dict(restoration=False)),
        ("no_discovery", [C] * 3, dict(discovery=False)),
        ("no_surprise", [C, C], dict(surprise=False)),
        ("no_speculation", [C, C], dict(speculation=False)),
    ]:
        t = trial(old + rows, **opts).trace[0]
        events[key] = dict(active=t["regime"][1], decisions=[e[0] for e in t["transitions"]], pending=len(t["pending"]))
    for key in ("probe", "rollback", "split", "restore"):
        if events[key]["decisions"][-1] != key:
            raise RuntimeError(key)
    return dict(
        max_matrix_change_when_disabled=changes,
        habituation_max=float(state.trace.a.max()),
        desensitization_max=float(state.trace.d.max()),
        min_gain=float(info(base)["min_gain"]),
        context_weights=weights.tolist(),
        hard_context_weights=info(hard)["context_weights"].tolist(),
        hidden_delta_without_prototypes=float((mixed.hidden - disabled.hidden).abs().max()),
        pending_hidden_unchanged=True,
        controls=events,
    )


@torch.no_grad()
def interference(tok, m):
    lines = [
        A,
        "button|size|large",
        "button|shape|round",
        "button|owner|ada",
        "button|weight|light",
        "button|material|wood",
        "button|price|low",
        "button|state|closed",
    ]
    keys = []

    def capture(module, args, out):
        keys.append(F.normalize(out.float(), dim=0))

    handle = m.private.key.register_forward_hook(capture)
    reads = []
    try:
        for n in (1, 2, 4, 8):
            keys.clear()
            r = read(m, tok, "button color", book(tok, lines[:n], gap=0))
            state = next(iter(r.banks.values()))
            if len(r.banks) != 1 or len(r.trace[0]["packed"]) != n:
                raise RuntimeError("Interference setup drift")
            reads.append(keys[0] @ (state.matrix if isinstance(m, V73) else state[2]))
    finally:
        handle.remove()
    return {
        str(n): float(F.cosine_similarity(reads[0], vec, dim=0)) for n, vec in zip((1, 2, 4, 8), reads, strict=True)
    }


@torch.no_grad()
def witnesses(tok, m):
    direction = {}
    for prompt, answer in [
        ("Who likes Ada?", None),
        ("Who likes Ben?", "Ada"),
        ("Who does Ada like?", "Ben"),
        ("Who does Ben like?", None),
        ("Ada likes", "Ben"),
        ("Ben likes", None),
    ]:
        r = read(m, tok, prompt, book(tok, ["Ada likes Ben."]), grounded=True)
        direction[prompt] = tok.decode(list(r.support.tokens)) if r.support.sufficient else r.action
        if isinstance(m, V73) and not (r.support.accepts(tok.encode(answer)) if answer else r.action == "abstain"):
            raise RuntimeError(prompt)
    retrieval = {}
    for n in (0, 6, 16, 48, 96):
        r = read(m, tok, QUESTION, book(tok, distractors(n)), grounded=True)
        t = r.trace[0]
        seq, _ = m.decoder.choose(m, r, 8)
        retrieval[str(n)] = dict(
            first_candidates=sum(i in t["candidates"] for i in ("0", "1")),
            first_packed=sum(i in t["packed"] for i in ("0", "1")),
            hops=len(r.path),
            supported_open=r.support.accepts(tok.encode("open")),
            first_greedy_action_matches=r.support.accepts(seq),
        )
        if isinstance(m, V73) and not retrieval[str(n)]["supported_open"]:
            raise RuntimeError("Failed chain")
    conflict = book(tok, [A, C], gap=None)
    actions = [
        read(m, tok, "button color", conflict, grounded=True, budget=k).action
        for k in (len(conflict.pages[0].ids), 256)
    ]
    return dict(
        direction=direction,
        chain_by_distractors=retrieval,
        semantic_conflict_tight_full=actions,
        first_key_cosine_by_property_count=interference(tok, m),
    )


def learning(tok, m):
    m.train()
    r = read(m, tok, QUESTION, book(tok, distractors(16)), lexical=False)
    y = torch.full_like(r.prefix, -100)
    y[-1] = tok.encode("open")[0]
    gradients = torch.autograd.grad(m.loss(r, y), [p.scores for p in r.pools])
    results = []
    for g, t, pool in zip(gradients, r.trace, r.pools, strict=True):
        pair = [float(g[pool.origins.index(i)]) for i in ("0", "1")]
        if max(pair) >= 0:
            raise RuntimeError(f"Learning signal drift {pair}")
        results.append(dict(packed=[i in t["packed"] for i in ("0", "1")], score_gradients=pair))
    if any(results[0]["packed"]):
        raise RuntimeError("Expected both facts below cutoff")
    return results


def probe(model):
    torch.cuda.reset_peak_memory_stats()
    x = torch.arange(1024, device="cuda") % 200 + 20
    pages = tuple(Passage(str(i), (20 + i, 365, 50 + i, 365, 21 + i, *range(60, 87)), "fixture", 0) for i in range(8))
    book = Book(pages)
    x[:512] = 10
    x[511] = 20
    y = x.roll(-1)
    y[:511] = -100
    y[511:515] = x.new_tensor([20, 365, 50, 365])
    y[-1] = -100
    before = model.stamp()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(x, 511, book, Options(rounds=6, direction="forward"))
        loss = model.loss(result, y)
    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    if bad or not torch.isfinite(loss) or before != model.stamp() or result.ids.numel() != 256:
        raise RuntimeError(f"Unexpected gradient or parameter change {bad}")
    return dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        precision="BF16 autocast",
        positions=len(x),
        rounds=len(result.slots),
        packed_tokens=result.ids.numel(),
        span_actions=len(result.spans),
        finite_gradient_tensors=len(list(model.parameters())),
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "v70", "v71", "v72", "v73", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = (args.v70, args.v71, args.v72, args.v73)
    before = list(map(digest, paths))
    tok = load(args.tokenizer)
    old = previous(args.v72)
    model = restore(args.v73)
    data = dict(
        schema="v7.3-step-zero",
        parameters=sum(p.numel() for p in model.parameters()),
        ledger=model.spec.ledger(),
        optimizer_updates=0,
        sha256=dict(zip(("v7.0", "v7.1", "v7.2", "v7.3"), before, strict=True)),
        integrity=integrity(tok, old, model),
        liquid=liquid(tok, model),
        comparison={"v7.2": witnesses(tok, old), "v7.3": witnesses(tok, model)},
        retrieval_without_lexical_priority=learning(tok, model),
        cuda=probe(model.cuda()),
    )
    if before != list(map(digest, paths)):
        raise RuntimeError("A checkpoint changed")
    text = json.dumps(data, indent=2, allow_nan=False)
    print(text)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
