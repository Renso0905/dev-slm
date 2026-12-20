"""Frozen path interventions. Answers are opened only after free decoding."""

from collections import defaultdict
from dataclasses import replace
from random import Random
from unittest.mock import patch

import torch

from dev_slm.model.pointer import PointerCoda

from .copy_path import CopyPath
from .readout_compare import competing_pair
from .readout_trace import prepare
from .supplied import COLORS, ITEMS, LOOPS, example, target
from .supplied_eval import NEW_ITEMS, cases


def worlds(n):
    """Keep the development generator and evaluate both versions of each counterfactual."""
    sets = {
        name: cases(name, n)
        for name in (
            "owner",
            "item",
            "base",
            "binding",
            "irrelevant",
            "reorder",
            "missing_owner",
            "missing_item",
            "new_owner_lookup",
            "new_items",
            "paraphrase",
        )
    }
    for task, edit in (("owner", "binding"), ("item", "property")):
        sets[task + "_edit"] = [example(i, task, "development", edit) for i in range(n)]
    for prefix, start in (("competition", 360), ("fresh", 2000)):
        has, other = map(list, zip(*(competing_pair(i) for i in range(start, start + n)), strict=True))
        if prefix == "fresh":

            def rephrase(e):
                name = e.prompt.split()[-3]
                return replace(e, prompt=f"What color is the item the {name} has?")

            has, other = map(lambda rows: [rephrase(e) for e in rows], (has, other))
        # Keep all records fixed. "saw" picks the other item for this person.
        saw = [
            replace(a, prompt=a.prompt.replace(" has", " saw"), answer=b.answer)
            for a, b in zip(has, other, strict=True)
        ]
        sets[prefix], sets[prefix + "_edit"], sets[prefix + "_saw"] = has, other, saw
    return sets


def permutation(memory, offset):
    """One deterministic permutation per example, reused across modes and both emissions."""
    if memory.n_chunks != 1:
        raise ValueError("Expected a single authorized pool per row")
    valid = memory.evidence.valid.cpu()
    episode = memory.chunk_tok_ep_idx.cpu()
    fact = memory.sources.origins[..., 1].cpu()
    indices = torch.arange(valid.shape[1]).repeat(len(valid), 1)
    for i in range(len(valid)):
        rng = Random(411000 + offset + i)
        groups = defaultdict(list)
        for j in valid[i].nonzero().flatten().tolist():
            groups[int(episode[i, j]), int(fact[i, j])].append(j)
        for group in groups.values():
            indices[i, group] = torch.tensor(rng.sample(group, len(group)))
    return indices.to(memory.sources.ids.device)


def forward(model, ids, mem, **kwargs):
    paths = []
    step = model.cell.binding.step

    def trace(*args):
        result = step(*args)
        paths.append(result[1][:, -1, 32:])
        return result

    with patch.object(model.cell.binding, "step", trace):
        hidden, cache, _ = model.forward_hidden(ids, encoded_mem=mem, num_loops=LOOPS, **kwargs)
    if len(paths) != LOOPS:
        raise ValueError("Expected four routed passes")
    h = hidden[:, -1:]
    with torch.autocast(ids.device.type, enabled=False):
        gate = None
        if hasattr(model.pointer, "path_gate"):
            gate = (
                torch.ones_like(h[:, 0, :1], dtype=torch.float32)
                if model.pointer.path_gate is None
                else model.pointer.path_gate(h.float())[:, 0].sigmoid()
            )
    return h, paths, gate, cache


def emissions(model, mem, result, mode, perm, prior, first):
    """Exact greedy single emissions with duplicate IDs and competing two-token spans."""
    h, paths, gate, _ = result
    src = mem.sources
    route, token, span = PointerCoda.scores(model.pointer, h, src)
    weights = route[:, 0].exp()
    if mode == "prior":
        token = prior.adjust(token)
    elif mode in ("learned", "half", "full", "shuffle"):
        path = paths[-1]
        if mode == "shuffle":
            path = path.gather(1, perm)
        strength = {"half": 0.5, "full": 1.0}.get(mode, gate)
        bias = (path + 1e-6).log() * strength
        token = (token + bias[:, None]).masked_fill(~src.valid[:, None], torch.finfo(token.dtype).min)
        token = token.log_softmax(-1).masked_fill(~src.valid[:, None], -torch.inf)
    elif mode not in ("v4", "off"):
        raise ValueError("Unknown control")
    mass = model.embedder.project_logits(h)[:, 0].float().softmax(-1) * weights[:, :1]
    mass.scatter_add_(1, src.ids, weights[:, 1:2] * token[:, 0].exp())
    best, choice = mass.max(1)
    long = torch.zeros_like(choice, dtype=torch.bool)
    if first:
        # The only competing spans at remaining=2 are adjacent pairs. The supplied
        # records never contain a newline. Merge duplicate pairs before comparing.
        pair = src.ids[:, :-1].long() * mass.size(1) + src.ids[:, 1:]
        same = pair[:, :, None] == pair[:, None, :]
        scores = span[:, 0, :-1, 0].exp() * weights[:, 2:]
        long = (scores[:, None, :] * same).sum(-1).amax(-1) > best
    return choice, long, mass


def replay(model, tok, batch, offset, reference=False, exploratory=False):
    device = model.cell.P.weight.device
    if model.training or any(e.scope.split != "development" for e in batch):
        raise ValueError("Only frozen development examples")
    modes = ("learned", "off", "half", "shuffle") if hasattr(model.pointer, "path_gate") else ("v4", "prior")
    if exploratory:
        modes = ("learned", "full")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        x, rows, allow, mem = prepare(model, tok, batch)
        prior = CopyPath(endpoint=True).bind(mem, x[:, : rows[0].prefix]).sources if "prior" in modes else None
        perm = permutation(mem, offset)
        stop = tok.token_to_id("\n")
        if ((mem.sources.ids == stop) & mem.sources.valid).any():
            raise ValueError("Unexpected stop in sources")
        start = forward(model, x, mem, rows=rows, attention_allow_mask=allow, use_cache=True)
        preds, masses, tails = {}, {}, {}
        for mode in modes:
            word, long, mass = emissions(model, mem, start, mode, perm, prior, True)
            # Only reuse cached computation for identical model-generated continuations.
            key = tuple(word.tolist())
            if key not in tails:
                tails[key] = forward(model, word[:, None], mem, past_cache=start[-1])
            last, _, _ = emissions(model, mem, tails[key], mode, perm, prior, False)
            preds[mode] = word.masked_fill(long | (last != stop) | (word == stop), -1).cpu()
            masses[mode] = mass.cpu()
        if reference:
            from .supplied_eval import generate

            for mode in modes:
                if mode in ("learned", "v4", "prior"):
                    out = generate(model, tok, batch, copy_path=CopyPath(endpoint=True) if mode == "prior" else None)
                    if preds[mode].tolist() != [v if v is not None else -1 for v in out]:
                        raise ValueError("Batched decoder disagrees with ordinary generation")
    return (
        preds,
        masses,
        [p.cpu() for p in start[1]],
        None if start[2] is None else start[2].cpu(),
        mem.sources.ids.cpu(),
    )


PAIRS = {
    "owner": "owner_edit",
    "item": "item_edit",
    "base": "binding",
    "competition": "competition_edit",
    "fresh": "fresh_edit",
}
TRACK = ("owner", "base", "competition", "competition_saw", "fresh", "fresh_saw")


def summarize(rows, other):
    pred, hit, valid = rows
    alt, correct, allowed = other
    changed = pred != alt
    return dict(
        both=int((hit & correct).sum()), changed=int(changed.sum()), valid_flips=int((changed & valid & allowed).sum())
    )


def trace_metrics(tok, kind, batch, offset, paths, gate, ids, masses):
    def token(word):
        return target(tok, word)[0]

    gold = torch.tensor([token(e.answer) for e in batch])
    rival = []
    for i, e in enumerate(batch):
        if kind in ("base", "owner"):
            rival.append(
                token(example(offset + i, "owner" if kind == "owner" else "compose", "development", "binding").answer)
            )
        else:
            colors = [r.split()[-1][:-1] for r in e.records if " is " in r]
            rival.append(token(next(c for c in colors if c != e.answer)))
    rival = torch.tensor(rival)
    # Decode targets only for measurement. For ownership queries the target IS the bridge.
    item = (
        gold
        if kind == "owner"
        else torch.tensor(
            [token(next(r.split()[1] for r in e.records if r.endswith(" is " + e.answer + "."))) for e in batch]
        )
    )

    def mass(p, t):
        return (p * (ids == t[:, None])).sum(1)

    path = paths[-1]
    norm = path / path.sum(1, keepdim=True).clamp_min(1e-12)
    metrics = dict(
        first_item=mass(paths[0], item),
        final_item=mass(path, item),
        endpoint=mass(path, gold),
        rival=mass(path, rival),
        entropy=-(norm * norm.clamp_min(1e-12).log()).sum(1),
        total=path.sum(1),
        prefers_requested=(mass(path, gold) > mass(path, rival)).float(),
    )
    if gate is not None:
        metrics["gate"] = gate.flatten()
    index = torch.arange(len(batch))
    for mode, probs in masses.items():
        metrics[mode + "_margin"] = probs[index, gold] - probs[index, rival]
        metrics[mode + "_requested"] = probs[index, gold]
        metrics[mode + "_rival"] = probs[index, rival]
    return metrics


def evaluate(model, tok, n=120, exploratory=False):
    data = worlds(n)
    outcomes = defaultdict(dict)
    metrics = {}
    for kind, rows in data.items():
        if exploratory and kind in ("missing_owner", "missing_item", "new_items", "new_owner_lookup"):
            continue
        columns = defaultdict(list)
        trace = defaultdict(list)
        for start in range(0, n, 24):
            batch = rows[start : start + 24]
            pred, masses, paths, gate, ids = replay(
                model,
                tok,
                batch,
                start,
                reference=start == 0 and kind in ("base", "competition"),
                exploratory=exploratory,
            )
            for mode, values in pred.items():
                columns[mode].append(values)
            if kind in TRACK:
                for k, t in trace_metrics(tok, kind, batch, start, paths, gate, ids, masses).items():
                    trace[k].append(t)
        if trace:
            metrics[kind] = {k: float(torch.cat(v).mean()) for k, v in trace.items()}
            if "gate" in trace:
                metrics[kind]["gate_p05_median_p95"] = (
                    torch.cat(trace["gate"]).quantile(torch.tensor([0.05, 0.5, 0.95])).tolist()
                )
        expected = torch.tensor([target(tok, e.answer)[0] for e in rows])
        choices = NEW_ITEMS if kind == "new_owner_lookup" else (ITEMS if kind.startswith("owner") else COLORS)
        valid = torch.tensor([target(tok, c)[0] for c in choices])
        for mode, values in columns.items():
            ids = torch.cat(values)
            outcomes[mode][kind] = (ids, ids == expected, torch.isin(ids, valid))

    modes = {}
    for mode, values in outcomes.items():
        pairs = {k: summarize(values[k], values[v]) for k, v in PAIRS.items()}
        for k in ("irrelevant", "reorder", "paraphrase"):
            pairs[k] = summarize(values["base"], values[k])
        for k in ("competition", "fresh"):
            pairs[k + "_query"] = summarize(values[k], values[k + "_saw"])
        scores = {k: [int(h.sum()), int(valid.sum())] for k, (_, h, valid) in values.items()}
        modes[mode] = dict(pairs=pairs, correct_and_valid=scores)
        if "learned" in outcomes:
            modes[mode]["changed_vs_learned"] = {
                k: int((a[0] != outcomes["learned"][k][0]).sum()) for k, a in values.items()
            }
    return dict(worlds=n, modes=modes, traces=metrics)


def address_check(model, tok):
    """Change only the addressing switch on an isolated view with the same frozen parameters."""
    from copy import copy

    paths = {}
    for mode in ("combined", "device", "action"):
        view = copy(model)
        view._modules = model._modules.copy()
        view.cell = copy(model.cell)
        view.design = replace(model.design, addressing=mode)
        view.cell.design = view.design
        values = []
        for kind in ("owner", "base", "competition"):
            rows = worlds(24)[kind]
            _, masses, passes, _, _ = replay(view, tok, rows, 0, exploratory=True)
            values.append(torch.cat([masses["learned"], *passes], -1))
        paths[mode] = torch.cat(values)
    for mode in ("device", "action"):
        torch.testing.assert_close(paths[mode], paths["combined"], atol=0, rtol=0)
    return dict(rows=len(paths["combined"]), max_difference=0)


def direct_pairs(index):
    """Cross query verb and record assignment without asking for a second lookup."""
    result = []
    for row in competing_pair(index):
        name = row.prompt.split()[-3]
        for verb in ("has", "saw"):
            prompt = f"The {name} {verb} the"
            word = next(r.split()[-1][:-1] for r in row.records if r.startswith(prompt + " "))
            result.append(replace(row, prompt=prompt, answer=word))
    return result


def direct(model, tok, n=120):
    """Require a correct response to both verbs under both counterfactual assignments."""
    columns = defaultdict(list)
    valid = torch.tensor([target(tok, c)[0] for c in ITEMS])
    for side, rows in enumerate(zip(*(direct_pairs(i) for i in range(360, 360 + n)), strict=True)):
        predictions = defaultdict(list)
        for start in range(0, n, 24):
            pred, *_ = replay(model, tok, rows[start : start + 24], start, reference=side == 0 and start == 0)
            for k, values in pred.items():
                predictions[k].append(values)
        expected = torch.tensor([target(tok, e.answer)[0] for e in rows])
        for k, parts in predictions.items():
            ids = torch.cat(parts)
            columns[k].append((ids, ids == expected, torch.isin(ids, valid)))
    out = {}
    for mode, values in columns.items():
        a, b, c, d = values
        out[mode] = dict(
            query=summarize(a, b),
            query_edited=summarize(c, d),
            records_has=summarize(a, c),
            records_saw=summarize(b, d),
            valid=[int(r[2].sum()) for r in values],
            correct=[int(r[1].sum()) for r in values],
            all_four=int(torch.stack([v[1] for v in values]).all(0).sum()),
        )
    return dict(worlds=n, modes=out)
