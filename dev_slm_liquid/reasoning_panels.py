"""v5.7–5.9. Evaluation-only counterfactuals and explicit scaffolds (#60)."""

import re
from dataclasses import replace
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .autonomy import read
from .pass_train import save
from .readout_trace import prepare
from .reasoning_depth import START, N, intervention, launch, score
from .supplied import PEOPLE, Example, example, load, target
from .supplied_eval import choose, generate
from .v5_reader import Reader

NAMES = ("dog", "cat", "bird", "bear", "tree", "star")
KINDS = ("base", "irrelevant", "other_conflict", "missing_owner", "missing_item", "conflict", "unknown")
SUPPORTED = KINDS[:3]


def evidence(index, kind):
    if kind not in KINDS:
        raise ValueError("Unknown evidence condition")
    row = example(
        index, "compose", "development", kind if kind in ("irrelevant", "missing_owner", "missing_item") else "base"
    )
    if kind == "unknown":
        return replace(row, prompt="The color for the bird is", answer="?")
    if kind in ("conflict", "other_conflict"):
        facts = list(row.records)
        who = row.prompt.split()[-2]
        item = next(f.split()[-1][:-1] for f in facts if f.startswith(f"The {who} has"))
        others = [i for i, f in enumerate(facts) if " is " in f and f.split()[1] != item]
        if kind == "other_conflict":
            item = facts[others[0]].split()[1]
        # Replace an unrelated fact with a conflicting assertion. All six records remain visible.
        facts[others[1]] = f"The {item} is " + facts[others[1]].split()[-1]
        return replace(row, records=tuple(facts), answer="?" if kind == "conflict" else row.answer)
    return row


def supported(prompt, records):
    """Explicit uniqueness check for the ownership grammar. No answer is returned to the decoder."""
    query = re.fullmatch(r"The color for the (\w+) is", prompt)
    if query is None:
        return False
    x = query[1]
    for pattern in (r"The {} has the (\w+)\.", r"The {} is (\w+)\."):
        options = {m[1] for f in records if (m := re.fullmatch(pattern.format(re.escape(x)), f))}
        if len(options) != 1:
            return False
        x = options.pop()
    return True


def uncertainty(model, tok, ids):
    result = {}
    reject = target(tok, "?")[0]
    for kind in KINDS:
        rows = [evidence(i, kind) for i in ids]
        x, events, allow, mem = prepare(model, tok, rows)
        h = model.forward_hidden(
            x, rows=events, attention_allow_mask=allow, encoded_mem=mem, num_loops=4, pointer_features=True
        )[0][:, -1:]
        route, token, _ = model.pointer.scores(h, mem.sources)
        logits = model.embedder.project_logits(model.pointer.generation_features(h))
        mass = route[:, 0, :1].exp() * logits[:, 0].float().softmax(-1)
        mass.scatter_add_(1, mem.sources.ids, route[:, 0, 1:2].exp() * token[:, 0].exp())
        mass[:, reject] = 0
        confidence = mass.amax(1)
        answers = generate(model, tok, rows)
        truth = [target(tok, r.answer)[0] for r in rows]
        guards = [supported(r.prompt, r.records) for r in rows]
        modes = {}
        for key, accept in (
            ("raw", [True] * len(rows)),
            ("confidence", confidence.ge(0.5).tolist()),
            ("unique", guards),
        ):
            out = [a if ok else reject for a, ok in zip(answers, accept, strict=True)]
            modes[key] = dict(
                correct=sum(a == y for a, y in zip(out, truth, strict=True)),
                abstain=out.count(reject),
                malformed=out.count(None),
            )
        result[kind] = dict(
            modes=modes, answerability_brier=round(((confidence - float(kind in SUPPORTED)) ** 2).mean().item(), 6)
        )
    return result


def relation(index, kind):
    """Same question, two visible worlds. Answer must change when the relevant edge changes."""
    rng = Random(index)
    a, b, c, d, e, f = rng.sample(NAMES if kind == "entities" else PEOPLE, 6)
    order = rng.sample(range(6), 6)
    for u, v in ((b, c), (c, b)):
        if kind == "inverse":
            facts = [f"The {s} called the {t}." for s, t in ((u, a), (v, d), (a, e), (d, f), (e, b), (f, c))]
            prompt, answer = f"The person who called the {a} is the", u
        elif kind == "context":
            facts = [f"In summer the {a} called the {u}.", f"In winter the {a} called the {v}."]
            facts += [
                f"In {season} the {s} called the {t}." for season in ("summer", "winter") for s, t in ((d, e), (f, d))
            ]
            prompt, answer = f"In summer the {a} called the", u
        else:
            x, y, z = {
                "entities": ("called", "helped", "called"),
                "new_verbs": ("greets", "visits", "follows"),
                "diamond": ("saw", "met", "helped"),
            }[kind]
            # Swap the first edge. In the diamond, query the intermediate node before convergence.
            edges = [(a, x, u), (a, y, v), (b, y, d), (c, y, e), (d, z, f), (e, z, a)]
            if kind == "diamond":
                edges = [(a, x, u), (a, z, v), (b, y, d), (c, y, e), (d, z, f), (e, z, f)]
                prompt, answer = f"The person the person the {a} {x} {y}", d if u == b else e
            else:
                prompt, answer = f"The person the person the person the {a} {x} {y} {z}", f if u == b else a
            facts = [f"The {s} {p} the {t}." for s, p, t in edges]
        yield Example(Scope(f"transfer/{index}", "development"), tuple(facts[j] for j in order), prompt, answer)


def transfer(model, tok, ids):
    result = {}
    for kind in ("inverse", "context", "entities", "new_verbs", "diamond"):
        rows = [r for i in ids for r in relation(i, kind)]
        result[kind] = {}
        for name, reader in (("full", Reader(model, 8)), ("plain", intervention(model, "plain", None))):
            answers = generate(reader, tok, rows)
            hits = [a == target(tok, r.answer)[0] for a, r in zip(answers, rows, strict=True)]
            result[kind][name] = sum(all(hits[j : j + 2]) for j in range(0, len(hits), 2))
    return result


def free(model, tok, row, limit=6):
    """Allow arbitrary token and span actions until newline or the fixed ceiling."""
    if model.training or row.scope.split != "development":
        raise ValueError("Frozen development example required")
    x, events, allow, mem = prepare(model, tok, [row])
    opts = dict(encoded_mem=mem, num_loops=4, pointer_features=True, use_cache=True)
    h, cache, _ = model.forward_hidden(x, rows=events, attention_allow_mask=allow, **opts)
    stop = tok.token_to_id("\n")
    out = []
    while len(out) < limit:
        (action,) = choose(model, h, mem, stop, limit - len(out))
        out.extend(action)
        if stop in action or len(out) == limit:
            break
        h, cache, _ = model.forward_hidden(x.new_tensor([action]), past_cache=cache, **opts)
    return out


def phrase(index, edit):
    """The ordered adjective-noun phrase never occurs in the records."""
    row = example(index, "owner", "development", edit)
    color = example(index, "compose", "development", edit).answer
    return replace(row, answer=color + " " + row.answer)


def compose(model, tok, rows):
    """A deliberately explicit comparator. Read noun, then query its color using only the generated noun."""
    nouns = generate(model, tok, rows)
    out = [[] for _ in rows]
    queries = []
    for i, (row, noun) in enumerate(zip(rows, nouns, strict=True)):
        if noun is None:
            continue
        word = tok.decode([noun]).strip()
        if not word.isalpha() or tok.encode(" " + word) != [noun]:
            continue
        queries.append((i, replace(row, prompt=f"The {word} is", answer="")))
    if queries:
        colors = generate(model, tok, [q for _, q in queries])
        for (i, _), color in zip(queries, colors, strict=True):
            if color is not None:
                out[i] = [color, nouns[i], tok.token_to_id("\n")]
    return out


def generation(model, tok, ids):
    rows = [phrase(i, edit) for i in ids for edit in ("base", "binding")]
    expected = [tok.encode(" " + r.answer + "\n") for r in rows]
    if any(len(y) != 3 or any(r.answer in f for f in r.records) for y, r in zip(expected, rows, strict=True)):
        raise ValueError("Expected two separate facts")
    results = {}
    explicit = [replace(r, prompt=f"The color and item for the {r.prompt.split()[1]} are") for r in rows]
    for name, outputs in (
        ("free", [free(model, tok, r) for r in rows]),
        ("explicit", [free(model, tok, r) for r in explicit]),
        ("assembled", compose(model, tok, rows)),
    ):
        exact = [a == y for a, y in zip(outputs, expected, strict=True)]
        results[name] = dict(
            exact=sum(exact),
            pairs=sum(all(exact[j : j + 2]) for j in range(0, len(exact), 2)),
            color=sum(a[:1] == y[:1] for a, y in zip(outputs, expected, strict=True)),
            item=sum(a[1:2] == y[1:2] for a, y in zip(outputs, expected, strict=True)),
            terminated=sum(a[-1:] == y[-1:] for a, y in zip(outputs, expected, strict=True)),
            early=sum(tok.token_to_id("\n") in a[:2] for a in outputs),
        )
    return results


@torch.inference_mode()
def run(job):
    tokenizer, root, here, phase, seed, arm = job
    tok = load(tokenizer)
    model, head, info = read(root, here, seed, arm)
    ids = range(START[phase] + 500, START[phase] + 500 + N)
    result = dict(
        model=info["fingerprint"],
        followup=score(model, tok, head, phase, ("entry_only", "zero_prompt", "zero_suffix", "learned_no_cursor")),
        uncertainty=uncertainty(model, tok, ids),
        transfer=transfer(model, tok, ids),
        generation=generation(model, tok, ids),
    )
    if _fingerprint(model) != info["fingerprint"]:
        raise ValueError("Evaluation changed the model")
    save(here / f"{arm}.abilities.json", result)
    print(phase, seed, arm, result["generation"], flush=True)


if __name__ == "__main__":
    launch(run)
