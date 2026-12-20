"""Frozen, choice-free development checks for the supplied-evidence pilot."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.data.development_sources import TOKENIZER
from dev_slm.eval.generalization import _fingerprint

from .supplied import COLORS, ITEMS, LOOPS, example, fresh, inputs, load, mask, target

NEW_ITEMS = ("rock", "bed", "bus", "tree", "star", "sun")
EDITS = (
    "base",
    "binding",
    "property",
    "irrelevant",
    "question",
    "reorder",
    "missing_owner",
    "missing_item",
    "other_owner",
    "other_item",
)


def restore(folder, arm, device):
    saved = torch.load(folder / f"{arm}.pt", map_location="cpu", weights_only=True)
    stats = saved["stats"]
    model = fresh(arm, init_seed=stats["seed"])
    model.load_state_dict(saved["weights"], strict=True)
    if (
        stats["arm"] != arm
        or stats["tokenizer"] != TOKENIZER
        or stats["loops"] != LOOPS
        or stats["fingerprint"] != _fingerprint(model)
    ):
        raise ValueError("Checkpoint mismatch")
    return model.to(device).eval(), stats


def matched(stats):
    for k in ("steps", "size", "stream", "input_positions", "evidence_tokens", "ntp_targets", "seed", "loops"):
        if stats["U"][k] != stats["D"][k]:
            raise ValueError(f"Unmatched {k}")


def choose(model, hidden, memory, stop, remaining):
    if memory is None:
        return [[v] for v in model.embedder.project_logits(hidden[:, -1:])[:, 0].argmax(-1).tolist()]
    return [
        model.pointer.choose(
            hidden[i : i + 1, -1:], memory.sources.select(slice(i, i + 1)), model.embedder, remaining, {stop}
        )[0]
        for i in range(len(hidden))
    ]


@torch.inference_mode()
def generate(model, tok, examples, *, fork_a=True, fork_b=True, copy_path=None):
    """Greedy first action and newline from the model's own token. No candidate set or teacher forcing."""
    if model.training or any(e.scope.split != "development" for e in examples):
        raise ValueError("Expected frozen development run")
    device = model.embedder.logit_gain.device
    x, batch, rows = inputs(tok, examples, device)
    prefix = rows[0].prefix
    stop = tok.token_to_id("\n")
    allow = mask(x.size(1), prefix, device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        memory = None
        if fork_b:
            visible = model.forward_prelude_hidden(x, attention_allow_mask=allow)[:, :prefix]
            memory = model.encode_episodic_memory(batch, query_ctx=visible.mean(1))
            if copy_path is not None:
                memory = copy_path.bind(memory, x[:, :prefix])
        kwargs = dict(encoded_mem=memory, num_loops=LOOPS, pointer_features=True)
        h, cache, _ = model.forward_hidden(
            x, rows=rows if model.cell and fork_a else (), attention_allow_mask=allow, use_cache=True, **kwargs
        )
        first = choose(model, h, memory, stop, 2)
        # A span is already a failed two-ID answer, since no page contains a newline.
        tokens = torch.tensor([[action[0]] for action in first], device=device)
        h, _, _ = model.forward_hidden(tokens, past_cache=cache, **kwargs)
        last = choose(model, h, memory, stop, 1)
    return [a[0] if len(a) == 1 and a[0] != stop and b == [stop] else None for a, b in zip(first, last)]


def cases(kind, count):
    task = {"new_owner_lookup": "owner", "new_color_lookup": "item"}.get(kind, kind)
    if task not in ("owner", "item"):
        task = "compose"
    edit = kind if kind in EDITS else "base"
    batch = [example(i, task, "development", edit) for i in range(count)]
    if kind == "paraphrase":
        batch = [replace(e, prompt=f"For the {e.prompt.split()[-2]}, the color is") for e in batch]
    if kind in ("new_items", "new_owner_lookup", "new_color_lookup"):
        # Only the intermediate nouns change. The prompt, order and answer stay fixed.
        def rename(record):
            for old, new in zip(ITEMS, NEW_ITEMS):
                record = record.replace(" " + old + ".", " " + new + ".")
                record = record.replace(" " + old + " is", " " + new + " is")
            return record

        renamed = dict(zip(ITEMS, NEW_ITEMS))
        batch = [
            replace(
                e,
                records=tuple(map(rename, e.records)),
                prompt=rename(e.prompt),
                answer=renamed.get(e.answer, e.answer),
            )
            for e in batch
        ]
    return batch


def two_pass(model, tok, count, edit):
    """Software chooses the two templates. The model supplies the bridge, with no gold correction."""
    first = [example(i, "owner", "development", edit) for i in range(count)]
    final = [example(i, "compose", "development", edit) for i in range(count)]
    valid = correct = links = 0
    width = len(tok.encode("The key is"))
    for start in range(0, count, 24):
        batch = first[start : start + 24]
        predicted = generate(model, tok, batch)
        follow = []
        for i, (e, token) in enumerate(zip(batch, predicted)):
            if token is None or token < 16:
                continue
            noun = tok.decode([token]).strip()
            prompt = f"The {noun} is"
            if not noun or len(tok.encode(prompt)) != width or tok.encode(" " + noun) != [token]:
                continue
            # Never pass a gold intermediate into the second prompt, even on a miss.
            follow.append(replace(final[start + i], prompt=prompt))
            links += int(token == target(tok, e.answer)[0])
        valid += len(follow)
        if follow:
            answers = generate(model, tok, follow)
            correct += sum(a == target(tok, e.answer)[0] for a, e in zip(answers, follow))
    return dict(valid_bridge=valid, correct_bridge=links, correct=correct)


def score(model, tok, count, *, brief=False):
    before = _fingerprint(model)
    answers, correct, metrics = {}, {}, {}
    modes = ["owner", "item", "base"] if brief else ["owner", "item", *EDITS, "paraphrase", "new_items", "no_evidence"]
    if not brief:
        modes.extend(("new_owner_lookup", "new_color_lookup"))
    if model.cell and not brief:
        modes.append("no_liquid")
    for kind in modes:
        batch = cases(kind, count)
        guesses = []
        for start in range(0, count, 24):
            guesses += generate(
                model, tok, batch[start : start + 24], fork_a=kind != "no_liquid", fork_b=kind != "no_evidence"
            )
        gold = [target(tok, e.answer)[0] for e in batch]
        choices = ITEMS if kind == "owner" else COLORS
        if kind == "new_owner_lookup":
            choices = NEW_ITEMS
        valid = {target(tok, answer)[0] for answer in (*choices, "?")}
        answers[kind] = guesses
        correct[kind] = [a == b for a, b in zip(guesses, gold)]
        metrics[kind] = dict(
            correct=sum(correct[kind]),
            valid=sum(a in valid for a in guesses),
            abstain=guesses.count(target(tok, "?")[0]),
        )
    if not brief:
        paired = {}
        for name in (*EDITS[1:], "paraphrase", "new_items", "no_evidence", "no_liquid"):
            if name in answers:
                paired[name] = dict(
                    both_correct=sum(a and b for a, b in zip(correct["base"], correct[name])),
                    changed=sum(a != b for a, b in zip(answers["base"], answers[name])),
                )
        metrics["paired"] = paired
        metrics["two_pass"] = {k: two_pass(model, tok, count, k) for k in ("base", "binding", "property")}
        metrics["all_supported"] = sum(all(row) for row in zip(*(correct[k] for k in EDITS[:6])))
        metrics["complete"] = sum(all(row) for row in zip(*(correct[k] for k in EDITS)))
    if before != _fingerprint(model):
        raise RuntimeError("Evaluation changed the model")
    return metrics


def run(tok, folder, count):
    if count < 1:
        raise ValueError("Expected nonempty development split")
    models, stats, results = {}, {}, {}
    for arm in ("U", "D"):
        models[arm], stats[arm] = restore(folder, arm, "cuda")
    matched(stats)
    for arm, model in models.items():
        results[arm] = score(model, tok, count)
        print(arm, results[arm], flush=True)
    return dict(
        protocol="supplied-1",
        worlds=count,
        training=stats,
        results=results,
        initial={arm: score(fresh(arm, init_seed=stats[arm]["seed"]).cuda(), tok, count, brief=True) for arm in models},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--count", type=int, default=120)
    args = p.parse_args()
    report = run(load(args.tokenizer), args.folder, args.count)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
