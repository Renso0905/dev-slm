"""Replay paired endpoints, check expansion provenance and probe cue identity without fitting."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .bundle_v49 import SEEDS
from .format_probe import LEXICONS
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_balanced import Balanced6
from .v6_probe import NEW, battery_rows
from .v6_train import POSITIONS, start, stories, streams
from .v61 import GatedPath
from .v61_eval import BALANCED
from .v62 import WIDTH, Context6
from .v62_depth import followup, groups
from .v62_eval import confirmation_rows
from .wheel_eval import predict, score
from .wheel_probe import PANELS, measure, panel

HISTORY = Path("reports/bi_liquid_v62.json")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "tokenizer",
        "cache",
        "root",
        "wheels",
        "previous",
        "interactions",
        "formats",
        "balanced",
        "six",
        "context",
        "dest",
    ):
        p.add_argument(key, type=Path)
    return p


def cosine(rows):
    """Average unordered distinct pairs, never comparing different contexts."""
    x = F.normalize(rows.float(), dim=-1)
    i, j = torch.triu_indices(x.size(-2), x.size(-2), 1, device=x.device)
    return round((x @ x.mT)[..., i, j].mean().item(), 6)


def cue_ids(tok):
    words = [w for index in (0, 3, 4) for axis in LEXICONS[index] for w in axis]
    tokens = [tok.encode(" " + word) for word in words]
    require(all(len(t) == 1 for t in tokens) and len(set(words)) == len({t[0] for t in tokens}) == 12, "Cue drift")
    return words, torch.tensor(tokens).flatten()


@torch.inference_mode()
def geometry(model, tokens, prompts):
    # Vary only the cue following the final source symbol. Keep all 96 histories identical across cues.
    ids = tokens.to(prompts.device)
    prefixes = prompts[:, :-2].repeat_interleave(len(ids), dim=0)
    batch = torch.cat((prefixes, ids.repeat(len(prompts))[:, None]), 1)
    emb = model.embedder
    vectors = dict(E0=emb.base.emb(ids), E1=emb.extra.table(ids), combined=emb.embed(ids))
    pre, post = [], []
    for chunk in batch.split(96):
        x = model.prelude(emb.embed(chunk), model.rope, is_causal=True)[0]
        y = model.input_block(x, model.rope, is_causal=True)[0]
        pre.append(x[:, -1])
        post.append(y[:, -1])
    vectors.update(
        prelude=torch.cat(pre).view(len(prompts), len(ids), -1),
        input_block=torch.cat(post).view(len(prompts), len(ids), -1),
    )
    return {key: dict(practiced=cosine(x[..., :8, :]), unseen=cosine(x[..., 8:, :])) for key, x in vectors.items()}


def half(system):
    # Same pre-Core residual interpolation as the v6.1 post-training intervention.
    model = system.neural
    path = GatedPath(system.memory, model.core, "half")
    path.load_state_dict(model.state_dict(), strict=True)
    return path.eval()


def panels(tok, held, history):
    rows = battery_rows(tok)

    def encode(data):
        return {k: (p, torch.tensor([tok.encode(r.prompt) for r in p], device="cuda")) for k, p in data.items()}

    orders = encode(confirmation_rows(tok, rows))
    require(
        history["confirmation"]
        == dict(story=digest(held["confirmation"]), orders=digest(torch.cat([x.cpu() for _, x in orders.values()]))),
        "Confirmation drift",
    )
    return encode({k: rows[k] for k in NEW}), orders


@torch.inference_mode()
def evaluate(model, tok, held, primary, orders, depth):
    wheels = {k: score(model.cpu(), tok, panel(k, "audit"), depth)["strict"] for k in PANELS}
    model.cuda()
    scores = []
    for rows, ids in primary.values():
        _, words, ends = predict(model, ids, depth)
        scores.append(measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok))
    follow = followup(model, tok, held, orders, depth)
    model.cpu()
    return dict(
        wheels=sum(map(len, wheels.values())),
        solved=groups(scores, "pairs"),
        exact=groups(scores, "strict"),
        followup=follow,
    ), wheels


def verify(row, stored):
    expected = dict(
        wheels=sum(stored["wheels"].values()),
        solved=stored["solved"],
        exact=stored["exact"],
        followup=dict(
            fresh=stored["language"]["fresh"], confirmation=stored["reserve"], solved=stored["orders"]["solved"]
        ),
    )
    require(row == expected, "Archived four-pass replay drift")


def audit_start(a, seed, old, new, stream):
    small = start(a, seed, "3M", None)
    require(
        old["source"] == new["source"] == small.metadata()["fingerprint"]
        and old["stream"] == new["stream"] == digest(stream)
        and old["positions"] == new["positions"] == POSITIONS,
        "Unpaired training",
    )
    wide, narrow = Balanced6.expand(small), Context6.expand(small, "control")
    require(
        wide.metadata()["fingerprint"] == old["start"] and narrow.metadata()["fingerprint"] == new["start"],
        "Expansion drift",
    )
    left = wide.neural.state_dict()
    right = narrow.neural.state_dict()
    require(left.keys() == right.keys(), "Parameter mismatch")
    differences = {}
    changed = 0
    for name, x in left.items():
        y = right[name]
        if x.shape != y.shape:
            differences[name] = [list(x.shape), list(y.shape)]
            x = x[tuple(slice(n) for n in y.shape)]
        if not torch.equal(x, y):
            require(name == "core.base.step.0.bias" and torch.equal(x[:256], y[:256]), "Unexpected initial change")
            changed = int((x != y).sum())
    require(len(differences) == 3 and changed == WIDTH - 256, "Expansion mismatch")
    return dict(shapes=differences, changed_shared_biases=changed)


def run(a):
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache, confirmation=True)
    history = read(HISTORY)
    require(digest(text) == history["story_pool"] and digest(held["fresh"]) == history["held"]["fresh"], "Story drift")
    primary, orders = panels(tok, held, history)
    words, ids = cue_ids(tok)
    results = {}
    for seed in SEEDS:
        ref = history["seeds"][str(seed)]
        old = read(BALANCED)["seeds"][str(seed)]["arms"]["mixed"]
        stream = streams(tok, seed, text)["mixed"]
        control = ref["control"]
        require(all(control[k] == ref["depth"][k] for k in ("source", "stream", "start")), "Unmatched depth fit")
        audit = audit_start(a, seed, old, dict(control, positions=history["positions"]), stream)
        counts = {
            k: torch.bincount(x[:, :, 1:].flatten(), minlength=8192)[ids].tolist()
            for k, x in zip(("games", "stories"), stream.chunk(2, dim=1), strict=True)
        }
        print(seed, audit, counts, flush=True)
        results[seed] = dict(audit=audit, target_counts=counts, scores={}, cosines={})
        pairs = {}
        for name in ("6M", "control", "depth"):
            system = (
                Balanced6.load(a.six / f"{seed}.6M.mixed.pt")
                if name == "6M"
                else Context6.load(a.context / f"{seed}.v62.{name}.pt")
            )
            require(system.metadata()["fingerprint"] == ref[name]["fingerprint"], "Endpoint drift")
            model = system.neural
            geo = geometry(model.cuda(), ids, primary[NEW[0]][1])
            results[seed]["cosines"][name] = geo
            print(name, geo, flush=True)
            model.cpu()
            for variant, path, depths in [
                (name, model, (4, 2) if name != "6M" else (4,)),
                (name + "_half", half(system), (4, 2) if name != "6M" else (4,)),
            ]:
                for n in depths:
                    row, wheels = evaluate(path, tok, held, primary, orders, n)
                    if variant == name and n == 4:
                        verify(row, ref[name])
                        pairs[name] = wheels
                    if variant == "6M_half":
                        verify(row, ref["post_half"])
                    if variant in ("depth", "control"):
                        require(row == history["posthoc_depth"][str(seed)][variant][str(n)], "Depth drift")
                    key = f"{variant}_{n}"
                    results[seed]["scores"][key] = row
                    print(
                        seed,
                        key,
                        len(row["solved"]),
                        sum(map(len, row["followup"]["solved"])),
                        row["wheels"],
                        row["followup"]["fresh"],
                        flush=True,
                    )
        audit["wheel_changes"] = {
            k: dict(
                lost=sorted(set(pairs["6M"][k]) - set(pairs["control"][k])),
                gained=sorted(set(pairs["control"][k]) - set(pairs["6M"][k])),
            )
            for k in PANELS
        }
    save(a.dest, dict(cues=words, seeds=results))


if __name__ == "__main__":
    run(parser().parse_args())
