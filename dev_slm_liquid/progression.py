"""Pass-wise path discrimination on frozen development examples."""

from dataclasses import replace

import torch

from .readout_trace import prepare
from .score_v412 import heldout
from .supplied import COLORS, ITEMS, target
from .verify_paths import emissions, forward


def decode(model, tok, batch, cut):
    if model.training or any(r.scope.split != "development" for r in batch):
        raise ValueError("Frozen development examples required")
    device = model.cell.P.weight.device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        x, rows, allow, mem = prepare(model, tok, batch)
        if cut:
            ev = mem.evidence
            mem = replace(mem, evidence=replace(ev, links=torch.zeros_like(ev.links)))
        start = forward(model, x, mem, rows=rows, attention_allow_mask=allow, use_cache=True)
        word, long, _ = emissions(model, mem, start, "learned", None, None, True)
        tail = forward(model, word[:, None], mem, past_cache=start[-1])
        stop, _, _ = emissions(model, mem, tail, "learned", None, None, False)
    newline = tok.token_to_id("\n")
    pred = word.masked_fill(long | (word == newline) | (stop != newline), -1)
    return pred.cpu(), torch.stack(start[1], 1).cpu(), mem.sources.ids.cpu()


def measure(tok, batch, pred, paths, ids):
    """Only the scorer opens the answers. Sum duplicate source positions by token ID."""

    def token(word):
        return target(tok, word)[0]

    labels = []
    for e in batch:
        colors = {s.split()[-1][:-1]: s.split()[1] for s in e.records if " is " in s}
        (rival,) = colors.keys() - {e.answer}
        labels.append([e.prompt.split()[-3], colors[e.answer], colors[rival], e.answer, rival])
    gold = torch.tensor([[token(w) for w in row] for row in labels])
    masks = gold[:, :, None] == ids[:, None, :]
    if not masks.any(-1).all():
        raise ValueError("Unscorable token")
    mass = paths @ masks.float().transpose(1, 2)
    return {
        "correct": pred == gold[:, 3],
        "items": torch.isin(pred, torch.tensor([token(w) for w in ITEMS])),
        "colors": torch.isin(pred, torch.tensor([token(w) for w in COLORS])),
        "item_win": mass[:, :, 1] > mass[:, :, 2],
        "color_win": mass[:, :, 3] > mass[:, :, 4],
        "mass": mass,
    }


@torch.inference_mode()
def progression(model, tok, n=120):
    worlds = heldout(n)
    results = {}
    for mode in ("native", "cut"):
        runs = {}
        for name in ("competition", "competition_edit", "competition_saw"):
            data = worlds[name]
            parts = []
            for i in range(0, n, 40):
                batch = data[i : i + 40]
                result = decode(model, tok, batch, mode == "cut")
                parts.append(measure(tok, batch, *result))
            runs[name] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        orig = runs["competition"]
        pairs = {}
        for name, edit in (("records", "competition_edit"), ("query", "competition_saw")):
            other = runs[edit]
            item = orig["item_win"] & other["item_win"]
            color = orig["color_win"] & other["color_win"]
            pairs[name] = dict(
                correct=int((orig["correct"] & other["correct"]).sum()),
                item=item.sum(0).tolist(),
                color=color.sum(0).tolist(),
                transition=int((item[:, :2].any(-1) & color[:, -1]).sum()),
            )
        results[mode] = dict(
            n=n,
            mass=orig["mass"].double().mean(0).tolist(),
            answers={name: {k: int(r[k].sum()) for k in ("items", "colors", "correct")} for name, r in runs.items()},
            pairs=pairs,
        )
    return results
