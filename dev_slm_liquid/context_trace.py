"""Post-hoc interventions at the scalar writes, before the frozen attention read."""

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_attention import LONG, make
from .context_fit import args
from .context_probe import ALL_SPLITS, FAMILIES, cases
from .pass_train import save
from .supplied import load
from .v5_report import read
from .wheels import LOOPS


def sites(ids, match):
    """Find previous outcomes sharing both (or neither) visible cues. Same count in each play."""
    if ids.ndim != 2 or ids.size(1) != 63 or len(ids) % 2 or not torch.equal(ids[::2, -3:], ids[1::2, -3:]):
        raise ValueError("Expected balanced pairs")
    records = ids[:, :-3].view(len(ids), 12, 5)
    equal = records[:, :, 1:3] == ids[:, None, -2:]
    mask = equal.all(-1) if match else (~equal).all(-1)
    if not (mask.sum(1) == 3).all() or not torch.equal(mask[::2], mask[1::2]):
        raise ValueError("Unmatched sites")
    selected = torch.zeros_like(ids, dtype=torch.bool)
    selected[:, 3:-3:5] = mask
    return selected


def exchange_writes(x, mask):
    other = x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    return torch.where(mask[..., None], other, x)


def intervention(model, ids, mask=None):
    handle = None
    if mask is not None:
        handle = model.core.base.write.register_forward_hook(lambda m, a, out: exchange_writes(out, mask))
    try:
        h = model.forward_hidden(ids, num_loops=LOOPS)[0]
        return model.embedder.project_logits(h[:, -1]).argmax(-1).view(-1, 2)
    finally:
        if handle is not None:
            handle.remove()


@torch.inference_mode()
def run(tok, root, wheels, out, seed, arm):
    model, _, _ = make(root, wheels, seed, arm)
    model.core.load_state_dict(torch.load(out / f"{seed}.{arm}.pt", map_location="cpu", weights_only=True))
    ev = read(out / f"{seed}.{arm}.eval.json")
    if _fingerprint(model) != ev["fingerprint"]:
        raise ValueError("Wrong checkpoint")
    model.cuda()
    split = "final" if arm in LONG else "audit"
    result = {}
    for family in FAMILIES:
        rows = cases(family, split)
        ids = torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda")
        actual = intervention(model, ids)
        truth = torch.tensor([tok.encode(" " + r.answer)[0] for r in rows], device="cuda").view(-1, 2)
        good = (actual == truth).all(-1)
        counts = dict(pairs=int(good.sum()))
        if counts["pairs"] != ev["panels"][f"{split}_{family}"]["4"]["pairs"]:
            raise ValueError("Replayed score changed")
        for name, match in (("both", True), ("neither", False)):
            swapped = intervention(model, ids, sites(ids, match))
            counts[name] = dict(
                reversed=int((good & (swapped == truth.flip(1)).all(-1)).sum()),
                kept=int((good & (swapped == truth).all(-1)).sum()),
            )
        if family == "exception":
            # The one exceptional cell changes on both polarities of the table.
            idx = torch.arange(len(truth), device="cuda")
            group = idx // 4
            exceptional = idx % 4 == (group + group // 4 + ALL_SPLITS.index(split)) % 4
            counts["exception_pairs"] = int((good & exceptional).sum())
        result[family] = counts
    save(out / f"{seed}.{arm}.trace.json", dict(fingerprint=ev["fingerprint"], results=result))
    print(seed, arm, result, flush=True)


if __name__ == "__main__":
    a = args(arms=("attention", "long", "review"))
    tok = load(a.tokenizer)
    for seed in a.seeds:
        for arm in a.arms:
            run(tok, a.root, a.wheels, a.out, seed, arm)
