"""Post-hoc interchange of evidence states between same-length counterfactual twins."""

import argparse
import json
from copy import copy
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .wheel_eval import adapted
from .wheel_pool import Alternative, create
from .wheel_probe import PANELS, panel
from .wheels import LOOPS


def exchange(x):
    """Keep the two identical query tokens' states and exchange all earlier positions."""
    if len(x) % 2 or x.size(1) <= 2:
        raise ValueError("Expected full pairs with an evidence prefix")
    swapped = x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    return torch.cat((swapped[:, :-2], x[:, -2:]), dim=1)


def swap_summary(core, x):
    """Exchange just the scalar contributions before accumulation. Local features stay fixed."""

    def exchange_contributions(module, args, writes):
        return writes.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)

    handle = core.write.register_forward_hook(exchange_contributions)
    try:
        return core(x, LOOPS)
    finally:
        handle.remove()


class Interchange(torch.nn.Module):
    """Use the standard causal model path, replacing states at a single boundary."""

    def __init__(self, block, before):
        super().__init__()
        self.block = block
        self.before = before

    def forward_cached(self, x, *args, **kwargs):
        if self.before:
            return self.block.forward_cached(exchange(x), *args, **kwargs)
        h, v0, kv, conv = self.block.forward_cached(x, *args, **kwargs)
        # The prelude sends both its residual stream and sensory values to the Core.
        return exchange(h), exchange(v0.transpose(1, 2)).transpose(1, 2), kv, conv


def original_interventions(model, ids):
    outputs = {}
    for key in ("normal", "prelude", "core"):
        view = copy(model)
        view._modules = view._modules.copy()
        if key == "prelude":
            view.prelude = Interchange(model.prelude, False)
        elif key == "core":
            view.coda = Interchange(model.coda, True)
        h = view.forward_hidden(ids, num_loops=LOOPS)[0]
        outputs[key] = view.embedder.project_logits(h[:, -1]).argmax(-1)
    return outputs


def interventions(model, ids):
    if model.training or not torch.equal(ids[::2, -2:], ids[1::2, -2:]):
        raise ValueError("Expected a frozen network and identical query tokens")
    if not isinstance(model, Alternative):
        return original_interventions(model, ids)
    x = model.prelude(model.embedder.embed(ids), model.rope, is_causal=True)[0]
    h = model.core(x, LOOPS)
    states = {
        "normal": h,
        "prelude": model.core(exchange(x), LOOPS),
        "core": exchange(h),
        "summary": swap_summary(model.core, x),
    }
    outputs = {}
    for key, state in states.items():
        final = model.coda(state, model.rope, is_causal=True)[0]
        outputs[key] = model.embedder.project_logits(model.final_norm(final)[:, -1]).argmax(-1)
    return outputs


@torch.inference_mode()
def run(tok, root, out, seed, base=False):
    original, fp = parent(root, seed)
    key = f"{seed}.base_shared" if base else f"{seed}.long_shared"
    info = json.loads((out / f"{key}.json").read_text())
    if base:
        model = adapted(original, out / f"{key}.pt")
    else:
        model, _ = create(original, seed)
        model.core.load_state_dict(torch.load(out / f"{key}.pt", weights_only=True, map_location="cpu"))
    if _fingerprint(model) != info["fingerprint"] or _fingerprint(original) != fp:
        raise ValueError("Wrong intervention checkpoint")
    results = {}
    for kind in PANELS:
        rows = panel(kind, "audit")
        ids = torch.tensor([tok.encode(r.prompt) for r in rows])
        predictions = interventions(model, ids)
        truth = torch.tensor([tok.encode(" " + r.answer)[0] for r in rows]).view(-1, 2)
        correct = (predictions["normal"].view(-1, 2) == truth).all(1)
        check = dict(normal=correct.nonzero().flatten().tolist())
        for layer in predictions.keys() - {"normal"}:
            actual = predictions[layer].view(-1, 2)
            check[layer] = dict(
                kept=int(((actual == truth).all(1) & correct).sum()),
                reversed=int(((actual == truth.flip(1)).all(1) & correct).sum()),
            )
        results[kind] = check
    part = "base_interchange" if base else "interchange"
    save(out / f"{seed}.{part}.json", dict(fingerprint=info["fingerprint"], panels=results))
    print(seed, [(k, len(v["normal"]), v["prelude"], v["core"], v.get("summary")) for k, v in results.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--base", action="store_true")
    a = p.parse_args()
    tok = load(a.tokenizer)
    for s in a.seeds:
        run(tok, a.root, a.out, s, a.base)
