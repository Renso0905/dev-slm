"""Isolate width, initialization and read implementation on the first batch. No optimizer step."""

from copy import deepcopy
from statistics import median
from time import perf_counter

import torch

from .bundle_v49 import SEEDS
from .efficiency import vocabulary_loss
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_balanced import Balanced6
from .v6_probe import NEW, battery_rows
from .v6_train import start, stories, streams
from .v62 import WIDTH, Context6, ContextCore
from .v62_eval import HISTORY as V61
from .v63_audit import HISTORY, half, parser
from .wheel_eval import score
from .wheel_probe import PANELS, panel


def first_batch(path, batch):
    model = deepcopy(path).train().cuda()
    params = dict(model.adapted().named_parameters())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.forward_hidden(batch[:, :-1], num_loops=4)[0]
        loss = vocabulary_loss(model, h, batch[:, 1:], 0)
    grads = torch.autograd.grad(loss, list(params.values()))
    return h.detach().cpu(), {k: g.cpu() for k, g in zip(params, grads, strict=True)}


def compare(wide, narrow):
    """Compare gradients on shared coordinates, excluding the two extra columns."""
    h, grads = wide
    y, other = narrow
    require(torch.equal(h, y) and grads.keys() == other.keys(), "Initial hidden or parameter drift")
    deltas = {}
    for name, g in grads.items():
        ref = other[name]
        shared = g[tuple(slice(n) for n in ref.shape)]
        if not torch.equal(shared, ref):
            deltas[name] = round((shared - ref).norm().item(), 9)
    return deltas


def counterfactuals(small, batch):
    original = Balanced6.expand(small).neural
    baseline = first_batch(original, batch)
    original.core = ContextCore(original.core, "control")
    same = compare(baseline, first_batch(original, batch))
    require(not same, "Equal-width wrapper changed gradients")
    control = Context6.expand(small, "control").neural
    actual = compare(baseline, first_batch(control, batch))
    with torch.no_grad():
        control.core.base.step[0].bias.copy_(original.core.base.step[0].bias[:WIDTH])
    aligned = compare(baseline, first_batch(control, batch))
    return dict(wrapper=same, control=actual, aligned_bias=aligned)


@torch.inference_mode()
def benchmark(model, prompt, depths=(1, 2, 4, 6, 8)):
    """Synchronized wall time per greedy next token. No KV cache, batch size one."""

    def one(depth):
        h = model.forward_hidden(prompt, num_loops=depth)[0]
        return model.embedder.project_logits(h[:, -1]).argmax(-1)

    times = {n: [] for n in depths}
    for n in depths:
        for _ in range(10):
            one(n)
    for i in range(len(depths)):
        for n in depths[i:] + depths[:i]:
            torch.cuda.synchronize()
            start_time = perf_counter()
            for _ in range(32):
                one(n)
            torch.cuda.synchronize()
            times[n].append(round((perf_counter() - start_time) * 1000 / 32, 5))
    return {n: dict(ms=values, tokens_per_second=round(1000 / median(values), 2)) for n, values in times.items()}


def run(a):
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    prompt = torch.tensor([tok.encode(battery_rows(tok)[NEW[0]][0].prompt)], device="cuda")
    history = read(HISTORY)
    records = {}
    for seed in SEEDS:
        prior = read(V61)["seeds"][str(seed)]
        refs = history["seeds"][str(seed)]
        require(prior["balanced"]["fingerprint"] == refs["6M"]["fingerprint"], "Equal-width retrain drift")
        small = start(a, seed, "3M", None)
        checks = counterfactuals(small, streams(tok, seed, text)["mixed"][0].cuda())
        print(seed, checks, flush=True)
        wheels = {}
        for name, model in (
            ("6M", Balanced6.load(a.six / f"{seed}.6M.mixed.pt")),
            ("control", Context6.load(a.context / f"{seed}.v62.control.pt")),
        ):
            require(model.metadata()["fingerprint"] == refs[name]["fingerprint"], "Wrong endpoint")
            wheels[name] = {}
            for key in PANELS:
                row = score(model.neural, tok, panel(key, "audit"), 4)
                require(len(row["strict"]) == refs[name]["wheels"][key], "Wheel replay drift")
                wheels[name][key] = dict(words=row["first"], pairs=len(row["pairs"]), strict=len(row["strict"]))
        depth = Context6.load(a.context / f"{seed}.v62.depth.pt")
        require(depth.metadata()["fingerprint"] == refs["depth"]["fingerprint"], "Wrong depth endpoint")
        full = benchmark(depth.neural.cuda(), prompt)
        depth.neural.cpu()
        reduced = benchmark(half(depth).cuda(), prompt, (2, 4))
        records[seed] = dict(gradient_delta=checks, wheels=wheels, depth=full, half=reduced)
        print(seed, wheels, full, flush=True)
    save(a.dest, dict(device=torch.cuda.get_device_name(), torch=torch.__version__, seeds=records))


if __name__ == "__main__":
    run(parser().parse_args())
