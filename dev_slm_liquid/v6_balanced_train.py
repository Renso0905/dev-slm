"""Continue the common v6 starting points on the original matched streams."""

from pathlib import Path

import torch

from .balance_memory import Sessions
from .balance_report import LIVE
from .context_fit import fit
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_balanced import Balanced6
from .v6_train import POSITIONS, UPDATES, args, start, stories, streams
from .wheel_eval import predict
from .wheels import LOOPS

REFERENCE = Path("reports/bi_liquid_v6.json")


def initialize(a, seed, arm, rows, *, expand=Balanced6.expand):
    small = start(a, seed, "3M", None)
    prior = read(REFERENCE)["seeds"][str(seed)]["arms"]
    source = small.metadata()["fingerprint"]
    stream = digest(rows)
    for tier in ("3M", "5M"):
        old = prior[f"{tier}.{arm}"]
        require(old["stream"] == stream and old["positions"] == POSITIONS, "Training data drift")
    require(prior[f"3M.{arm}"]["start"] == source, "Starting point drift")
    system = expand(small)
    ids = rows[0, :, :-1]
    before, after = (predict(x.neural, ids, LOOPS) for x in (small, system))
    torch.testing.assert_close(before[0], after[0], atol=2e-5, rtol=1e-5)
    require(all(torch.equal(x, y) for x, y in zip(before[1:], after[1:], strict=True)), "Initial decoding changed")
    return system, dict(
        source=source, stream=stream, arm=arm, positions=POSITIONS, start=system.metadata()["fingerprint"]
    )


def check_active(model):
    layers = [model.core.base.step[2].weight[:, 256:]]
    if "vocabulary" in model.adapted():
        layers.append(model.embedder.extra.projection.weight)
        for block in (model.input_block, model.output_block):
            layers.extend((block.wo.weight, block.w_down.weight))
    require(all(bool(w.detach().abs().sum(0).gt(0).all()) for w in layers), "Inactive expansion")


def train(a, tok, seed, arm, rows):
    name = f"{seed}.6M.{arm}"
    system, provenance = initialize(a, seed, arm, rows)
    continue_fit(a, tok, seed, rows, name, system, provenance)


def continue_fit(a, tok, seed, rows, name, system, provenance, *, step_depth=None):
    require(not any((a.out / f"{name}.{ext}").exists() for ext in ("pt", "json")), "Run already exists")
    initial = system.metadata()
    live = Sessions(system.memory, tok)
    before = live.measure()
    print(name, system.budget(), before, flush=True)
    torch.manual_seed(seed + 6001)
    model = system.neural.cuda()
    stats = fit(
        model,
        rows.cuda(),
        steps=UPDATES,
        midpoint=live.revise,
        trainable=model.adapted().parameters(),
        step_depth=step_depth,
    )
    model.cpu()
    check_active(model)
    after = live.measure()
    meta = system.metadata()
    require(live.revised and before == after == LIVE, "Protected memory drift")
    require(meta["parent"] == initial["parent"] and meta["fingerprint"] != initial["fingerprint"], "Update drift")
    path = a.out / f"{name}.pt"
    system.export(path, a.root / str(seed) / "v49.pt")
    require(type(system).load(path).metadata() == meta, "Reload drift")
    save(a.out / f"{name}.json", dict(**meta, **provenance, before=before, after=after, **stats))
    print(name, after, stats["seconds"], flush=True)


if __name__ == "__main__":
    a = args()
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    require(digest(text) == read(REFERENCE)["story_pool"], "Wrong story pool")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seed in a.seeds:
        raw = streams(tok, seed, text)
        for arm in a.arms:
            train(a, tok, seed, arm, raw[arm])
