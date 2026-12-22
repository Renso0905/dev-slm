"""Exploratory learned context matching inside the previously trained pooled Core."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .context_fit import args, fit
from .context_play import STEPS, extended_stream, plays
from .nextlat_v49 import digest
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .v5_report import read
from .v5_train import LIMIT
from .wheel_pool import create

SHORT = ("attention", "uniform", "shuffled")
LONG = ("review", "long", "review_null", "long_null")
MODES = (*SHORT, *LONG)


def summarize(features, writes, projection, *, scale=6):
    """Read a scalar written at j by comparing the current state with the state at j-1."""
    n = features.size(1)
    with torch.autocast(features.device.type, enabled=False):
        q = F.normalize(projection(features.float()), dim=-1)
        k = F.pad(q[:, :-1], (0, 0, 1, 0))
        logits = scale * (q @ k.transpose(1, 2))
        future = torch.ones((n, n), dtype=torch.bool, device=q.device).triu(1)
        weights = logits.masked_fill(future, -torch.inf).softmax(-1)
        length = torch.arange(1, n + 1, device=q.device).view(1, n, 1)
        return ((weights @ writes.float()) * length.sqrt()).tanh()


class Attentive(nn.Module):
    """Use the same local features, scalar writes and recurrent refinement for both controls."""

    def __init__(self, core, *, learn_temperature=False):
        super().__init__()
        self.base = core
        self.match = nn.Linear(192, 32, bias=False)
        if learn_temperature:
            self.temperature = nn.Parameter(torch.tensor(6.0))

    def match_scale(self):
        if not hasattr(self, "temperature"):
            return 6
        # Select the live branch at the floor, including on builds with a zero clamp derivative there.
        return torch.where(self.temperature >= 6, self.temperature, 6.0)

    def forward(self, x, loops, disable=False, *, observe=None):
        core = self.base
        if disable:
            return core(x, loops)
        window = F.pad(core.input(x), (0, 0, 3, 0)).unfold(1, 4, 1).flatten(2)
        a, b = core.local(window).chunk(2, -1)
        features = core.norm(F.silu(a) * b)
        context = summarize(features, core.write(features), self.match, scale=self.match_scale())
        h = features
        for depth in range(1, loops + 1):
            h = core.update(h + core.step(torch.cat((h, features, features * context), -1)))
            if observe is not None and depth >= 2 and observe(depth, core.output(h)):
                break
        return core.output(h)


def make(root, wheels, seed, mode):
    if mode not in MODES:
        raise ValueError("Unknown context experiment")
    original, initial = parent(root, seed)
    previous = read(Path("reports/bi_liquid_wheels.json"))["seeds"][str(seed)]["arms"]["long_shared"]["fit"]
    model, entries = create(original, seed)
    model.core.load_state_dict(torch.load(wheels / f"{seed}.long_shared.pt", map_location="cpu", weights_only=True))
    if _fingerprint(model) != previous["fingerprint"] or initial != previous["initial"]:
        raise ValueError("Pooled start drift")
    if mode != "uniform":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 332)
            model.core = Attentive(model.core)
        entries += sum(p.numel() for p in model.core.match.parameters())
    if entries > LIMIT:
        raise ValueError("Over 3M")
    return model.eval(), entries, original


def run(tok, root, wheels, out, seed, mode):
    model, entries, original = make(root, wheels, seed, mode)
    frozen = _fingerprint(original)
    before = _fingerprint(model)
    key = "null" if mode == "shuffled" else "coherent"
    rows = (
        extended_stream(tok, seed, review=mode.startswith("review"), shuffle=mode.endswith("_null"))
        if mode in LONG
        else plays(tok, seed)[key][:STEPS]
    )
    print(seed, mode, entries, flush=True)
    stats = fit(model.cuda(), rows.cuda(), steps=len(rows))
    model.cpu()
    if _fingerprint(original) != frozen or _fingerprint(model) == before:
        raise ValueError("Wrong training scope")
    info = dict(
        seed=seed,
        arm=mode,
        entries=entries,
        initial=frozen,
        start=before,
        fingerprint=_fingerprint(model),
        stream=digest(rows),
        **stats,
    )
    with (out / f"{seed}.{mode}.pt").open("xb") as f:
        torch.save(model.core.state_dict(), f)
    save(out / f"{seed}.{mode}.json", info)
    print(seed, mode, info["seconds"], flush=True)


if __name__ == "__main__":
    a = args(arms=MODES)
    a.out.mkdir(exist_ok=True, parents=True)
    tok = load(a.tokenizer)
    for j, s in enumerate(a.seeds):
        for mode in a.arms[j:] + a.arms[:j]:
            run(tok, a.root, a.wheels, a.out, s, mode)
