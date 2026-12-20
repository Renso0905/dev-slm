"""Synthetic architecture checks with disposable copies. No persistent optimizer or session."""

import argparse
import json

import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.tokenizer import DevelopmentalTokenizer

from .architecture import Architecture
from .contexts import Bank
from .mesu import MESU
from .model import scratch
from .scan import Cursor, cue_key, scan
from .stream import batch, trajectory


@torch.no_grad()
def renewal(deliveries, design):
    model = scratch(design=design)
    matched = 0
    for d in deliveries:
        (row,) = d.rows
        # Scene 24 is the first return. Stop before the demonstrated button.
        event = row.events[24]
        tokens = torch.from_numpy(d.prepared.batch.input_ids)
        stop = event.start + tokens[0, event.start : event.end].tolist().index(272) - 1
        ids = tokens[:, :stop]
        bank = Bank(row.scope)
        _, (c,) = scan(model, model.forward_prelude_hidden(ids), ids, [Cursor(row, bank, torch.zeros(32))])
        cue = ids[0, event.start : event.cue_end].tolist()
        slot, expected = c.bank.read(cue_key(model, cue), soft=bool(design and design.soft_read))
        if c.bank.cursor != 24 or slot == c.bank.active:
            raise ValueError("Expected an uncommitted return to a distinct slot")
        matched += int(torch.allclose(c.h, expected, atol=1e-6))
    return matched


@torch.no_grad()
def sensitivity(device, anchor):
    m = scratch(gain=0.125, design=Architecture(condition_anchor=anchor))
    # Probe a fixed nonzero projection. The actual scratch projection is zero.
    m.cell.O.weight.normal_(std=0.001, generator=torch.Generator().manual_seed(1701))
    m.to(device)
    m.frozen_h = torch.linspace(-0.5, 0.5, 32, device=device)
    ids = torch.arange(40, 72, device=device)[None]
    results = {}
    for depth in (4, 8, 12):
        m.frozen_h = -m.frozen_h
        first = m.forward_hidden(ids, num_loops=depth)[0][:, -1]
        m.frozen_h = -m.frozen_h
        second = m.forward_hidden(ids, num_loops=depth)[0][:, -1]
        results[str(depth)] = float((second - first).norm())
    return results


def diagnose(tok, device):
    batches = [batch(tok, [trajectory(tok, k)]) for k in range(4, 8)]
    model = scratch(gain=0.125).to(device)
    before = _fingerprint(model)
    metrics = []
    for pairs, floor, weight in ((1, 0.01, 1.0), (4, 0.01, 1.0), (4, 0.05, 1.0), (4, 0.05, 1000.0)):
        trial = MESU(model, pairs=pairs, prior_rms_floor=floor, data_weight=weight)
        stats = trial.learn(batches[0], 4)
        metrics.append(dict(pairs=pairs, prior_rms_floor=floor, **stats))
    if before != _fingerprint(model):
        raise RuntimeError("Serving model changed")
    return dict(
        schema="unified-liquid-v2",
        seed=1701,
        device=device,
        training_steps_saved=0,
        pre_action_matches=dict(cases=len(batches), v1=renewal(batches, None), v2=renewal(batches, Architecture())),
        state_sensitivity=dict(entry=sensitivity(device, False), anchor=sensitivity(device, True)),
        disposable_mesu=metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if sha(args.tokenizer) != TOKENIZER:
        parser.error("Expected pilot V8K")
    print(json.dumps(diagnose(DevelopmentalTokenizer.load(args.tokenizer), args.device), indent=2, allow_nan=False))
