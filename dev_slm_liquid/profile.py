"""Disposable synthetic GPU measurements. No production corpus, receipts or checkpoint writes."""

import argparse
import json
from time import perf_counter

import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.tokenizer import DevelopmentalTokenizer

from .model import scratch
from .runtime import Joint
from .stream import batch, development_loss, trajectory


@torch.no_grad()
def repetition(tok):
    """Measure immediate input echo at valid next-token positions before any updates."""
    batch_data = batch(tok, [trajectory(tok, 4)]).prepared.batch
    x = torch.from_numpy(batch_data.input_ids).cuda()
    y = torch.from_numpy(batch_data.ntp_labels).cuda()
    mask = torch.from_numpy(batch_data.attention_allow_mask).cuda()
    valid = y != -100
    report = {}
    for gain, rotate in ((1.0, False), (0.125, False), (0.125, True)):
        model = scratch("U", gain=gain, rotate=rotate).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.forward_logits(x, attention_allow_mask=mask, num_loops=4)[0].float()
        prediction = logits.argmax(-1)
        report[f"{model.cfg.tier}/{gain}"] = dict(
            scored=int(valid.sum()),
            echo=int((prediction[valid] == x[valid]).sum()),
            correct=int((prediction[valid] == y[valid]).sum()),
            nll=float(torch.nn.functional.cross_entropy(logits[valid], y[valid])),
        )
    return report


def run(tok):
    result = dict(device=torch.cuda.get_device_name(), seed=1701, scope="synthetic only", initial={}, plans=[])
    delivery = batch(tok, [trajectory(tok, 4)])
    for arm in ("U", "BLC", "BACA"):
        result["initial"][arm] = {}
        for gain in (1.0, 0.125):
            m = scratch(arm, gain=gain).cuda()
            with torch.no_grad():
                _, metrics = development_loss(m, delivery, 4)
            result["initial"][arm][gain] = metrics["sequence_loss"]
            del m
    for size in (4, 8):
        data = [
            batch(tok, [trajectory(tok, i, "prefix_lm" if i < 8 else "causal_ntp") for i in range(j, j + size)])
            for j in range(0, 32, size)
        ]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        joint = Joint(scratch("BACA", gain=0.125).cuda())
        torch.cuda.synchronize()
        start = perf_counter()
        metrics = joint.update(data, 8)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        result["plans"].append(
            dict(
                batch=size,
                accumulation=len(data),
                loops=8,
                **metrics,
                seconds=elapsed,
                positions_per_second=metrics["positions"] / elapsed,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
        )
        del joint
    result["repetition"] = repetition(tok)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    args = parser.parse_args()
    if sha(args.tokenizer) != TOKENIZER:
        parser.error("Expected pilot V8K")
    print(json.dumps(run(DevelopmentalTokenizer.load(args.tokenizer)), indent=2, allow_nan=False))
