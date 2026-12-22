"""Compare both untouched step-zero files on synthetic memory controls and probe CUDA gradients."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from dev_slm_liquid.v7.export import restore as baseline
from dev_slm_liquid.v7.model import Options as Fixed
from dev_slm_liquid.v7.search import Book, Passage

from .export import restore
from .model import V71
from .spec import Options


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.no_grad()
def compare(old, current, book, changed, x):
    metrics = {}
    fresh = V71.scratch().eval()
    for snapshot in (Book(), book):
        a, b = [m.probabilities(m(x, 2, snapshot)) for m in (fresh, current)]
        if not torch.equal(a, b):
            raise RuntimeError("Step-zero probability mismatch")
    for label, model, opts in (("v7.0", old, Fixed(budget=1)), ("v7.1", current, Options(budget=1))):

        def predict(snapshot):
            r = model(x, 2, snapshot, opts)
            if r.ids.numel():
                raise RuntimeError("Expected empty evidence")
            return model.probabilities(r)

        a, b = predict(Book()), predict(book)
        metrics[label] = dict(
            parameters=sum(p.numel() for p in model.parameters()),
            empty_pack_max_probability_change=float((a - b).abs().max()),
        )

    def event_state(snapshot):
        _, pools = old.build_index(snapshot, x.device)
        return old.start(snapshot, pools)

    def bank(snapshot):
        result = current(x, 2, snapshot, Options(evidence=False))
        return result.banks[(), (20,)][0]

    for label, fn in (("v7.0", event_state), ("v7.1", bank)):
        metrics[label]["second_same_time_write_changes_state"] = not torch.equal(fn(book), fn(changed))
    for key, row in metrics.items():
        if (row["empty_pack_max_probability_change"] == 0) != (key == "v7.1") or (
            row["second_same_time_write_changes_state"] != (key == "v7.1")
        ):
            raise RuntimeError(metrics)
    return metrics


def probe(model):
    torch.cuda.reset_peak_memory_stats()
    x = torch.arange(1024, device="cuda") % 200 + 20
    pages = tuple(Passage(str(i), (20 + i, 365, 50 + i, 365, 21 + i, *range(60, 87)), "fixture", 0) for i in range(8))
    book = Book(pages)
    y = x.roll(-1)
    y[:511] = -100
    y[511:515] = x.new_tensor([20, 365, 50, 365])
    y[-1] = -100
    before = model.stamp()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(x, 511, book, Options(rounds=6))
        loss = model.loss(result, y)
    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    if bad or not torch.isfinite(loss) or before != model.stamp() or result.ids.numel() != 256:
        raise RuntimeError(f"Unexpected gradient or parameter change {bad}")
    return dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        precision="BF16 autocast",
        positions=len(x),
        rounds=len(result.slots),
        packed_tokens=result.ids.numel(),
        span_actions=len(result.spans),
        finite_gradient_tensors=len(list(model.parameters())),
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "current", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = (args.baseline, args.current)
    hashes = list(map(digest, paths))
    old = baseline(args.baseline)
    model = restore(args.current)
    a = Passage("a", (20, 365, 40, 365, 25), "fixture", 0)

    def pair(token):
        return Book((a, Passage("b", (20, 365, 41, 365, token), "fixture", 0)))

    metrics = compare(old, model, pair(27), pair(28), torch.tensor([20, 21, 22]))
    del old
    cuda = probe(model.cuda())
    if hashes != list(map(digest, paths)):
        raise RuntimeError("Checkpoint changed")
    report = dict(
        schema="baca-v7.1-step-zero",
        optimizer_updates=0,
        exact_scratch_reload_with_and_without_book=True,
        sha256=dict(zip(metrics, hashes, strict=True)),
        ledger=model.spec.ledger(),
        controls=metrics,
        cuda=cuda,
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
