"""Research-only one-step latent prediction for a separate v4.9 continuation (#60)."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule

from .bundle_v49 import SEEDS, load_bundle, save_bundle
from .study_v4111 import filtered
from .supplied import LOOPS, load

STEPS = 256
BATCH = 8
WIDTH = 64
HOLDOUT = 256
LR = 0.0001
WEIGHT = 0.1


class NextLat(nn.Module):
    """Condition only the auxiliary head on the next token."""

    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(nn.Linear(320, 64, bias=False), nn.SiLU(), nn.Linear(64, 256, bias=False))

    def forward(self, hidden, next_embeddings, valid):
        if valid.shape != hidden[:, 1:].shape[:2] or next_embeddings.shape[:2] != valid.shape:
            raise ValueError("Expected one causal transition per adjacent pair")
        current = hidden[:, :-1].float()
        target = hidden[:, 1:].detach().float()
        inputs = torch.cat((current, next_embeddings.detach().float()), -1)
        losses = F.smooth_l1_loss(self.predict(inputs).float(), target, reduction="none").mean(-1)
        return losses.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def windows(words, ids, lengths, tok, train_size, test_size, width):
    """One contiguous normalized passage per story. Never pack across documents."""
    encoded = [tok.encode_word(w) for w in words]
    train, test = [], []
    ends = lengths.cumsum()
    seen = set()
    for order, sink, limit in ((range(len(ends)), train, train_size), (reversed(range(len(ends))), test, test_size)):
        for i in order:
            tokens = []
            for word in ids[ends[i] - lengths[i] : ends[i]]:
                tokens.extend(encoded[word])
                if len(tokens) >= width + 1:
                    break
            if len(tokens) <= width:
                continue
            row = tuple(tokens[: width + 1])
            if row in seen:
                continue
            seen.add(row)
            sink.append(row)
            if len(sink) == limit:
                break
        if len(sink) != limit:
            raise ValueError("Insufficient disjoint story windows")
    return torch.tensor(train), torch.tensor(test)


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def losses(model, rows, head=None):
    # The backbone gets only the causal input. The final label is never fed to either head.
    x, y = rows[:, :-1], rows[:, 1:]
    hidden, _, _ = model.forward_hidden(x, num_loops=LOOPS)
    logits = model.embedder.project_logits(hidden).float()
    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    if head is None:
        return ce, None
    valid = (x[:, 1:] >= 16) & (x[:, :-1] >= 16)
    return ce, head(hidden, model.embedder.emb(x[:, 1:]), valid)


@torch.inference_mode()
def evaluate(model, test):
    if model.training:
        raise ValueError("Expected frozen reader")
    device = next(model.parameters()).device
    values = []
    for batch in test.split(BATCH):
        ce, _ = losses(model, batch.to(device))
        values.append(ce.cpu())
    ce = torch.cat(values)
    return dict(nll=float(ce.mean()), late_nll=float(ce[:, WIDTH // 2 :].mean()), tokens=ce.numel())


def train(model, rows, arm):
    if arm not in ("ntp", "nextlat") or rows.shape != (STEPS * BATCH, WIDTH + 1):
        raise ValueError("Expected matched continuation")
    device = next(model.parameters()).device
    torch.manual_seed(model.seed)
    model.train()
    opt = HybridMuonAdamW(model, lr=LR, weight_decay=0.1, new_branch=model.cell)
    schedule = WSDSchedule(STEPS, STEPS // 20, STEPS // 5)
    head = None
    if arm == "nextlat":
        head = NextLat().to(device)
        aux = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.1)
    history = []
    start = perf_counter()
    for step, batch in enumerate(rows.split(BATCH)):
        scale = schedule.lr_multiplier(step)
        opt.set_lr_multiplier(scale)
        opt.zero_grad()
        if head is not None:
            aux.param_groups[0]["lr"] = LR * scale
            aux.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            nll, latent = losses(model, batch.to(device), head)
            loss = nll.mean() if latent is None else nll.mean() + WEIGHT * latent
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if head is not None:
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            aux.step()
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        history.append((float(nll.detach().mean()), float(latent.detach()) if latent is not None else 0.0))
    model.eval()
    return dict(
        seconds=round(perf_counter() - start, 3),
        steps=STEPS,
        targets=rows.size(0) * WIDTH,
        stream=digest(rows),
        first32=np.mean(history[:32], 0).tolist(),
        last32=np.mean(history[-32:], 0).tolist(),
        aux_params=sum(p.numel() for p in head.parameters()) if head is not None else 0,
    )


def run(out, seed, rows, test, *, experiment=False):
    folder = out / str(seed)
    expected = json.loads(Path("reports/bi_liquid_v4111.json").read_text())["runs"][f"{seed}_coverage"]["fingerprint"]
    arms = ("ntp", "nextlat") if experiment else ("v49",)
    for arm in arms:
        torch.cuda.reset_peak_memory_stats()
        model = load_bundle(folder / "v49.pt", device="cuda", parent=expected)
        if model.seed != seed:
            raise ValueError("Wrong starting seed")
        info = None
        if arm != "v49":
            info = train(model, rows, arm)
            fp = save_bundle(model, folder / f"{arm}.pt", arm=arm, parent=expected)
            del model
            model = load_bundle(folder / f"{arm}.pt", arm=arm, device="cuda", parent=expected)
            if _fingerprint(model) != fp:
                raise ValueError("Export mismatch")
        metrics = evaluate(model, test)
        result = dict(
            arm=arm,
            seed=seed,
            initial=expected,
            fingerprint=_fingerprint(model),
            training=info,
            holdout=digest(test),
            evaluation=metrics,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        print(result, flush=True)
        with (folder / f"{arm}.language.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    p.add_argument("--experiment", action="store_true", help="Train both matched continuations instead of scoring v4.9")
    p.add_argument("--stories", type=Path, help="Pinned TinyStories prefix for rebuilding a missing filtered archive")
    args = p.parse_args()
    if not args.cache.exists() and args.stories is None:
        p.error("Provide the verified v4.1.11 filtered story archive")
    data = windows(*filtered(args.stories, args.cache), load(args.tokenizer), STEPS * BATCH, HOLDOUT, WIDTH)
    for seed in args.seeds:
        run(args.out, seed, *data, experiment=args.experiment)
