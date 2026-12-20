"""Frozen reader controls for the paired v6.0 comparison."""

from concurrent.futures import ProcessPoolExecutor

import torch

from .balance_probe import PRIMARY, extend, panels
from .context_probe import summarize
from .context_report import pack
from .pass_report import require
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .v5_memory import battery
from .v6_train import args
from .wheel_probe import reader

NEW = tuple("v6_" + k for k in PRIMARY)


def battery_rows(tok):
    result = panels(tok)
    extend(tok, result, "v6_", seed=600013, split="confirm")
    return result


@torch.inference_mode()
def controls(job):
    tokenizer, root, out, seed = job
    tok = load(tokenizer)
    model, fp = parent(root, seed)
    checks = battery(model, tok)
    require(checks["fingerprint"] == fp, "Bank drift")
    rows = battery_rows(tok)
    scores = {}
    for key in NEW:
        scores[key] = {str(mode): pack(summarize(reader(model, tok, rows[key], mode))) for mode in ("zero_prompt", 8)}
        print(seed, key, scores[key], flush=True)
    save(out / f"{seed}.reader.json", dict(parent=fp, bank=checks["checks"], reader=scores))


if __name__ == "__main__":
    a = args()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(controls, [(a.tokenizer, a.root, a.out, seed) for seed in a.seeds]))
