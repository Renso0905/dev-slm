"""Loss decomposition follows the actual segment and accumulation weights."""

import math
from dataclasses import replace

from dev_slm.train.trainer import development_loss

ROUTES = ("router_generate", "router_token", "router_span")
TERMS = ("sequence_loss", "mtp", "deep_sup_loss", "jepa_loss", "infonce_loss")


def segment_loss(model, batch, loops):
    # The original reducer combines sequence loss but retains auxiliaries for only the main block.
    # Call that same kernel once for each independent block to preserve all contributions.
    scores = []
    combined = None
    for index, part in enumerate((batch.batch, *batch.segments)):
        n = int((part.ntp_labels != -100).sum())
        if not n:
            raise ValueError("Empty block")
        item = replace(
            batch,
            batch=part,
            segments=(),
            stats=dict(batch.stats, scored=[n]),
            memory=None if index else batch.memory,
            origins=[] if index else batch.origins,
        )
        loss, metrics = development_loss(model, item, loops)
        combined = n * loss if combined is None else combined + n * loss
        scores.append((n, metrics))
    total = sum(n for n, _ in scores)
    if total != batch.stats["scored"][0]:
        raise ValueError("Segment count drift")
    result = {k: v for k, v in scores[0][1].items() if k.startswith("router_")}
    for key in TERMS:
        result[key] = sum(n * s.get(key, 0.0) for n, s in scores) / total
        result[key + "_n"] = sum(n for n, s in scores if key in s)
    result.update(targets=total, loss=combined.item() / total)
    return combined / total, result


def summarize(rows, loops):
    if len(rows) != 4:
        raise ValueError("Expected four microbatches")
    health = dict(loops=loops, width=8, physical=32768, targets=sum(s["targets"] for s in rows))
    for key in (*TERMS, "loss"):
        health[key] = sum(s[key] for s in rows) / len(rows)
    eligible = {k: sum(s.get(k + "_n", 0) for s in rows) for k in (*ROUTES, *TERMS)}
    for k in ROUTES:
        n = eligible[k]
        if n:
            health[k] = sum(s[k] * s[k + "_n"] for s in rows if s.get(k + "_n")) / n
            if not 0 <= health[k] <= 1:
                raise ValueError("Invalid router probability")
    if not all(math.isfinite(v) for v in health.values()):
        raise FloatingPointError("Nonfinite telemetry")
    mid = 0.3 if loops >= 4 else 0
    expected = (
        (1 - mid) * (health["sequence_loss"] + health["mtp"])
        + mid * health["deep_sup_loss"]
        + 0.02 * health["jepa_loss"]
        + 0.1 * health["infonce_loss"]
    )
    if not math.isclose(expected, health["loss"], abs_tol=1e-5):
        raise ValueError("Unreconciled loss")
    return dict(health, eligible=eligible)
