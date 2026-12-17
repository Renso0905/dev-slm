"""Synthetic checkpoints over real reference row lengths. No forward, gradients or steps."""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from dev_slm.data.corpus import lines, sha
from dev_slm.data.validation import reference
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import development_runtime as rt
from dev_slm.train import telemetry
from dev_slm.train.development import ENDS, SAVES, SOURCES, digest, initial
from dev_slm.train.scenarios import advance_plan


def lengths(root):
    docs = {d["id"]: d["n"] for d in lines(root / "index/documents.jsonl") if d["split"] == "train"}
    rows = {w["id"]: [docs[i] for i in w["parts"]] for w in lines(root / "index/windows.jsonl")}
    rep = json.loads((root / "replay/forward.json").read_bytes())
    for w in json.loads((root / "replay/schedule.json").read_bytes()):
        rows[w["id"]] = [rep[j]["n"] for j in w["records"]]
    for part in range(6):
        for d in lines(root / f"worlds/{part}.jsonl"):
            if d["split"] == "train":
                rows[d["window"]["id"]] = [d["n"]]
    assert len(rows) == 97664
    return rows


def check(index, assets, proof, root):
    accounting = json.loads((proof / "accounting.json").read_bytes())
    monitor = reference(index, DevelopmentalTokenizer.load(index / "index/tokenizer.json"))
    release = json.loads((index / "manifest.json").read_bytes())
    if release["schema"] != "unified-corpus-v9":
        assert monitor == release["monitor"]
    meta = dict(release=sha(index / "manifest.json"), monitor=monitor)
    assert meta["release"] == accounting["release"]
    rows = lengths(index)
    ck = assets / "checkpoints/unified_2m/initial.pt"
    runtime = rt.setup(ck)
    state = initial()
    counters = dict(update=0, weights=rt.TENSORS, revision="synthetic", contract=digest(meta))
    rt.save(root, state, runtime, meta, "synthetic", counters)
    scores = [0] * 4
    by_source = Counter(dict.fromkeys(SOURCES, 0))
    stops = [1, 27, 33, 99, 306, 2442, 2443, 3051]
    losses = []
    checked = []
    for u in range(1, 3053):
        plan = advance_plan(state, "none")
        delta = [0] * 4
        sources = Counter(dict.fromkeys(SOURCES, 0))
        for w in plan["windows"]:
            group = rows[w["id"]]
            for j in range(4):
                n = (
                    group[0]
                    - 95
                    - j
                    + (95 - j if w["layout"] == "causal_ntp" else 0)
                    + sum(max(0, x - j) for x in group[1:])
                )
                delta[j] += n
                if not j:
                    sources[w["source"]] += n
        scores = [a + b for a, b in zip(scores, delta, strict=True)]
        by_source.update(sources)
        model, opt, ema, schedule = runtime
        opt.set_lr_multiplier(schedule.lr_multiplier(u - 1))
        if u == 2443:
            ema.shadow = {k: t.detach().clone() for k, t in model.state_dict().items()}
        ema.num_updates = max(0, u - 2442)
        counters.update(
            update=u, slots={}, scored=scores, by_source=dict(by_source), controller=telemetry.controller_digest(state)
        )
        metrics = {}
        if plan["metrics"] or plan["save"]:
            metrics.update(
                physical=32768,
                **dict(zip(telemetry.HEADS, scores, strict=True)),
                **{"targets_" + k: v for k, v in by_source.items()},
            )
        if u in SAVES:
            # Distinct best, current and last observations test the full history.
            val = 7 + (u % 7) / 10
            losses.append(val)
            counters["best"] = min(losses)
            metrics.update(
                vocabulary_loss=val,
                validation_targets=monitor["targets"],
                monitor=digest(monitor),
                relative_change_pct=100 * (val / min(losses) - 1),
            )
        telemetry.commit(
            root,
            state,
            "live",
            metrics,
            counters=counters,
            reductions=(delta, sources),
            monitor=monitor,
            battery={"synthetic": True} if u in ENDS else None,
        )
        if u in SAVES or u in stops:
            rt.save(root, state, runtime, meta, "synthetic", counters, authorized_stop=u in stops)
            runtime = rt.setup(ck)
            restored, recovered = rt.resume(root, runtime, meta, "synthetic")
            assert restored == state and recovered == counters
            state, counters = restored, recovered
            checked.append(u)
            print(u, flush=True)
    assert scores == [accounting["overall"]["head" + str(j)] for j in range(1, 5)]
    assert by_source == {k: v["head1"] for k, v in accounting["by_source"].items()}
    return dict(
        **meta,
        synthetic=True,
        updates=0,
        restarts=checked,
        off_schedule=stops,
        best=min(losses),
        validation_events=len(losses),
        heads=scores,
        by_source=dict(by_source),
        journal_bytes=(root / "events.jsonl").stat().st_size,
    )


if __name__ == "__main__":
    idx, assets, proof = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        result = check(idx, assets, proof, Path(tmp))
    (proof / "rehearsal.json").write_text(json.dumps(result, indent=2))
