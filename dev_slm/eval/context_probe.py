"""M7 delayed recall and stream test using a disposable session, independent of entailment-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dev_slm.eval.capabilities import EPISODIC_DISTRACTOR_TEXTS, EPISODIC_FACT_ITEMS
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.session import SessionReader
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.tokenizer import DevelopmentalTokenizer


def measure(reader):
    correct = found = 0
    predictions = []
    for i, item in enumerate(EPISODIC_FACT_ITEMS, 1):
        scores = reader.score_continuations(item.prompt, format_choice_continuations(item.choices))
        predictions.append(int(np.argmax(scores)))
        correct += int(predictions[-1] == item.target_index)
        found += int(any(x["turn"] == i for x in reader.last_recalled))
    return dict(items=len(EPISODIC_FACT_ITEMS), correct=correct, source_recalled=found, predictions=predictions)


def run(model, tok, directory, device, depth):
    db = directory / "history.sqlite"
    report = dict(device=device, loops=8, stream=[])
    with SessionReader(model, tok, db, device=device) as reader:
        report["empty"] = measure(reader)
        for item in EPISODIC_FACT_ITEMS:
            reader.observe(item.fact_text)
        filler = "\n".join(EPISODIC_DISTRACTOR_TEXTS)
        for target in (4096, depth):
            while reader.field.tokens < target:
                reader.observe(filler)
            f = reader.field
            assert f.positions <= f.config.capacity and f.compactions > 0
            counts = f.mass.sum(2)
            assert torch.all(counts == f.tokens - f.positions + f.config.wells)
            assert torch.isfinite(f.keys).all() and torch.isfinite(f.values).all()
            report["stream"].append(
                dict(
                    tokens=f.tokens,
                    positions=f.positions,
                    capacity=f.config.capacity,
                    tensor_bytes=f.state_bytes,
                    compactions=f.compactions,
                    disk_bytes=db.stat().st_size,
                )
            )
            print(report["stream"][-1], flush=True)
        reader.recall_tokens = 0
        report["field_only"] = measure(reader)
        reader.recall_tokens = 96
        reader.recall_channel = "memory"
        report["field_and_memory"] = measure(reader)
        reader.recall_channel = "kv"
        report["field_and_kv_replay"] = measure(reader)
        tail = list(tok.encode(filler + "\n"))
        while len(tail) < reader.field.positions:
            tail = tok.encode(filler + "\n") + tail
        tail = tail[-reader.field.positions :]
    with SessionReader(model, tok, directory / "window.sqlite", device=device, recall_tokens=0) as window:
        with window._amp_ctx():
            window.field.ingest(tail)
        report["recent_only"] = measure(window)
    with SessionReader(model, tok, db, device=device) as reopened:
        report["reopened"] = measure(reopened)
        report["reopen_matches"] = sum(
            x == y
            for x, y in zip(
                report["reopened"]["predictions"], report["field_and_kv_replay"]["predictions"], strict=True
            )
        )
        assert reopened.field.tokens == report["stream"][-1]["tokens"]
        reopened.observe("Zorvall stores the map inside a red chest.", slot="map")
        reopened.observe("Zorvall stores the map inside a blue chest.", slot="map")
        reopened.generate("Question: Where does Zorvall store the map?\nAnswer:", max_new_tokens=8)
        report["correction_retrieved"] = any("blue chest" in r["text"] for r in reopened.last_recalled)
        assert report["correction_retrieved"] and all("red chest" not in r["text"] for r in reopened.last_recalled)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("runs/m3_10m_v8k_stage2_100m"))
    ap.add_argument("--output", type=Path, default=Path("runs/m7_context.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tokens", type=int, default=16384)
    args = ap.parse_args()
    run_path = args.run
    model, _ = load_checkpoint_model(run_path / "checkpoint_final.pt", device=args.device)
    tok = DevelopmentalTokenizer.load("shards/dev100m_v3_v8k_stage2/tokenizer.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as d:
        report = run(model, tok, Path(d), args.device, args.tokens)
    report["run"] = run_path.name
    print(report)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
