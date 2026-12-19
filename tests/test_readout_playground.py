"""Read-only publication, model filtering and checkpoint comparison."""

import json

import pytest
import torch

import readout_playground as ui
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import digest
from dev_slm.ui import WorkbenchRegistry
from dev_slm_readout.model import scratch


def save(root, update, model=None):
    folder = root / "readout-training"
    folder.mkdir(exist_ok=True)
    path = folder / "new.pt"
    torch.save(
        dict(
            schema="unified-ten-checkpoint.1",
            contract=dict(tier=ui.TIER, tokenizer=ui.TOKENIZER, mode="production"),
            position=dict(
                state=dict(update=update),
                cursor=dict(update=update),
                totals=dict(update=update, heads=[update * 31000]),
                weights=ui._fingerprint(model) if model is not None else None,
            ),
            model=model.state_dict() if model is not None else {},
        ),
        path,
    )
    pin = ui.sha(path)
    path.rename(folder / f"{pin}.pt")
    return dict(update=update, sha256=pin)


def publish(root, head):
    text = json.dumps(head)
    (root / "readout-training/latest.json").write_text(text)
    (root / "readout-receipt.json").write_text(text)


def test_pending_then_published_snapshot(tmp_path):
    catalog = ui.Catalog(tmp_path)
    assert catalog.snapshots() == {}
    first = save(tmp_path, 305)
    publish(tmp_path, first)
    assert list(catalog.snapshots()) == ["unified-2m-305"]
    next_head = save(tmp_path, 763)
    (tmp_path / "readout-training/latest.json").write_text(json.dumps(next_head))
    assert list(catalog.snapshots()) == ["unified-2m-305"]
    publish(tmp_path, next_head)
    (tmp_path / "readout-training/temporary.pt").write_bytes(b"partial")
    assert list(catalog.snapshots()) == ["unified-2m-763", "unified-2m-305"]
    item = catalog.snapshots()["unified-2m-763"]
    item.path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        item.load("cpu")


def test_only_ten_million_legacy_runs_can_generate(tmp_path, monkeypatch):
    def row(tier):
        return dict(id=tier.lower(), tier=tier, has_checkpoint=True)

    monkeypatch.setattr(
        WorkbenchRegistry,
        "list_runs",
        lambda self: [row(t) for t in ("2M", "5M", "10M", "M3-10M-V8K", "110M", "unknown")],
    )
    reg = ui.Playground(tmp_path, runs_dir=tmp_path)
    assert [r["id"] for r in reg.list_runs()] == ["10m", "m3-10m-v8k"]
    for run in ("2m", "5m", "unknown", "../10m", "unified-2m-763"):
        with pytest.raises(ValueError, match="disconnected"):
            reg._get_model(run, "cpu")


def test_real_comparison_with_fixed_weights(tmp_path, monkeypatch):
    folder = tmp_path / "dev500m_v3_v8k"
    folder.mkdir()
    tok = DevelopmentalTokenizer.train(["green apple"] * 32, vocab_size=512, min_frequency=2)
    tok.save(folder / "tokenizer.json")
    monkeypatch.setattr(ui, "TOKENIZER", ui.sha(folder / "tokenizer.json"))
    model = scratch()
    first = save(tmp_path, 305, model)
    second = save(tmp_path, 763, model)
    publish(tmp_path, second)
    reg = ui.Playground(tmp_path, runs_dir=tmp_path, shards_dir=tmp_path)
    ids = ["unified-2m-305", "unified-2m-763"]
    results = reg.generate_for_runs(
        run_ids=ids, prompt="apple", temperature=0, device="cpu", num_loops=4, use_memory=False, max_new_tokens=2
    )
    assert [r["run_id"] for r in results] == ids
    assert not any(r["error"] for r in results)
    assert results[0]["output"] == results[1]["output"]
    assert all(r["loops_run"] == 4 and r["store_used"] is None for r in results)
    assert first != second
    assert digest(json.loads((tmp_path / "readout-receipt.json").read_bytes())) == digest(second)
