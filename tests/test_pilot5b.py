import json
from contextlib import nullcontext

import pytest
import torch

from dev_slm.architecture import build_reader
from dev_slm.eval.generalization import _fingerprint
from dev_slm.eval.library_reader import LibraryReader
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import Pilot, initial
from dev_slm.train.development_runtime import resume, save
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule
from dev_slm.train.pilot import export_ema
from dev_slm.train.trainer import build_model_from_tier


def replica():
    model = build_model_from_tier("m3", Pilot().tier).eval()
    return (
        model,
        HybridMuonAdamW(model, lr=0.001, weight_decay=0.1),
        CooldownEMA(model, start_step=2442),
        WSDSchedule(3052, 153, 610),
    )


def test_recover_and_torn(tmp_path):
    import random

    import numpy as np

    rt = replica()
    meta = dict(release="synthetic")
    save(tmp_path, initial(), rt, meta, "revision", {"update": 0})
    (tmp_path / "pending.tmp").write_bytes(b"torn")
    (tmp_path / "events.jsonl").write_text('{"uncommitted":')

    def draws():
        return [random.random(), np.random.random(), torch.rand(1).item()]

    expected = draws()
    other = replica()
    got, c = resume(tmp_path, other, meta, "revision")
    assert expected == draws() and got == initial() and c == {"update": 0}
    assert _fingerprint(rt[0]) == _fingerprint(other[0])
    assert not (tmp_path / "events.jsonl").read_bytes()
    with pytest.raises(ValueError):
        resume(tmp_path, other, meta, "changed")
    ptr = json.loads((tmp_path / "latest.json").read_bytes())
    (tmp_path / (ptr["sha256"] + ".pt")).write_bytes(b"torn")
    with pytest.raises(ValueError):
        resume(tmp_path, other, meta, "revision")


def test_ema_export(tmp_path):
    tok = DevelopmentalTokenizer.train(["blue red lamp ribbon box lamp label."] * 24, vocab_size=768)
    model, opt, ema, schedule = replica()
    with torch.no_grad():
        model.pointer.router.bias.copy_(torch.tensor([-12.0, -12.0, 20.0]))
        for proj in (model.pointer.q_start, model.pointer.q_end):
            proj.weight.zero_()
    ema.update(model, step=2441)
    assert not ema.shadow and schedule.decay_start_step == 2442
    ema.update(model, step=2442)
    f = tmp_path / "fixture.pt"
    info = export_ema(f, model, ema, initial(), dict(release="fixture"), "mock")
    actual, payload = load_checkpoint_model(f)
    assert info["status"] == "fixture" and _fingerprint(model) == _fingerprint(actual) == info["state_sha256"]
    assert payload["summary"]["steps"] == 0

    def reads(net):
        reader = build_reader(net, tok, eval_loops=4, use_cuda_graph=False)
        results = []
        for passage in [False, True]:
            with (
                reader.visible_passage([40, 41, 99, 40, 41], [True, True, False, True, True])
                if passage
                else nullcontext()
            ):
                scores = reader.score_continuations("lamp", [" red", " blue"])
                value = reader.generate("lamp", max_new_tokens=4)
                results.append((scores, value, list(reader.copy_trace)))
        with MemoryManager(tok) as manager:
            scope = Scope("fixture", "train")
            manager.publish(scope, [Record("local", str(i), "semantic", "lamp blue red.", "page") for i in range(2)])
            read = manager.read(scope, "lamp")
            assert len(read.hits) == 1 and len(read.hits[0].origins) == 2
            r = LibraryReader(net, tok, loops=4)
            results.append(
                (r.rank("lamp", manager, read, ["red", "blue"]), r.respond("lamp", manager, read, max_ids=4))
            )
        return results

    results = reads(model)
    assert results == reads(actual)
    assert any(len(t["ids"]) >= 2 for t in results[1][2])
    key = next(iter(ema.shadow))
    for value in (torch.ones(1, dtype=torch.int64), torch.tensor(float("nan")).expand_as(ema.shadow[key])):
        ema.shadow[key] = value
        with pytest.raises(ValueError):
            export_ema(tmp_path / "bad.pt", model, ema, initial(), dict(release="fake"), "mock")
    del ema.shadow[key]
    with pytest.raises(ValueError):
        export_ema(tmp_path / "bad.pt", model, ema, initial(), dict(release="fake"), "mock")


def test_owner_scope_and_fence(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dev_slm.train import pilot

    calls = []
    monkeypatch.setattr(pilot.rt, "advance", lambda *args, **kw: calls.append(1))
    args = SimpleNamespace(root=pilot.Path("runs/never_start"), index=tmp_path, action="start", owner=None)
    with pytest.raises(PermissionError):
        pilot.launch(args)
    assert calls == []
    grant = tmp_path / "mock"
    grant.write_text(json.dumps(dict(first=1, last=31, decision="authorize", release="fixture")))
    pin = pilot.sha(grant)
    for h, rel in [(pin, "wrong"), ("0" * 64, "fixture")]:
        with pytest.raises(PermissionError):
            pilot.read_owner(grant, h, dict(release=rel))
    with pytest.raises(ValueError):
        save(tmp_path, initial(), replica(), {}, "fixture", dict(update=1))


def test_synthetic_cooldown_resume(tmp_path):
    from dev_slm.train.scenarios import advance_plan
    from dev_slm.train.telemetry import commit

    cursor = initial()
    runtime = replica()
    for u in range(1, 3053):
        advance_plan(cursor, "pass")
        if u in (2442, 2443):
            runtime[2].update(runtime[0], step=u - 1)
        if u == 3052:
            runtime[2].num_updates = 610  # synthetic counter only
        commit(tmp_path, cursor, "simulation", {})
        if u not in (305, 2442, 2443, 3052):
            continue
        save(tmp_path, cursor, runtime, {}, "synthetic", dict(update=u), authorized_stop=True)
        target = replica()
        other, counters = resume(tmp_path, target, {}, "synthetic")
        assert cursor == other and counters["update"] == u
        assert target[2].num_updates == max(0, u - 2442)
        if u == 3052:
            assert (tmp_path / "final-ema.pt").is_file()
            info = export_ema(tmp_path / "mock.pt", target[0], target[2], cursor, dict(release="fixture"), "mock")
            assert info["status"] == "fixture"
