"""5E review regressions. No training, confirmation or external harness."""

from collections import defaultdict

import pytest
import torch

from dev_slm.data.events import scene
from dev_slm.data.scorecard import physical_response
from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import Pilot, initial
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW
from dev_slm.train.trainer import build_model_from_tier


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(["kite lamp drum wagon red blue white label tag name."] * 40, vocab_size=768)


def window(i, skill, source, d=1):
    return dict(
        id=i,
        skill=skill,
        source=source,
        difficulty=d,
        layout="causal_ntp",
        memory=True,
        retrieval=3,
        cursor=i,
        delivered="emerging",
    )


def test_numerical_pointer(tmp_path):
    model = build_model_from_tier("m3", Pilot().tier)
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1)
    run = model, opt, CooldownEMA(model, start_step=2442), None
    p = opt.muon.param_groups[0]["params"][0]
    opt.muon.state[p]["momentum_buffer"] = torch.full_like(p, float("nan"))
    with pytest.raises(ValueError):
        rt.save(tmp_path, initial(), run, {}, "fixture", dict(update=0))
    assert not (tmp_path / "latest.json").exists()


@pytest.mark.parametrize("skill,source", [(1, "naming"), (2, "naming"), (9, "evidence")])
def test_local_position(skill, source, tok):
    import re

    hits = []
    for i in range(24):
        w = dict(window(i, skill, source), memory=False)
        a = scene(w, tok)
        labels = re.findall(r"(?:kite|lamp|drum|wagon) \w+: ([a-z ]+)\.", a.text)
        assert len(labels) > 1
        hits.append(labels[0] == tok.decode(list(a.events[0].answer)))
    assert 0 < sum(hits) < len(hits)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_tab_edit(depth, tok):
    w = dict(window(44, 7, "actions"), links=depth)
    a = scene(w, tok)
    for j in range(2):
        b = scene(w, tok, edit=f"tab{j}")
        assert a.book == b.book
        assert a.events[j].answer != b.events[j].answer
        assert a.events[1 - j].answer == b.events[1 - j].answer
        for case in (a, b):
            stations, tags, _ = case.structure["attempts"]
            assert physical_response(case.book.records, stations[j], tags[j]) == (
                tok.decode(list(case.events[j].answer)),
                depth,
            )


@pytest.mark.parametrize(
    "skill,needle",
    [
        (7, "open the gate"),
        (11, "look first"),
        (9, " carry?"),
        (3, "walked farther"),
        (6, "arrived earlier"),
        (6, "the same as"),
        (6, "outrank "),
    ],
)
def test_matched_review(skill, needle, tok):
    groups = defaultdict(set)
    for p in cases(WorldGenerator(35), 0, 1, skill, 2, tok):
        if needle in p.request.query:
            groups[p.request.query].add(p.expected)
    assert groups and all(len(v) > 1 for v in groups.values())
    if skill in (3, 6):
        assert all("unknown" in v for v in groups.values())


def test_competing_alias(tok):
    rows = [p for p in cases(WorldGenerator(45), 0, 0, 9, 1, tok) if p.family == "alias_cycle"]
    assert len({p.request.query for p in rows}) >= 2
    for left, right in (rows[:2], rows[2:]):
        assert left.request.query.replace("first", "second") == right.request.query
        assert left.request.book == right.request.book and left.expected != right.expected
    for p in rows:
        facts = [r.text.strip(".").split() for r in p.request.book.records]
        assert sum(1 for x in facts if x[1] == "carries" and any(x[0] in t and "names" in t for t in facts)) == 2


def test_bad_state_cannot_replace_or_load(tmp_path):
    import hashlib
    import json

    from dev_slm.train import telemetry
    from dev_slm.train.scenarios import advance_plan

    model = build_model_from_tier("m3", Pilot().tier)
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1)
    run = model, opt, CooldownEMA(model, start_step=2442), None
    state = initial()
    rt.save(tmp_path, state, run, {}, "fixture", dict(update=0))
    latest = tmp_path / "latest.json"
    previous = latest.read_bytes()
    for _ in range(31):
        advance_plan(state, "none")
        telemetry.commit(tmp_path, state, "simulation", dict(physical=32768))
    p = opt.muon.param_groups[0]["params"][0]
    q = opt.adamw.param_groups[0]["params"][0]
    m = opt.muon.state[p]
    m.update(step=31, momentum_buffer=torch.zeros_like(p), second_momentum_buffer=torch.zeros(p.shape[0], 1))
    v = opt.adamw.state[q]
    v.update(step=31, exp_avg=torch.zeros_like(q), exp_avg_sq=torch.zeros_like(q))
    for tensor, value in [
        (m["momentum_buffer"], float("nan")),
        (v["exp_avg_sq"], float("inf")),
        (m["second_momentum_buffer"], -1.0),
    ]:
        tensor.view(-1)[0] = value
        with pytest.raises(ValueError, match="Nonfinite"):
            rt.save(tmp_path, state, run, {}, "fixture", dict(update=31))
        assert previous == latest.read_bytes()
        tensor.zero_()
    rt.save(tmp_path, state, run, {}, "fixture", dict(update=31))
    ptr = json.loads(latest.read_bytes())
    data = torch.load(tmp_path / (ptr["sha256"] + ".pt"), map_location="cpu", weights_only=False)
    next(iter(data["optimizer"]["adamw"]["state"].values()))["exp_avg_sq"].fill_(float("inf"))
    tmp = tmp_path / "test.tmp"
    torch.save(data, tmp)
    ptr["sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.rename(tmp_path / (ptr["sha256"] + ".pt"))
    latest.write_text(json.dumps(ptr))
    with torch.no_grad():
        p.add_(1)
    before = p.detach().clone()
    with pytest.raises(ValueError, match="Nonfinite"):
        rt.resume(tmp_path, run, {}, "fixture")
    assert torch.equal(p, before) and torch.isfinite(v["exp_avg_sq"]).all()


def test_ema_state_contract():
    model = build_model_from_tier("m3", Pilot().tier)
    ema = CooldownEMA(model, start_step=2442)
    run = model, HybridMuonAdamW(model, lr=0.001, weight_decay=0.1), ema, None
    ema.update(model, step=2442)
    rt.validate_numerics(run, 2443)
    for u in (2442, 2444):
        with pytest.raises(ValueError):
            rt.validate_numerics(run, u)
    key = next(k for k, v in ema.shadow.items() if v.numel() > 10)
    value = ema.shadow.pop(key)
    with pytest.raises(ValueError):
        rt.validate_numerics(run, 2443)
    for item in (value.double(), value.flatten()[:2], torch.full_like(value, float("nan"))):
        ema.shadow[key] = item
        with pytest.raises(ValueError):
            rt.validate_numerics(run, 2443)
    ema.shadow[key] = value
    ema.shadow["extra"] = value
    with pytest.raises(ValueError):
        rt.validate_numerics(run, 2443)


def test_observer_matched_identity(tok):
    group = [p for p in cases(WorldGenerator(77), 0, 3, 11, 2, tok) if "look first" in p.request.query]
    assert len(group) == 4
    for p in group:
        assert any(b.request.context == p.request.context and b.expected != p.expected for b in group)
        assert any(b.request.query == p.request.query and b.expected != p.expected for b in group)
    assert all("watched" in p.request.context for p in group)


def test_all_five_positions():
    from collections import Counter

    from dev_slm.data.scorecard import local_binding

    c = Counter()
    for site, name in zip("east west rear upper side".split(), "oak birch elm ash maple".split(), strict=True):
        text = (
            "lamp east: oak. lamp west: birch. lamp rear: elm. lamp upper: ash. lamp side: maple. "
            f"lamp river means {site}.\nUnder river the name was {name}."
        )
        local_binding(text, 9, c)
    assert c["local_alias_first"] == 1
    for group in ("competing", "local_alias"):
        assert [c[f"{group}_slot_{j}"] for j in range(5)] == [1] * 5
