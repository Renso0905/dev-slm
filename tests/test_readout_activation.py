"""Verify the complete deployed pair, and refusal of missing, mismatched or over-budget requests."""

import json

import pytest

import pilot_readout
from dev_slm.data.development_sources import sha
from dev_slm.train import pilot
from dev_slm.train.development import digest
from readiness5t.contract import ROOT, code, read
from release5u import policy
from release5u.report import REPORT


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def test_only_reviewed_readout_is_bound(tmp_path):
    cfg = policy.issued()
    history = read(REPORT)
    held = read(ROOT / "tests/fixtures/phase5u_hold/phase5u.json")
    assert cfg == dict(
        held,
        phase6="authorized",
        training_authorized=True,
        release_sha256="ac9887a706f9e383f5402c88caf60dbddde2baaf3fbfd15520ebcddc082ba500",
        review_sha256="b3a3ab177be64e54df7a5bd5f8896449de751a8b2c0758b095ea7c84bb595c12",
    )
    assert policy.PIN == sha(policy.CONFIG) == "544266654c791803e83651450add719578fb97bd2b624237ee8ffede65502d42"
    assert code(ROOT / "release5u") == {
        **history["implementation"],
        "activation.py": "d351dea36de2000cf76bfcf5049c3b23bf3c83c0cbc6d3523db8d7b1eaa601e1",
    }
    assert policy.scope() == history["stack"]
    report = read(ROOT / "reports/unified_2m_readout.json")
    spec = report["configuration"]
    assert spec["stop"] == 31 and spec["tier"] == "M3-2M-UNIFIED-READOUT"
    assert spec["pilot_driver"] == sha(pilot_readout.__file__)
    assert spec["readout"] == code(ROOT / "dev_slm_readout")
    assert digest(spec) == report["review_candidate"]
    release = dict(schema="unified-ten-release.1", stack=spec, owner_decisions=cfg["owner_decisions"])
    decision = dict(
        schema="unified-ten-review.1",
        release=cfg["release_sha256"],
        scope=cfg["review_scope"],
        plan=spec["plan"],
        decision="approved",
    )
    for key, record in (("release_sha256", release), ("review_sha256", decision)):
        path = tmp_path / key
        path.write_bytes(encode(record))
        assert sha(path) == cfg[key]
    policy.decision(cfg, spec, release, decision)
    for other in (policy.scope(), dict(spec, stop=32), dict(spec, tensors="0" * 64)):
        with pytest.raises(ValueError):
            policy.decision(cfg, other, release, decision)
    with pytest.raises(ValueError):
        policy.decision(cfg, spec, release, dict(decision, decision="pending"))


@pytest.mark.parametrize("field", ["phase6", "training_authorized", "release_sha256", "review_sha256"])
def test_one_missing_field_blocks_activation(monkeypatch, field):
    cfg = policy.policy()
    cfg[field] = None
    monkeypatch.setattr(policy, "policy", lambda: cfg)
    with pytest.raises(PermissionError):
        policy.issued()


def test_no_grant_or_wrong_scope(tmp_path):
    grant = tmp_path / "grant.json"
    scope = dict(revision="fixture", mode="production", policy=policy.PIN)
    for change in (dict(decision="pending"), dict(revision="other"), dict(policy="different")):
        record = dict(scope, first=1, last=31, decision="authorize")
        record.update(change)
        grant.write_bytes(encode(record))
        with pytest.raises(PermissionError):
            pilot.read_owner(grant, sha(grant), scope)
    with pytest.raises(PermissionError):
        pilot.read_owner(grant, "0" * 64, scope)
    with pytest.raises(ValueError):
        policy.bounds(dict(decision="authorize", first=1, last=32), 0, "start", None)
