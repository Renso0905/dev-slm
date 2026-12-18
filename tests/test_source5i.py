"""Request-only mode must remain distinct from successful source validation."""

import hashlib
import json

import check_forward5i as audit
import pytest
from test_phase5i import Tiny, inventory


@pytest.fixture
def sample(tmp_path, monkeypatch):
    rows, data = inventory()
    request = dict(
        revision=audit.ORIGIN,
        required_field="word_prediction_corpus",
        groups=[{k: v for k, v in r.items() if k not in ("text", "ids")} for r in rows],
    )
    rq = tmp_path / "request.json"
    rq.write_bytes(json.dumps(request).encode())
    token = tmp_path / "index/tokenizer.json"
    token.parent.mkdir()
    token.write_bytes(b"token fixture")
    monkeypatch.setattr(audit, "TOKENIZER", audit.sha(token))
    monkeypatch.setattr(audit, "REQUEST", audit.sha(rq))
    monkeypatch.setattr(audit, "QUARANTINED_GROUPS", audit.digest(rows))
    monkeypatch.setattr(audit, "filtered", lambda *args: rows)
    monkeypatch.setattr(audit.DevelopmentalTokenizer, "load", lambda path: Tiny)
    source = tmp_path / "units.json"
    source.write_bytes(json.dumps(data).encode())
    return tmp_path, rq, source


def test_inventory_is_separate(sample):
    root, rq, source = sample
    result = audit.preflight(root, rq)
    assert result["status"] == "awaiting independent inventory" and result["original_units"] == 12
    for inv, pin in [(source, None), (None, audit.sha(source)), (source, "0" * 64), (rq, audit.sha(rq))]:
        with pytest.raises(ValueError):
            audit.preflight(root, rq, inv, pin)
    checked = audit.preflight(root, rq, source, audit.sha(source))
    assert checked["status"] == "inventory consistent with request" and not checked["release_created"]
    assert not (root / "manifest.json").exists()


def test_forged_input_and_ambiguous_json(sample):
    root, rq, source = sample
    obj = json.loads(source.read_bytes())
    obj["units"][0]["split"] = "validation"
    source.write_bytes(json.dumps(obj).encode())
    with pytest.raises(ValueError, match="split"):
        audit.preflight(root, rq, source, audit.sha(source))
    source.write_bytes(b'{"units":[],"units":[]}')
    with pytest.raises(ValueError, match="Duplicate"):
        audit.preflight(root, rq, source, hashlib.sha256(source.read_bytes()).hexdigest())
    rq.write_bytes(rq.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Request hash"):
        audit.preflight(root, rq)
