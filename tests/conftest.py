"""Historical release inputs are opt-in. The deployment tests use the actual checked-out policy."""

import pytest


@pytest.fixture
def held_phase5u(monkeypatch):
    from readiness5t.contract import ROOT, read
    from release5u import policy
    from release5u.report import REPORT

    path = ROOT / "tests/fixtures/phase5u_hold"
    monkeypatch.setattr(policy, "CONFIG", path / "phase5u.json")
    monkeypatch.setattr(policy, "PIN", read(REPORT)["policy"])
    return path
