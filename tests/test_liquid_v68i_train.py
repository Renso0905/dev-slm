"""Training manifest and prospective input checks for v6.8I."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v68g_train import combine, frozen
from dev_slm_liquid.v68i_train import ROWS, STREAMS, check_stream, design


def test_frozen_trajectories():
    plan = design()
    old = frozen()
    ref = read(Path("reports/bi_liquid_v68g.json"))
    assert tuple(plan["histories"]) == ROWS == ("960", "672")
    assert tuple(map(int, plan["candidates"])) == STREAMS == tuple(range(680901, 680909))
    assert plan["evaluation"] == old["evaluation"]
    assert plan["frozen_panel_reference"] == old["frozen_panel_reference"]
    assert plan["generator"] == old["generator"]
    tails = plan["excluded_suffix_sha256"]
    assert len(tails) == 11 and all(tails[k] == v["suffix_sha256"] for k, v in old["candidates"].items())
    assert len(set(tails.values()) | {r["suffix_sha256"] for r in plan["candidates"].values()}) == 19
    hashes = set()
    for h, row in plan["histories"].items():
        for k in ("batch_sha256", "inclusive_updates_and_stream", "archived_model_fingerprint"):
            assert row[k] == old["histories"][h][k]
        assert row["fork"] == ref["forks"][h]
        assert row["planned_trajectory_sha256"].keys() == plan["candidates"].keys()
        hashes.update(row["planned_trajectory_sha256"].values())
    assert len(hashes) == 16


def test_wrong_prefix_or_reused_stream_rejected():
    p = deepcopy(design())
    s = STREAMS[0]
    x = torch.arange(2304 * 2).view(2304, 1, 2)
    p["generator"].update(shape=list(x.shape), targets_per_trajectory=2304)
    p["candidates"][str(s)] = dict(generated_stream_sha256=digest(x), suffix_sha256=digest(x[1152:]))
    prefixes = {h: x[:1152] + int(h) for h in ROWS}
    for h, a in prefixes.items():
        p["histories"][h]["batch_sha256"] = digest(a)
        p["histories"][h]["planned_trajectory_sha256"][str(s)] = digest(combine(a, x))
    check_stream(x, s, p, prefixes)
    with pytest.raises(ValueError, match="History"):
        check_stream(x, s, p, dict.fromkeys(ROWS, prefixes["960"]))
    with pytest.raises(ValueError, match="Stream"):
        check_stream(x.flip(0), s, p, prefixes)
    p["excluded_suffix_sha256"]["old"] = digest(x[1152:])
    with pytest.raises(ValueError, match="Stream"):
        check_stream(x, s, p, prefixes)
