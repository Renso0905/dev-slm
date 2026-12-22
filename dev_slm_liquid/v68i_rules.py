"""Decision rules frozen before the v6.8I continuations. No model or data access."""

from itertools import product

from .pass_report import require
from .v68i_train import ROWS, STREAMS

LATE = ("2208", "2304")
ALL = {"".join(bits) for bits in product("01", repeat=5)}
ESSENTIAL = {"read": 0, "question": 2, "recurrence": 3}


def passes(cell):
    return cell["groups"] >= 35 and cell["aligned"] >= 0.80 and cell["D"] > 0


def signature(cells, donor):
    """Either history may supply the three components. Do not recode the raw cells."""
    require(set(cells) == ALL and donor in ("0", "1"), "Incomplete factorial or unknown donor")
    recipient = "1" if donor == "0" else "0"

    def key(parts):
        return "".join(donor if i in parts else recipient for i in range(5))

    expected = {b for b in cells if all(b[i] == donor for i in ESSENTIAL.values())}
    extras = sorted(b for b in cells if b not in expected and cells[b]["groups"] >= 35)
    failed = sorted(b for b in expected if not passes(cells[b]))
    other_max = max(c["groups"] for b, c in cells.items() if b not in expected)
    return dict(
        sufficient=not failed,
        necessary=not extras,
        strict=not failed and not extras,
        failed=failed,
        extras=extras,
        other_max=other_max,
        transfer=key(ESSENTIAL.values()),
        reverse=key({1, 4}),
        omit={name: key(set(ESSENTIAL.values()) - {i}) for name, i in ESSENTIAL.items()},
    )


def contrast(outcomes, crosses):
    require(set(outcomes) == set(ROWS) and set(crosses) == set(LATE), "Incomplete primary pair")
    donors = [h for h in ROWS if outcomes[h]["presence"]]
    if len(donors) != 1:
        return dict(status="both pass" if donors else "neither passes")
    h = donors[0]
    i = ROWS.index(h)
    if max(outcomes[ROWS[1 - i]]["late"][-2:]) >= 35:
        return dict(status="intermediate counterpart", donor=h)
    ages = {t: signature(crosses[t]["cells"], str(i)) for t in LATE}
    return dict(
        status="informative",
        donor=h,
        ages=ages,
        **{k: all(row[k] for row in ages.values()) for k in ("sufficient", "necessary", "strict")},
    )


def decision(pairs):
    require(set(pairs) == set(map(str, STREAMS)), "Incomplete study")
    eligible = [r for r in pairs.values() if r["status"] == "informative"]
    n = len(eligible)
    needed = (3 * n + 3) // 4
    counts = {k: sum(r[k] for r in eligible) for k in ("sufficient", "necessary", "strict")}
    verdict = "inconclusive" if n < 3 else ("supported" if counts["strict"] >= needed else "not replicated")
    return dict(informative=n, required=needed if n >= 3 else None, **counts, verdict=verdict)


def onset(cells):
    """Reciprocal receiver tests under both fixed reads at the first observed crossing."""
    require(set(cells) == ALL, "Incomplete onset factorial")
    return reciprocal(cells)


def reciprocal(cells):
    """Use only the twelve required read/receiver combinations."""
    required = {b + k for b in "01" for k in ("0000", "1111", "0110", "1001", "0010", "1101")}
    require(required <= cells.keys(), "Incomplete receiver swaps")
    # D is archived to seven decimal places. Compare gains on this same grid.
    d = {k: round(v["D"] * 10**7) for k, v in cells.items()}
    gains = {b: d[b + "1111"] - d[b + "0000"] for b in "01"}
    result = dict(gains=[v / 10**7 for v in gains.values()], informative=min(gains.values()) >= 10**6)
    if not result["informative"]:
        return result
    for name, swap, restore, threshold in (("joint", "0110", "1001", 90), ("recurrence", "0010", "1101", 70)):
        recovery = [(d[b + swap] - d[b + "0000"]) / gains[b] for b in "01"]
        removal = [(d[b + "1111"] - d[b + restore]) / gains[b] for b in "01"]
        result[name] = dict(recovery=recovery, removal=removal, passed=min(recovery + removal) >= threshold / 100)
    return result
