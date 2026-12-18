"""Bounded, aggregate-only workbench data. No model, trace or checkpoint reader."""

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

from dev_slm.train.development import (
    ENDS,
    REVIEWS,
    SAVES,
    SCHEMA,
    SKILLS,
    SOURCES,
    Pilot,
    apply_review,
    atomic,
    digest,
    initial,
    phase,
    selected,
    ticket,
)

GROUPS = {
    "Language": "vocabulary_loss assisted_loss sequence_loss validation_targets relative_change_pct",
    "Reasoning and action": "inverse_rank inverse_time inverse_space links_2 links_3 binding_pair goal_pair invariance "
    "function direct_action conditional_transfer revaluation ambiguity",
    "External memory": "enabled attempted hit empty irrelevant support_decision support_ever supplied retrieved "
    "given_support retrieval_gap_pp generate token_copy span_copy revisions stale_reads calls search_ms",
    "Generalization": "lock bell wheel boatman worst_domain paired_lower paired_upper first frequent lexical nearest "
    "group operational_complete goal_complete free ranked "
    "expression_gap_pp appropriate_abstention false_abstention conflict invalid coverage "
    "attempted_accuracy dose_0 dose_1 dose_2 dose_4 dose_8 dose_16",
    "Training health": "lr depth_2 depth_3 depth_4 depth_5 depth_6 depth_7 depth_8 loss mtp midpoint jepa infonce "
    "gradient_norm branch_residual working_gate steering router_generate router_token router_span gpu_mib "
    "positions_s targets_s elapsed_s",
    "Data and recovery": "ntp_targets mtp2_targets mtp3_targets mtp4_targets "
    "duplicates rejected padding physical valid unique_sources latest_checkpoint replay_verified "
    "filter_pass drift",
    "Phase 5B": "compute_positions clipped positives dependent supported actual_practice repeats "
    "accumulated_compute eligible_token eligible_span " + " ".join("targets_" + s for s in SOURCES),
    "Observation counts": "events_mixed events_book events_irrelevant events_local events_missing name_actions",
    "Charged positions": " ".join("positions_" + s for s in SOURCES),
    "Phase 5C": "guided stretch contrast_batches actions_1 actions_2 actions_3",
    "Window counts": " ".join(SOURCES),
}
KEYS = set(" ".join(GROUPS.values()).split())
REASONS = {
    "maintenance",
    "advance_one_level",
    "prerequisite_practice",
    "below_threshold",
    "first_pass",
    "unreviewed",
    "provisional",
    "unknown",
    "baseline_required",
}
MODES = ("simulation", "frozen", "live")


def start(root, mode):
    if mode not in MODES:
        raise ValueError("Unknown run mode")
    atomic(root / "run_manifest.json", dict(schema=SCHEMA, mode=mode, model=Pilot().tier, config=Pilot().identity))


def _extend(previous, raw, artifacts):
    # The expected chain lives in the controller until the atomic checkpoint.
    h = hashlib.sha256(bytes.fromhex(previous))
    h.update(hashlib.sha256(raw).digest())
    for blob in artifacts:
        h.update(hashlib.sha256(blob).digest())
    return h.hexdigest()


def controller_digest(state):
    # Exclude only the chain itself and its cursor to avoid a circular hash.
    return digest({k: v for k, v in state.items() if k not in ("journal", "journal_cursor")})


HEADS = ("ntp_targets", "mtp2_targets", "mtp3_targets", "mtp4_targets")


def validate_reductions(scored, sources):
    """Commit batch reductions separately from the mutable cumulative state."""
    if set(sources) != set(SOURCES):
        raise ValueError("Incomplete source counts")
    values = [sources[k] for k in SOURCES]
    if (
        len(scored) != 4
        or any(type(v) is not int or not 0 <= v <= 32768 for v in [*scored, *values])
        or scored != sorted(scored, reverse=True)
        or not scored[0]
        or sum(values) != scored[0]
    ):
        raise ValueError("Invalid target reductions")
    return values


def ledger(counters, scored, sources):
    return dict(heads=scored, sources=validate_reductions(scored, sources), counters=digest(counters))


def _accumulate(totals, row):
    u = row["update"]
    m = row["metrics"]
    entry = row.get("ledger")
    if not entry:
        raise ValueError("Missing committed reductions")
    heads = entry["heads"]
    sources = dict(zip(SOURCES, entry["sources"], strict=True))
    validate_reductions(heads, sources)
    for key, delta in zip(HEADS, heads, strict=True):
        totals[key] += delta
    for key, delta in sources.items():
        totals["targets_" + key] += delta
    for key, value in totals.items():
        if key in ("best", "validation_targets", "monitor"):
            continue
        if u % 25 == 0 or u in SAVES or key in m:
            if type(m.get(key)) is not int or m[key] != value:
                raise ValueError("Cumulative telemetry drift")
    fields = {"vocabulary_loss", "validation_targets", "relative_change_pct", "monitor"}
    if u in SAVES:
        loss = number(m.get("vocabulary_loss"))
        if not loss or loss <= 0 or type(m.get("validation_targets")) is not int or m["validation_targets"] <= 0:
            raise ValueError("Missing or invalid validation loss")
        if totals.setdefault("validation_targets", m["validation_targets"]) != m["validation_targets"]:
            raise ValueError("Validation target count drift")
        if totals.setdefault("monitor", m.get("monitor")) != m.get("monitor"):
            raise ValueError("Validation population drift")
        best = min(loss, totals.get("best", loss))
        if number(m.get("relative_change_pct")) != 100 * (loss / best - 1):
            raise ValueError("Validation history drift")
        totals["best"] = best
    elif fields.intersection(m):
        raise ValueError("Unscheduled validation loss")


def require_monitor(metrics, expected):
    if (
        not expected
        or type(metrics.get("validation_targets")) is not int
        or metrics["validation_targets"] != expected["targets"]
        or metrics.get("monitor") != digest(expected)
    ):
        raise ValueError("Unverified validation population")


def commit(root, s, mode, metrics, *, battery=None, counters=None, reductions=None, monitor=None):
    """Exactly one append per committed cursor. Recovery truncates uncommitted tail first."""
    u = s["update"]
    if mode == "live" and (u in ENDS) != (battery is not None):
        raise ValueError("Missing or unexpected phase battery")
    if mode == "live" and (s.get("journal_cursor", 0) != u - 1 or metrics.get("physical", 32768) != 32768):
        raise ValueError("Telemetry cursor or position drift")
    event = dict(schema=SCHEMA, mode=mode, update=u, metrics=metrics, controller=controller_digest(s))
    if mode == "live":
        if counters is None or reductions is None or counters.get("update") != u:
            raise ValueError("Missing live counters")
        if u in SAVES and ("contract" in counters or monitor is not None):
            require_monitor(metrics, monitor)
        event["ledger"] = ledger(counters, *reductions)
    artifacts = []
    if u in REVIEWS:
        event["skills"] = {}
        for i in selected(u):
            k = s["skills"][i]
            h = k["history"][-1]
            event["skills"][SKILLS[i]] = dict(
                difficulty=k["difficulty"],
                passes=k["passes"],
                misses=k["misses"],
                reason=k["reason"],
                names=h["names"]["complete"],
                wording=h["wording"]["complete"],
                n=h["names"]["families"],
                nw=h["wording"]["families"],
                drop=h["retention_drop_pp"],
                low=(h["names"]["interval"] or [None])[0],
                high=(h["names"]["interval"] or [None, None])[1],
                **{f"d{j}": h["slices"].get(f"domain/{j}", {}).get("rate") for j in range(4)},
            )
        for name, data in [(f"{u}.json", event), (f"battery-{u}.json", battery)]:
            if data is not None:
                artifacts.append(json.dumps(data, indent=2, allow_nan=False).replace("\n", os.linesep).encode())
                atomic(root / "reviews" / name, data)
    raw = (json.dumps(event, allow_nan=False) + os.linesep).encode()
    expected = _extend(s.get("journal", ""), raw, artifacts)
    with (root / "events.jsonl").open("ab") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    s.update(journal=expected, journal_cursor=u)
    if u % 25 == 0 or u in REVIEWS or u == 31:
        atomic(root / "controller.json", s)


def _prefix(root, u):
    """Read only through the commit boundary. A torn later append is disposable."""
    path = root / "events.jsonl"
    rows = path.read_bytes().splitlines(keepends=True)[:u] if path.exists() else []
    if len(rows) != u:
        raise ValueError("Missing committed telemetry")
    return rows


def evidence(root, u):
    rows = _prefix(root, u)
    reviews = {}
    chain = ""
    totals = dict.fromkeys((*HEADS, *("targets_" + k for k in SOURCES)), 0)
    mode = None
    for i, line in enumerate(rows, 1):
        row = json.loads(line)
        if (
            row.get("update") != i
            or row.get("schema") != SCHEMA
            or row.get("mode") not in MODES
            or not line.endswith(b"\n")
        ):
            raise ValueError("Invalid committed event")
        if mode is not None and mode != row["mode"]:
            raise ValueError("Mixed telemetry modes")
        mode = row["mode"]
        if mode == "live":
            _accumulate(totals, row)
        if row.get("metrics", {}).get("physical", 32768) != 32768:
            raise ValueError("Charged position drift")
        artifacts = []
        names = [f"{i}.json"] if i in REVIEWS else []
        if row["mode"] == "live" and i in ENDS:
            names.append(f"battery-{i}.json")
        for name in names:
            path = root / "reviews" / name
            if not path.is_file() or path.is_symlink():
                raise ValueError("Missing committed review")
            raw = path.read_bytes()
            if name == names[0] and json.loads(raw) != row:
                raise ValueError("Review differs from telemetry")
            reviews[name] = hashlib.sha256(raw).hexdigest()
            artifacts.append(raw)
        chain = _extend(chain, line, artifacts)
    return dict(
        controller=row["controller"] if u else controller_digest(initial()),
        mode=mode,
        totals=totals if mode == "live" else None,
        counters=row["ledger"]["counters"] if mode == "live" else None,
        chain=chain,
        events=hashlib.sha256(b"".join(rows)).hexdigest(),
        reviews=reviews,
    )


def verify_evidence(root, u, proof):
    if not proof or proof != evidence(root, u):
        raise ValueError("Committed telemetry or review changed")


def rewind(root, u, proof=None):
    if proof is None:
        # Only a disposable simulated dashboard may rewind without a checkpoint.
        if json.loads((root / "run_manifest.json").read_bytes())["mode"] != "simulation":
            raise ValueError("Missing checkpoint proof")
        proof = evidence(root, u)
    verify_evidence(root, u, proof)
    rows = _prefix(root, u)
    if hashlib.sha256(b"".join(rows)).hexdigest() != proof["events"]:
        raise ValueError("Concurrent telemetry change")
    # Interrupted writes may have published a review before the atomic pointer.
    extra = [p for p in (root / "reviews").glob("*.json") if p.name not in proof["reviews"]]
    extra.extend(p for p in root.glob("phase-*.json") if int(p.stem.split("-")[1]) > u)
    if u < ENDS[-1] and (root / "final-ema.pt").exists():
        extra.append(root / "final-ema.pt")
    if extra:
        folder = root / "quarantine" / str(time.time_ns())
        folder.mkdir(parents=True)
        for path in extra:
            path.rename(folder / path.name)
    if (root / "events.jsonl").exists():
        atomic(root / "events.jsonl", b"".join(rows).decode().replace("\r\n", "\n"))


def fixture(root):
    start(root, "simulation")
    s = initial()
    for u in (100, 200, 300, 305, 400):
        s["update"] = u
        snap = f"fixture-{u}"
        results = {}
        for i in selected(u):
            n = 20 if i == 6 else 64
            wins = min(n, 45 + (u // 100) * 3 + i % 3)
            if i in (0, 1):
                wins = 52 if u <= 200 else 56
            results[SKILLS[i]] = dict(
                families=n,
                names=[wins, n],
                wording=[min(n, 45), n],
                baseline=[864, 1024],
                slices={f"domain/{j}": [min(n // 4, (wins + j) // 4), n // 4] for j in range(4)},
            )
        ret = {
            f"{i}/{b['difficulty']}": {"screen": [52, 64]} for i, k in enumerate(s["skills"]) for b in k["baselines"]
        }
        apply_review(s, dict(**ticket(s, snap), results=results, retention=ret), snap)
        metrics = {k: [(i * 3 + u // 50) % 63, 64] for i, k in enumerate(sorted(KEYS))}
        metrics.update(
            vocabulary_loss=9 - u / 400,
            assisted_loss=8 - u / 400,
            sequence_loss=7 - u / 400,
            validation_targets=16384,
            relative_change_pct=0,
            enabled=[32 * u // 4, 32 * u],
            hit=[u, 2 * u],
            stale_reads=0,
            padding=0,
            drift=0,
            rejected=2,
            duplicates=0,
            latest_checkpoint=u,
            filter_pass=1,
            replay_verified=1,
            lr=0.001,
            positions_s=4120,
            targets_s=3800,
            gpu_mib=1350,
            elapsed_s=8 * u,
            **{name: round(32 * u * q / 97664) for name, q in Pilot().sources.items()},
        )
        metrics.update(
            empty=[u, 2 * u],
            attempted=[u * 8, 32 * u],
            physical=u * 32768,
            valid=u * 32768,
            unique_sources=u * 7,
            loss=8 - u / 400,
            mtp=1.6,
            midpoint=7,
            jepa=0.5,
            infonce=0.2,
            generate=[40, 64],
            token_copy=[16, 64],
            span_copy=[8, 64],
            router_generate=0.625,
            router_token=0.25,
            router_span=0.125,
            gradient_norm=0.92,
            working_gate=0.15,
            steering=0.07,
            branch_residual=0.4,
            calls=3 * u,
            revisions=3,
            search_ms=1.5,
        )
        for gap, a, b in (("retrieval_gap_pp", "supplied", "retrieved"), ("expression_gap_pp", "ranked", "free")):
            metrics[gap] = 100 * (metrics[a][0] - metrics[b][0]) / 64
        metrics.update(ntp_targets=u * 31800, mtp2_targets=u * 31744, mtp3_targets=u * 31688, mtp4_targets=u * 31632)
        metrics["worst_domain"] = min(metrics[k] for k in ("lock", "bell", "wheel", "boatman"))
        for j in range(7):
            metrics[f"depth_{j + 2}"] = [(u + j) // 7, u]
        commit(root, s, "simulation", metrics)


def number(x):
    if x is not None and (type(x) not in (int, float) or not math.isfinite(x)):
        raise ValueError("Expected finite measurement")
    return x


def clean(event, mode):
    u = event["update"]
    if event["schema"] != SCHEMA or event["mode"] != mode or type(u) is not int or not 0 <= u <= 3052:
        raise ValueError("Wrong event header")
    metrics = {}
    for key, value in event["metrics"].items():
        if key in KEYS:
            if isinstance(value, list):
                a, b = value
                if not 0 <= number(a) <= number(b):
                    raise ValueError("Invalid denominator")
                metrics[key] = [a, b]
            else:
                metrics[key] = number(value)
    skills = {}
    for name, k in event.get("skills", {}).items():
        if name not in SKILLS or k["reason"] not in REASONS:
            raise ValueError("Invalid skill")
        fields = "difficulty passes misses names wording n nw drop low high d0 d1 d2 d3".split()
        skills[name] = dict(reason=k["reason"], **{key: number(k.get(key)) for key in fields})
    return dict(update=u, positions=u * 32768, metrics=metrics, skills=skills)


def contained(base, name):
    if not re.fullmatch("[a-zA-Z0-9_.-]{1,90}", name) or name.startswith("."):
        raise ValueError("Invalid run")
    path = (base / name).resolve()
    if path.parent != base.resolve() or path.name != name:
        raise ValueError("Outside run")
    return path


def dashboard(base: Path, name):
    root = contained(base, name)
    result = dict(
        schema=SCHEMA, groups=GROUPS, skills=SKILLS, planned=Pilot().sources, events=[], warnings=[], blockers=[]
    )

    def read(key):
        path = contained(root, key)
        if not path.exists():
            return {}
        if path.stat().st_size > 524288:
            raise ValueError("Snapshot too large")
        return json.loads(path.read_bytes())

    try:
        m = read("run_manifest.json")
        if not m:
            result["warnings"].append("No saved telemetry")
            return result
        if (
            m["schema"] != SCHEMA
            or m["mode"] not in MODES
            or m["model"] != Pilot().tier
            or m["config"] != Pilot().identity
        ):
            raise ValueError("Unexpected manifest")
        result.update(mode=m["mode"], config=m["config"], model=m["model"])
        for item in read("readiness.json").get("checks", []):
            if item["status"] != "pass" and re.fullmatch("[a-z_0-9]{1,44}", item["id"]):
                result["blockers"].append(item["id"])
        events = contained(root, "events.jsonl")
        if not events.exists():
            return result
        if time.time() - events.stat().st_mtime > 300:
            result["warnings"].append("Stale telemetry")
        if events.stat().st_size > 8 * 1024**2:
            raise ValueError("Oversize log")
        last = -1
        for line in events.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            try:
                row = clean(json.loads(line), m["mode"])
                if row["update"] <= last:
                    raise ValueError("Order")
                last = row["update"]
                if row["metrics"] or row["skills"]:
                    result["events"].append(row)
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                if "Damaged event" not in result["warnings"]:
                    result["warnings"].append("Damaged event")
        result.update(
            update=max(0, last), phase=phase(max(1, last)) + 1, next_review=next((u for u in REVIEWS if u > last), None)
        )
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        result["warnings"].append("Unreadable snapshot")
    return result


def score_metrics(report):
    """Allowlist scalar scorecard fields. Retain denominators even at zero accuracy."""
    metrics = {}

    def rates(section, mapping):
        for field, key in mapping.items():
            value = report[section].get(field)
            if value:
                n = value["n"]
                metrics[key] = [round(n * (value["rate"] or 0)), n]

    rates(
        "complete_sets",
        {k: k for k in ("inverse_time", "inverse_rank", "inverse_space", "links_2", "links_3", "function")},
    )
    rates("complete_sets", dict(primary="operational_complete", goal_use="goal_complete"))
    rates("both_correct", dict(binding="binding_pair", goal="goal_pair", order="invariance"))
    rates(
        "retrieval",
        dict(
            full_at_decision="support_decision",
            ever_found="support_ever",
            given_full_support="given_support",
            ranking="ranked",
        ),
    )
    rates(
        "uncertainty",
        dict(
            appropriate_abstention="appropriate_abstention",
            false_abstention="false_abstention",
            coverage="coverage",
            accuracy_when_attempted="attempted_accuracy",
            invalid="invalid",
        ),
    )
    rates("trial_accuracy", dict(primary="free", indeterminate="ambiguity"))
    rates(
        "variants",
        {
            "function/direct": "direct_action",
            "function/revalue_pair": "revaluation",
            "evidence/supplied": "supplied",
            "primary/original": "retrieved",
            "evidence/conflict": "conflict",
        },
    )
    metrics.update(
        paired_lower=report["paired_gap_ci95"][0],
        paired_upper=report["paired_gap_ci95"][1],
        retrieval_gap_pp=report["retrieval"].get("supplied_minus_normal_pp"),
        expression_gap_pp=report["retrieval"]["expression_gap_pp"],
    )
    worlds = report["worlds"]
    for k, v in report["domain_complete"].items():
        n = worlds // len(report["domain_complete"])
        metrics[k] = [round(v * n), n]
    metrics["worst_domain"] = min(metrics[k] for k in report["domain_complete"])
    for k, v in report["shortcut_complete"].items():
        metrics[k] = [round(worlds * v), worlds]
    if "transfer_given_direct" in report:
        direct = report["transfer_given_direct"]
        metrics["conditional_transfer"] = [round(direct["n"] * (direct["rate"] or 0)), direct["n"]]
    if "acquisition" in report:
        for dose in ("0", "1", "2", "4", "8", "16"):
            correct = sum(v["accuracy"][dose] for v in report["acquisition"].values()) * 2 * n
            metrics["dose_" + dose] = [round(correct), 2 * worlds]
    return metrics


class BranchMetrics:
    """Short-lived hooks for a single forward. Capture detached reductions before recomputation."""

    def __init__(self, model, prepared):
        self.model = model
        self.prepared = prepared
        self.handles = []
        self.residual = []
        self.steering = []
        self.router = []
        self.values = {}

    def __enter__(self):
        def branch(module, inputs, value):
            self.residual.append(value.detach().float().square().mean().sqrt())

        def steering(module, inputs, value):
            self.steering.append(value.detach().float().tanh().square().mean().sqrt())

        def route(module, inputs, value):
            self.router.append(value.detach().float())

        for module, fn in (
            (self.model.core.scn, branch),
            (self.model.core.read_update.out, steering),
            (self.model.pointer.router, route),
        ):
            self.handles.append(module.register_forward_hook(fn))
        return self.values

    def __exit__(self, kind, *exc):
        import torch

        for hook in self.handles:
            hook.remove()
        if kind:
            return
        self.values["working_gate"] = self.model.wm_refiner.tok_key_gate.detach().sigmoid().item()
        for key, values in (("branch_residual", self.residual), ("steering", self.steering)):
            if values:
                self.values[key] = torch.stack(values).mean().item()
        if not self.router:
            return
        logits = torch.cat(self.router, dim=1)
        memory = self.prepared.memory
        ids = memory.unique_ep_ids.flatten()[memory.chunk_tok_flat_idx]
        valid = memory.chunk_tok_valid & (ids >= 16) & (ids != 272)
        adjacent = (memory.origins[:, :, 1:] - memory.origins[:, :, :-1] == torch.tensor([0, 0, 1, 0])).all(-1)
        span = (valid[:, :, 1:] & valid[:, :, :-1] & adjacent).any(-1)
        token = valid.any(-1)
        allowed = torch.stack((torch.ones_like(token), token, span), -1).repeat_interleave(128, 1)
        scores = logits.masked_fill(~allowed.to(logits.device), -torch.inf).softmax(-1)
        mask = torch.from_numpy(self.prepared.batch.ntp_labels != -100).to(logits.device)
        for i, key in enumerate(("router_generate", "router_token", "router_span")):
            eligible = mask & allowed[..., i].to(mask.device)
            self.values[key + "_n"] = int(eligible.sum())
            if eligible.any():
                self.values[key] = float(scores[..., i][eligible].mean())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Write invented dashboard data only.")
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    path.mkdir(parents=True, exist_ok=False)
    fixture(path)
