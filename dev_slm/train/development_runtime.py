"""State and recovery for the unified trajectory. No entry point or automatic launch."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint, tensor_digest
from dev_slm.train.development import (
    ENDS,
    REVIEWS,
    SAVES,
    Pilot,
    apply_review,
    atomic,
    digest,
    initial,
    phase,
    plan_update,
    restore,
    ticket,
)
from dev_slm.train.numerics import check_groups, check_progress, expected_slots, optimizer_slots
from dev_slm.train.numerics import validate as validate_numerics
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule
from dev_slm.train.trainer import build_model_from_tier

INITIAL = "218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883"
TENSORS = "ee126b3fb3e63504194f5da51b38b2b08ff06ba70b23728b70e6acd28850619b"


def setup(path, device="cpu"):
    from dataclasses import asdict

    if sha(path) != INITIAL:
        raise ValueError("Unexpected initial file SHA256")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    pilot = Pilot()
    model = build_model_from_tier("m3", pilot.tier)
    meta = ck["summary"]
    if (
        ck["tier"] != pilot.tier
        or ck["arch"] != "m3"
        or ck["model_cfg"] != asdict(model.cfg)
        or meta["initialization"] != "random"
        or meta["seed"] != 1701
        or meta["steps"] != 0
        or meta["total_tokens_seen"] != 0
        or meta["state_sha256"] != TENSORS
        or meta["tokenizer_sha256"] != TOKENIZER
    ):
        raise ValueError("Unexpected initialization metadata")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    if (
        _fingerprint(model) != TENSORS
        or model.null_mem_bias.item() != 2
        or not (model.exit_gate == 1).all()
        or model.loop_embedding.any()
        or model.pointer.router.bias.tolist() != [2, 0, 0]
        or model.core._merged_entry_weights is not None
        or sum(p.numel() for p in model.inference_parameters()) != 1968936
        or sum(p.numel() for p in model.parameters()) != 2083624
    ):
        raise ValueError("Unexpected named tensors, budget or initial gates")
    model.to(device).eval()
    partition = [id(p) for group in model.parameter_groups_for_optim() for p in group]
    if len(partition) != len(set(partition)) or set(partition) != {id(p) for p in model.parameters()}:
        raise ValueError("Invalid optimizer partition")
    schedule = WSDSchedule(pilot.updates, pilot.wsd[0], pilot.wsd[2], pilot.wsd[3])
    optim = HybridMuonAdamW(model, lr=pilot.lr, weight_decay=pilot.decay)
    ema = CooldownEMA(model, start_step=schedule.decay_start_step, decay=pilot.ema)
    return model, optim, ema, schedule


def random_states():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def check_snapshot(data):
    from dev_slm.train.development import SOURCES
    from dev_slm.train.telemetry import HEADS, require_monitor

    c = data["counters"]
    proof = data["evidence"]
    if data["manifest"].get("approval") or "contract" in c:
        if not data["manifest"].get("monitor"):
            raise ValueError("Missing validation identity")
        if data["cursor"]["update"] >= 31:
            require_monitor(proof.get("totals") or {}, data["manifest"]["monitor"])
    actual = tensor_digest(data["model"])
    if actual != data["model_hash"] or c.get("weights", actual) != actual:
        raise ValueError("Named tensor fingerprint drift")
    if data["manifest"].get("approval") and not {"weights", "contract", "revision", "update"} <= c.keys():
        raise ValueError("Incomplete live identity")
    if "contract" in c and (c.get("revision") != data["revision"] or c.get("weights") != actual):
        raise ValueError("Missing live identity")
    if not data["cursor"]["update"]:
        if ("weights" in c and actual != TENSORS) or set(c) - {"update", "weights", "revision", "contract"}:
            raise ValueError("Invalid initial counters")
        return
    if proof["mode"] != "live":
        if "contract" in c or "approval" in data["manifest"]:
            raise ValueError("Missing live journal")
        return
    totals = proof["totals"]
    if (
        digest(c) != proof["counters"]
        or c.get("weights") != actual
        or c.get("revision") != data["revision"]
        or c.get("update") != data["cursor"]["update"]
        or c.get("scored") != [totals[k] for k in HEADS]
        or c.get("by_source") != {k: totals["targets_" + k] for k in SOURCES}
        or ("best" in c) != ("best" in totals)
        or c.get("best") != totals.get("best")
    ):
        raise ValueError("Checkpoint differs from committed counters or validation history")


def save(root, state, runtime, manifest, revision, counters, *, authorized_stop=False):
    u = state["update"]
    if counters.get("update", u) != u:
        raise ValueError("Stale counters")
    if u not in SAVES and not authorized_stop:
        raise ValueError("Not a recovery boundary")
    model, optim, ema, _ = runtime
    from dev_slm.train.telemetry import controller_digest, evidence, verify_evidence

    cursor = restore(state)
    latest = root / "latest.json"
    previous = dict(update=0, slots={})
    if latest.exists():
        previous = json.loads(latest.read_bytes())
        if previous["update"] >= u:
            raise ValueError("Non-increasing checkpoint")
        verify_evidence(root, previous["update"], previous.get("evidence"))
    proof = evidence(root, u)
    if cursor.get("journal", "") != proof["chain"] or cursor.get("journal_cursor", 0) != u:
        raise ValueError("Uncommitted telemetry drift")
    if controller_digest(cursor) != proof["controller"]:
        raise ValueError("Controller differs from committed telemetry")
    validate_numerics(runtime, u)
    raw = optim.state_dict()
    check_groups(runtime, u, raw, live=proof["mode"] == "live")
    slots = optimizer_slots(raw)
    check_progress(previous["slots"], slots, u - previous["update"])
    if proof["mode"] == "live" and (
        slots != counters.get("slots") or proof["controller"] != counters.get("controller")
    ):
        raise ValueError("Uncommitted training state")
    data = dict(
        evidence=proof,
        cursor=cursor,
        next_update=u + 1,
        phase=phase(max(u, 1)) + 1,
        rng=random_states(),
        model=model.state_dict(),
        optimizer=raw,
        ema=ema.state_dict(),
        manifest=manifest,
        revision=revision,
        counters=counters,
        model_hash=_fingerprint(model),
    )
    check_snapshot(data)
    root.mkdir(parents=True, exist_ok=True)
    # An immutable object and a single atomic pointer keep the previous commit readable on interruption.
    tmp = root / "pending.tmp"
    with tmp.open("wb") as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    staged = torch.load(tmp, map_location="cpu", weights_only=False)
    if (
        staged["manifest"] != manifest
        or staged["evidence"] != proof
        or staged["model_hash"] != data["model_hash"]
        or staged["cursor"] != cursor
        or digest(staged["counters"]) != digest(counters)
    ):
        raise ValueError("Staged checkpoint drift")
    check_snapshot(staged)
    checksum = sha(tmp)
    target = root / (checksum + ".pt")
    tmp.replace(target)
    pointer = dict(update=u, sha256=checksum, evidence=proof, slots=slots)
    if u in (0, *ENDS):
        atomic(root / f"phase-{u}.json", pointer)
    if u == 3052:
        if not ema.shadow:
            raise ValueError("No final EMA")
        torch.save(ema.state_dict(), tmp)
        tmp.replace(root / "final-ema.pt")
    atomic(root / "latest.json", pointer)


def resume(root, runtime, manifest, revision):
    pointer = json.loads((root / "latest.json").read_text())
    if len(pointer["sha256"]) != 64 or set(pointer["sha256"]) - set("0123456789abcdef"):
        raise ValueError("Invalid checkpoint address")
    path = root / (pointer["sha256"] + ".pt")
    if path.resolve().parent != root.resolve():
        raise ValueError("Foreign checkpoint")
    if sha(path) != pointer["sha256"]:
        raise ValueError("Corrupt recovery object")
    # Trusted local checkpoints only. Python and NumPy generator states require pickle.
    data = torch.load(path, map_location="cpu", weights_only=False)
    state = restore(data["cursor"])
    if (
        data["counters"].get("update", state["update"]) != state["update"]
        or manifest != data["manifest"]
        or revision != data["revision"]
        or state["update"] != pointer["update"]
        or data["next_update"] != state["update"] + 1
    ):
        raise ValueError("Recovery identity mismatch")
    from dev_slm.train.telemetry import controller_digest, rewind, verify_evidence

    if data.get("evidence") != pointer.get("evidence"):
        raise ValueError("Recovery proof mismatch")
    verify_evidence(root, state["update"], data.get("evidence"))
    if state.get("journal", "") != data["evidence"]["chain"] or state.get("journal_cursor", 0) != state["update"]:
        raise ValueError("Checkpoint journal drift")
    model, optim, ema, _ = runtime
    if controller_digest(state) != data["evidence"]["controller"]:
        raise ValueError("Recovered controller differs from committed telemetry")
    validate_numerics(runtime, state["update"], data)
    check_groups(runtime, state["update"], data["optimizer"], live=data["evidence"]["mode"] == "live")
    if data["evidence"]["mode"] == "live" and (
        pointer.get("slots") != data["counters"].get("slots")
        or data["evidence"]["controller"] != data["counters"].get("controller")
    ):
        raise ValueError("Uncommitted recovery state")
    if optimizer_slots(data["optimizer"]) != pointer.get("slots"):
        raise ValueError("Optimizer history differs from committed pointer")
    check_snapshot(data)
    model.core.unmerge_entry_lora()
    model.load_state_dict(data["model"])
    if _fingerprint(model) != data["model_hash"]:
        raise ValueError("Corrupt recovered tensors")
    optim.load_state_dict(data["optimizer"])
    optim.zero_grad()
    ema.load_state_dict(data["ema"], device=next(model.parameters()).device)
    r = data["rng"]
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    if r["cuda"]:
        torch.cuda.set_rng_state_all(r["cuda"])
    rewind(root, state["update"], data["evidence"])
    atomic(root / "controller.json", state)
    return state, data["counters"]


def dry_advance(state):
    p = plan_update(state)
    if p["update"] in REVIEWS:
        snapshot = digest(p)
        apply_review(state, dict(**ticket(state, snapshot), results={}, retention={}), snapshot)
    return digest([p, state["used"], state["deficits"], state["reviews"], state["memory"], state["buckets"]])


def rehearse():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        state = initial()
        trace = []
        for u in range(1, 406):
            trace.append(dry_advance(state))
            if u in (47, 99, 304, 305):
                atomic(root / f"{u}.json", dict(state=state, checksum=digest(state)))
        checks = {}
        for u in (47, 99, 304, 305):
            path = root / f"{u}.json"
            path.with_suffix(".json.tmp").write_text('{"unfinished":')
            record = json.loads(path.read_text())
            if digest(record["state"]) != record["checksum"]:
                raise ValueError("Damaged cursor")
            speculative = restore(record["state"])
            dry_advance(speculative)
            replay = restore(record["state"])
            if [dry_advance(replay) for _ in range(100)] != trace[u : u + 100]:
                raise ValueError("Non-deterministic restart")
            checks[str(u)] = 100
        try:
            restore(dict(record["state"], config="changed"))
        except ValueError:
            return dict(
                next_updates=checks, interrupted_write=True, hash_rejected=True, trained_equivalence="unverified"
            )
        raise ValueError("Accepted configuration drift")


@torch.inference_mode()
def ordinary(model, tok, documents):
    """Fixed held-out causal baseline with neither retrieval nor auxiliary heads."""
    from dev_slm.data.development_stream import Observation, collate
    from dev_slm.data.validation import Population
    from dev_slm.data.worlds import Book
    from dev_slm.memory.library import Scope

    observed = Population(tok)
    total = 0.0
    scored = 0
    was_training = model.training
    device = next(model.parameters()).device
    try:
        model.eval()
        for m, ids, _ in documents.validation:
            if m.split != "validation" or m.replay:
                raise ValueError("Contaminated validation set")
            row = Observation(Book(Scope(m.document, "train"), ()), ids[:1020], "english", "causal_ntp", False)
            batch = collate([row], tok).batch
            observed.observe(m.document, ids, batch)
            x = torch.from_numpy(batch.input_ids).to(device)
            y = torch.from_numpy(batch.ntp_labels).to(device)
            logits = model.forward_logits(x, num_loops=8)[0]
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="sum")
            if not torch.isfinite(loss):
                raise FloatingPointError("Validation loss nonfinite")
            total += loss.item()
            scored += int((y != -100).sum())
        if not scored or observed.result() != documents.monitor or observed.targets != scored:
            raise ValueError("Validation population drift")
        return total / scored, scored
    finally:
        model.core.unmerge_entry_lora()
        model.train(was_training)


def prepared_update(state, tok, documents, size, *, fixture=False):
    """Tentative sampler. No CUDA or speculative workers cross the commit fence."""
    from dev_slm.data.development_stream import microbatches

    tentative = restore(state)
    plan = plan_update(tentative)
    batches = list(microbatches(plan, tok, documents, size=size, fixture=fixture))
    if (
        sum(b.stats["physical"] for b in batches) != 32768
        or sum(b.stats["enabled"] for b in batches) != sum(w["memory"] for w in plan["windows"])
        or sum((b.batch.mode == "prefix_lm") * len(b.batch.input_ids) for b in batches) != 8
    ):
        raise ValueError("Materialization drift")
    return tentative, plan, batches


def advance(runtime, state, tok, documents, root, manifest, revision, counters, *, authorization, size=8):
    """One future update only. No CLI, automatic authorization, retries or continuation."""
    from time import perf_counter

    from dev_slm.eval.development_review import review
    from dev_slm.train.development import SOURCES
    from dev_slm.train.telemetry import commit, controller_digest
    from dev_slm.train.trainer import development_loss

    if authorization != f"authorize:{Pilot().identity}:{digest(manifest)}:{state['update'] + 1}":
        raise PermissionError("Separate owner authorization required")
    if (root / "failure.json").exists():
        raise RuntimeError("Stopped. Inspect failure and restore the last committed boundary.")
    model, optim, ema, schedule = runtime
    try:
        if (
            not manifest
            or (state["update"] and controller_digest(state) != counters.get("controller"))
            or documents.identity() != manifest
            or revision != counters["revision"]
            or counters["update"] != state["update"]
            or counters["weights"] != _fingerprint(model)
            or not state["update"]
            and counters["weights"] != TENSORS
        ):
            raise ValueError("Identity or revision drift")
        start = perf_counter()
        documents.last = dict(counters.get("spacing", {}))
        new, plan, batches = prepared_update(state, tok, documents, size)
        if any(
            b.stats["fixture"] or b.stats["duplicates"] or b.stats.get("dependent", 0) != b.stats.get("supported", 0)
            for b in batches
        ):
            raise ValueError("Unapproved batch")
        u = new["update"]
        step = u - 1
        mult = schedule.lr_multiplier(step)
        model.core.unmerge_entry_lora()
        model.train()
        optim.zero_grad()
        optim.set_lr_multiplier(mult)
        check_groups(runtime, u, optim.state_dict(), live=True)
        prior_slots = optimizer_slots(optim.state_dict())
        if prior_slots != counters.get("slots", {}):
            raise ValueError("Live optimizer history drift")
        metrics = []
        for batch in batches:
            loss, stats = development_loss(model, batch, plan["loops"])
            (loss / len(batches)).backward()
            metrics.append(stats)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), Pilot().clip, error_if_nonfinite=True)
        expected = expected_slots(optim, prior_slots)
        optim.step()
        model.clamp_null_mem_bias()
        ema.update(model, step=step)
        optim.zero_grad()
        validate_numerics(runtime, u)
        weights = _fingerprint(model)
        elapsed = perf_counter() - start
        slots = optimizer_slots(optim.state_dict())
        if slots != expected:
            raise ValueError("Optimizer steps differ from active gradients")
        counts = dict(counters, update=u, weights=weights, spacing=documents.last.copy(), slots=slots)
        totals = {
            k: sum(m[k] for m in metrics)
            for k in ("padding", "physical", "valid", "unique_sources", "duplicates", "calls")
        }
        scores = [sum(m["scored"][j] for m in metrics) for j in range(4)]
        counts["scored"] = [a + b for a, b in zip(counters.get("scored", [0] * 4), scores)]
        for key in (
            "compute_positions",
            "positives",
            "dependent",
            "supported",
            "repeats",
            "name_actions",
            "events_mixed",
            "events_book",
            "events_irrelevant",
            "events_local",
            "events_missing",
        ):
            totals[key] = sum(m.get(key, 0) for m in metrics)
            counts[key] = counters.get(key, 0) + totals[key]
        counts["contrast_batches"] = counters.get("contrast_batches", 0) + sum(m["positives"] > 0 for m in metrics)
        for depth in (1, 2, 3):
            name = f"actions_{depth}"
            counts[name] = counters.get(name, 0) + sum(
                w["memory"] and w["skill"] in (7, 8) and w["links"] == depth and w["retrieval"] % 17 != 0
                for w in plan["windows"]
            )
        sources = {key: sum(m["by_source"].get(key, 0) for m in metrics) for key in SOURCES}
        counts["by_source"] = {k: counters.get("by_source", {}).get(k, 0) + v for k, v in sources.items()}
        counts["by_channel"] = {k: v for k, v in counts.items() if k.startswith("events_")}
        counts["clipped"] = counters.get("clipped", 0) + int(norm.item() > Pilot().clip)
        details = {}
        if plan["metrics"] or plan["save"]:
            details = dict(
                **totals,
                clipped=[counts["clipped"], u],
                accumulated_compute=counts["compute_positions"],
                actual_practice=new["delivered"].get("prerequisite", 0),
                guided=new["delivered"].get("guided", 0),
                stretch=new["delivered"].get("stretch", 0),
                contrast_batches=[counts["contrast_batches"], u * len(batches)],
                **{f"actions_{i}": counts[f"actions_{i}"] for i in (1, 2, 3)},
                **{"targets_" + k: v for k, v in counts["by_source"].items()},
                **{"positions_" + k: v * 1024 for k, v in zip(SOURCES, new["used"], strict=True)},
                **dict(zip(("ntp_targets", "mtp2_targets", "mtp3_targets", "mtp4_targets"), counts["scored"])),
                **dict(zip(SOURCES, new["used"])),
                lr=Pilot().lr * mult,
                gradient_norm=norm.item(),
                positions_s=32768 / elapsed,
                targets_s=scores[0] / elapsed,
                elapsed_s=elapsed,
                **{f"depth_{k}": v for k, v in new["depths"].items()},
            )
            for key, field in (("enabled", "enabled"), ("attempted", "attempted_windows"), ("hit", "nonempty_windows")):
                details[key] = [sum(m[field] for m in metrics), 32]
            details["empty"] = [sum(m["empty"] for m in metrics), sum(m["attempts"] for m in metrics)]
            for key, field in (
                *(
                    (name, name)
                    for name in (
                        "loss",
                        "sequence_loss",
                        "mtp",
                        "branch_residual",
                        "working_gate",
                        "steering",
                        "router_generate",
                        "router_token",
                        "router_span",
                    )
                ),
                ("midpoint", "deep_sup_loss"),
                ("jepa", "jepa_loss"),
                ("infonce", "infonce_loss"),
            ):
                values = [m[field] for m in metrics if field in m]
                if values:
                    denominators = [m.get(field + "_n", 1) for m in metrics if field in m]
                    details[key] = sum(x * n for x, n in zip(values, denominators, strict=True)) / sum(denominators)
                    if field in ("router_span", "router_token"):
                        details["eligible_" + field[7:]] = sum(denominators)
            if next(model.parameters()).is_cuda:
                details["gpu_mib"] = torch.cuda.max_memory_allocated() / 2**20
        if u in REVIEWS:
            summary = review(model, tok, new)
            apply_review(new, summary, weights)
        counts["controller"] = controller_digest(new)
        if plan["save"]:
            val, n = ordinary(model, tok, documents)
            if n != manifest["monitor"]["targets"] or documents.monitor != manifest["monitor"]:
                raise ValueError("Validation population drift")
            best = min(val, counters.get("best", val))
            counts["best"] = best
            details.update(
                vocabulary_loss=val,
                validation_targets=n,
                monitor=digest(documents.monitor),
                relative_change_pct=100 * (val / best - 1),
                latest_checkpoint=u,
            )
        if u in ENDS:
            from dev_slm.eval.development_review import battery
            from dev_slm.train.telemetry import score_metrics

            report = battery(model, tok, plan["review_seed"])
            details.update(score_metrics(report))
        commit(
            root,
            new,
            "live",
            details,
            battery=report if u in ENDS else None,
            counters=counts,
            reductions=(scores, sources),
            monitor=manifest["monitor"],
        )
        if plan["save"]:
            save(root, new, runtime, manifest, revision, counts)
        return new, counts
    except Exception as exc:
        atomic(root / "failure.json", dict(update=state["update"] + 1, reason=type(exc).__name__, check=str(exc)[:120]))
        raise
