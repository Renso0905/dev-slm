"""Run a frozen-book development battery or explicitly consume a precommitted confirmation plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.data.worlds import DOMAINS, VERSION, WorldGenerator
from dev_slm.eval.library_reader import LibraryReader
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.eval.transfer_metrics import SHORTCUTS, summarize
from dev_slm.eval.world_probes import UNKNOWN, Probe, goal_use, primary, probes
from dev_slm.memory.library import MemoryManager, Read, digest
from dev_slm.memory.store import extract_index_terms
from dev_slm.model.initialize import TIER
from dev_slm.tokenizer import DevelopmentalTokenizer

TOKENIZER = Path("shards/dev500m_v3_v8k/tokenizer.json")
INITIAL = Path("checkpoints/unified_2m/initial.pt")
TOKENIZER_SHA256 = "e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c"


def parse_action(value: str, options: tuple[str, ...]) -> str | None:
    """First line only. Do not reward a list, substring, explanation or empty output."""
    value = value.split("\n", 1)[0].strip().casefold().rstrip(".!?").strip()
    if value in (
        UNKNOWN,
        "insufficient information",
        "cannot determine",
        "not enough information",
        "need more information",
        "which one",
        "conflict",
    ):
        return UNKNOWN
    value = re.sub(r"^(?:use|insert|choose|press|pick) (?:the )?", "", value)
    return next((option for option in options if value == option.casefold()), None)


def shortcuts(p: Probe, read: Read) -> dict:
    """All baselines see only options, query and selected evidence. Score privately afterwards."""
    sets = [extract_index_terms(h.record.text, drop_stopwords=False) for h in read.hits]
    query = set(extract_index_terms(p.request.query))

    def scores(name):
        positions = [i for i, t in enumerate(sets) if name in t]
        return (
            0,
            sum(t.count(name) for t in sets),
            max((len(query.intersection(sets[i])) for i in positions), default=0),
            max(positions, default=-1),
            int(any(query.intersection(sets[i]) for i in positions)),
        )

    features = {s: scores(s) for s in p.options}
    return {key: max(p.options, key=lambda s: features[s][i]) == p.expected for i, key in enumerate(SHORTCUTS)}


def _select(manager: MemoryManager, p: Probe, calls: int) -> Read:
    request = p.request
    scope = request.book.scope
    manager.publish(scope, request.book.records)
    if p.condition == "supplied":
        # Include all competing records in original order. Never mark which ones are relevant.
        return manager.supplied(scope, [r.uid for r in request.book.records])
    return manager.read(scope, request.query, calls=calls)


def trial(reader, p: Probe, *, calls: int, rank: bool):
    """Use an independent catalog per trial so old editions and previous rankings cannot persist."""
    start = perf_counter()
    req = p.request
    with MemoryManager(reader.tokenizer) as manager:
        read = _select(manager, p, calls)
        build = perf_counter() - start
        size = (
            manager.db.execute("PRAGMA page_size").fetchone()[0] * manager.db.execute("PRAGMA page_count").fetchone()[0]
        )
        raw, routes = reader.respond(req.prompt, manager, read)
        action = parse_action(raw, p.options)
        elapsed = perf_counter() - start
        ranked = None
        if rank and p.expected != UNKNOWN:
            scores = reader.rank(req.prompt, manager, read, p.options)
            if not all(math.isfinite(value) for value in scores):
                raise ValueError("Nonfinite candidate score")
            ranked = p.options[scores.index(max(scores))] if scores.count(max(scores)) == 1 else None
        ids = read.visible
        # The planner retains all selected support across searches, never displacing earlier records.
        ever = ids.union(*(s["selected"] for s in read.searches))
        info = dict(
            family=p.family,
            variant=p.variant,
            expected=p.expected,
            action=action,
            correct=action == p.expected,
            answer_ids=len(reader.tokenizer.encode(p.expected)),
            rank_correct=(ranked == p.expected if rank and p.expected != UNKNOWN else None),
            support_at_decision=any(s <= ids for s in p.supports),
            support_ever=any(s <= ever for s in p.supports),
            shortcuts=shortcuts(p, read) if p.family in ("primary", "goal_use") else {},
            search_calls=len(read.searches),
            source_ids=sum(s["tokens"] for s in read.searches) or read.tokens,
            index_seconds=build,
            seconds=elapsed,
            index_bytes=size,
        )
        info["repeated_ids"] = info["source_ids"] - read.tokens
        trace = dict(
            raw=raw,
            ranked=ranked,
            queries=read.searches,
            stop=read.stop,
            visible=sorted(ids),
            routes=routes,
            needed=[sorted(s) for s in p.supports],
            edition=req.book.scope.edition,
            source_map={h.row: h.origins for h in read.hits},
        )
        return info, trace


def _fingerprint(model):
    return tensor_digest(model.state_dict())


def tensor_digest(tensors):
    state = hashlib.sha256()
    for name, tensor in tensors.items():
        state.update(name.encode())
        state.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return state.hexdigest()


def audit(tokenizer, seed, worlds=128):
    """Preflight on development inputs only. No checkpoint, oracle answers or generator feedback."""
    gen = WorldGenerator(seed)
    counts = dict.fromkeys(SHORTCUTS, 0)
    domains = {}
    complete = largest = paired = matched = 0
    for domain, spec in enumerate(DOMAINS["development"]):
        sides = [0, 0]
        for index in range(worlds):
            w = gen.world(domain, index)
            cases = list(primary(w))
            side = w.names.index(cases[0].expected)
            sides[side] += 1
            if [w.names.index(p.expected) for p in cases] != [side, 1 - side, 1 - side, side]:
                raise ValueError("Invalid intervention")
            results = []
            for p in cases:
                with MemoryManager(tokenizer) as manager:
                    read = _select(manager, p, 4)
                    size = sum(len(tokenizer.encode(r.text)) for r in p.request.book.records)
                    if size > 96 or read.tokens > 96:
                        raise ValueError("Primary book exceeds the evidence budget")
                    largest = max(largest, size)
                    complete += int(any(path <= read.visible for path in p.supports))
                    results.append(shortcuts(p, read))
            # Supplied evidence must not act as a query-dependent selector.
            checks = list(goal_use(w))
            for a, b in zip(checks[::2], checks[1::2], strict=True):
                matched += int(len(tokenizer.encode(a.request.prompt)) == len(tokenizer.encode(b.request.prompt)))
                views = []
                for p in (a, b):
                    with MemoryManager(tokenizer) as manager:
                        read = _select(manager, p, 4)
                        if (
                            read.searches
                            or read.visible != {r.uid for r in p.request.book.records}
                            or not any(path <= read.visible for path in p.supports)
                        ):
                            raise ValueError("Incomplete goal control")
                        packed = manager.pack(read)
                        mask = packed.chunk_tok_valid
                        ids = packed.unique_ep_ids.flatten()[packed.chunk_tok_flat_idx][mask].tolist()
                        origins = packed.origins[mask].tolist()
                        if ids != [x for h in read.hits for x in h.ids] or origins != [
                            [0, h.row, h.record.offset + j, h.record.version]
                            for h in read.hits
                            for j in range(len(h.ids))
                        ]:
                            raise ValueError("Packed evidence drift")
                        views.append((ids, origins, [h.origins for h in read.hits]))
                if (
                    views[0] != views[1]
                    or a.expected == b.expected
                    or a.request.query == b.request.query
                    or not a.supports[0].isdisjoint(b.supports[0])
                ):
                    raise ValueError("Unmatched goal switch")
                paired += 1
            for key in counts:
                counts[key] += int(all(result[key] for result in results))
        domains[spec.noun] = sides
    total = worlds * len(domains)
    return dict(
        worlds=total,
        decisions=total * 4,
        split="development",
        seed=seed,
        original_sides=domains,
        support_present=complete,
        fixed_goal_pairs=paired,
        length_matched_pairs=matched,
        largest_book_ids=largest,
        shortcut_complete=counts,
        shortcut_alarm=max(counts.values()) / total >= 0.2,
    )


def protocol():
    root = Path(__file__).resolve().parents[1]
    code = {
        str(path.relative_to(root).as_posix()): digest(path.read_bytes().replace(b"\r\n", b"\n"))
        for path in sorted(root.rglob("*.py"))
    }
    return dict(
        version=VERSION,
        metric_version="5i.1",
        primary="joint normal four and supplied eight, with separate operational rates",
        retention="fresh 1024 baseline, 64 screen, expand to 1024 above five percentage points",
        code=code,
        tokenizer_sha256=TOKENIZER_SHA256,
        seed_rule="sha256(canonical plan bytes + checkpoint sha256 hex), first 64 bits",
        worlds_per_domain=128,
        calls=4,
        loops=8,
        draws=10_000,
        emission_cap=16,
        domains=[d.noun for d in DOMAINS["confirmation"]],
    )


def reserve(plan_path: Path, checkpoint_hash: str, summary: dict):
    raw = plan_path.read_bytes()
    if json.loads(raw) != protocol():
        raise ValueError("Confirmation protocol or implementation has changed")
    if summary.get("status") != "completed" or summary.get("total_tokens_seen", 0) <= 0:
        raise ValueError("Confirmation requires a completed training checkpoint")
    canonical = json.dumps(protocol(), sort_keys=True, separators=(",", ":")).encode()
    seed = int(digest(canonical + checkpoint_hash.encode())[:16], 16)
    with plan_path.with_suffix(plan_path.suffix + ".used").open("x", encoding="utf8") as marker:
        json.dump(dict(plan=digest(raw), checkpoint=checkpoint_hash), marker)
    return seed


def evaluate(reader, generator, count, calls, diagnostics, rank, trace_path):
    rows = []
    with trace_path.open("x", encoding="utf8") as log:
        for domain, spec in enumerate(DOMAINS[generator.split]):
            for idx in range(count):
                for p in probes(generator, domain, idx, diagnostics=diagnostics):
                    row, details = trial(reader, p, calls=calls, rank=rank)
                    row.update(domain=spec.noun, world=idx)
                    log.write(json.dumps({**row, **details}) + "\n")
                    rows.append(row)
    return summarize(rows, seed=generator.seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["development", "plan", "confirm", "audit"])
    parser.add_argument("--out", type=Path, required=True, help="New run directory or new plan JSON for plan mode")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=INITIAL)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--worlds", type=int, default=1, help="Development worlds per domain")
    parser.add_argument("--calls", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--loops", type=int, choices=(4, 8, 12), default=8)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--free-only", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "plan":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            json.dump(protocol(), f, sort_keys=True, indent=2)
        print("Plan SHA-256", digest(args.out.read_bytes()))
        return
    if args.worlds < 1 or args.out.exists():
        parser.error("Use a positive world count and a new output directory")
    if digest(args.tokenizer.read_bytes()) != TOKENIZER_SHA256:
        parser.error("Expected the exact unified V8K tokenizer")
    if args.mode == "audit":
        report = audit(DevelopmentalTokenizer.load(args.tokenizer), args.seed, args.worlds)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as handle:
            json.dump(report, handle, indent=2)
        print(json.dumps(report))
        if report["shortcut_alarm"]:
            raise ValueError("Shortcut reached 20% complete sets. Review the generator.")
        return
    sealed = args.mode == "confirm"
    if sealed and (
        not args.plan
        or args.primary_only
        or args.free_only
        or (args.worlds, args.calls, args.loops, args.seed) != (1, 4, 8, 1701)
    ):
        parser.error("Confirmation requires --plan and the locked protocol without development overrides")
    tokenizer = DevelopmentalTokenizer.load(args.tokenizer)
    model, payload = load_checkpoint_model(args.checkpoint, device=args.device)
    model.requires_grad_(False)
    state = _fingerprint(model)
    summary = payload["summary"]
    tok_hash = digest(args.tokenizer.read_bytes())
    if (
        model.cfg.tier != TIER
        or tokenizer.vocab_size != 8192
        or tokenizer.token_to_id("\n") != 272
        or summary.get("tokenizer_sha256", tok_hash) != tok_hash
        or summary.get("state_sha256", state) != state
    ):
        raise ValueError("Unexpected model or tokenizer identity")
    reader = LibraryReader(model, tokenizer, loops=args.loops)
    ckpt_hash = digest(args.checkpoint.read_bytes())
    seed = reserve(args.plan, ckpt_hash, summary) if sealed else args.seed
    generator = WorldGenerator(seed, "confirmation" if sealed else "development")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.inference_mode():
        report = evaluate(
            reader,
            generator,
            128 if sealed else args.worlds,
            args.calls,
            not args.primary_only,
            not args.free_only,
            args.out / "trials.jsonl",
        )
    if state != _fingerprint(model):
        raise RuntimeError("Model state changed during evaluation")
    elapsed = perf_counter() - start
    report["protocol"] = dict(
        split=generator.split,
        version=VERSION,
        metric_version="5i.1",
        primary="joint normal four and supplied eight, with separate operational rates",
        retention="fresh 1024 baseline, 64 screen, expand to 1024 above five percentage points",
        seed=seed,
        checkpoint_sha256=ckpt_hash,
        tokenizer_sha256=tok_hash,
        state_sha256=state,
        training_positions=summary.get("total_tokens_seen"),
        loops=args.loops,
        call_budget=args.calls,
        device=args.device,
        frozen=True,
        implementation=digest(json.dumps(protocol(), sort_keys=True).encode()),
    )
    report["cost"].update(
        run_seconds=elapsed,
        gpu_hours=elapsed / 3600 if args.device == "cuda" else 0,
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
    )
    (args.out / "scorecard.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(
        json.dumps(
            dict(
                split=generator.split,
                worlds=report["worlds"],
                trials=report["cost"]["trials"],
                seconds=elapsed,
                macro_complete=report["macro_complete"],
                state_unchanged=True,
            )
        )
    )


if __name__ == "__main__":
    main()
