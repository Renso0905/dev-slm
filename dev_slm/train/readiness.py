"""Development preflight only. This module has no training or confirmation dispatch."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sqlite3
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.data.development_sources import TOKENIZER, Admission, Document, inventory, sha
from dev_slm.data.development_stream import collate, observation
from dev_slm.data.worlds import Book, WorldGenerator
from dev_slm.eval.development_review import cases, review
from dev_slm.eval.generalization import _fingerprint, audit, parse_action, trial
from dev_slm.eval.library_reader import LibraryReader
from dev_slm.eval.transfer_metrics import summarize
from dev_slm.eval.world_probes import controls, goal_use, primary
from dev_slm.tokenizer import CONTROL_TOKENS, DevelopmentalTokenizer
from dev_slm.train.development import (
    DEFAULT,
    MEM,
    POOL,
    REVIEWS,
    SCHEMA,
    SKILLS,
    SOURCES,
    Pilot,
    apply_review,
    atomic,
    initial,
    plan_update,
    selected,
    simulate,
    ticket,
)
from dev_slm.train.development_runtime import TENSORS, rehearse, resume, save, setup
from dev_slm.train.trainer import development_loss


def require(value, message):
    if not value:
        raise ValueError(message)


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError("Unsafe fixture accepted")


def examples(tok, layout="prefix_lm", size=8):
    windows = plan_update(initial())["windows"]
    return [
        observation(dict(w, layout=layout, memory=True, source="actions", skill=7, retrieval=0), tok, fixture=True)
        for w in windows[:size]
    ]


def gpu(tok, model, size):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
    # Only this detached, disposable replica gets gradients. No optimizer is constructed on it.
    disposable = copy.deepcopy(model).cuda().train()
    results = {}
    for layout in ("causal_ntp", "prefix_lm"):
        batch = collate(examples(tok, layout, size), tok)
        require(batch.stats["hits"] > 0, "Expected nonempty memory")
        disposable.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        loss, metrics = development_loss(disposable, batch, 8)
        forward = torch.cuda.max_memory_allocated()
        loss.backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        finite = all(torch.isfinite(p.grad).all().item() for p in disposable.parameters() if p.grad is not None)
        require(finite and any(p.grad is not None for p in disposable.parameters()), "Nonfinite or absent gradients")
        require(free - peak > 512 * 1024**2, "Less than 512 MiB of allocator headroom")
        results[layout] = dict(
            loss=metrics["loss"],
            forward=forward,
            backward=peak,
            headroom=free - peak,
            hits=metrics["hits"],
            finite=finite,
        )
    return dict(
        device=torch.cuda.get_device_name(),
        total=total,
        free_before=free,
        batch=size,
        context=1024,
        loops=8,
        precision="BF16 autocast / FP32 parameters",
        measurements=results,
    )


def controller_checks():
    outcomes = {}
    for case in ("high", "low", "alternating", "missing", "small"):
        s = initial()
        for j, u in enumerate(REVIEWS[:5]):
            s["update"] = u
            snap = f"fixture-{u}"
            high = case == "high" or case == "alternating" and j % 2 == 0
            n = 20 if case == "small" else 64
            results = {
                SKILLS[i]: dict(
                    families=n, names=[52 if high else 0, n], wording=[45 if high else 0, n], baseline=[864, 1024]
                )
                for i in selected(u)
            }
            ret = {
                f"{i}/{b['difficulty']}": {"screen": [52, 64]}
                for i, k in enumerate(s["skills"])
                for b in k["baselines"]
            }
            summary = dict(**ticket(s, snap), results={} if case == "missing" else results, retention=ret)
            apply_review(s, summary, snap)
            if j == 0:
                rejects(lambda: apply_review(s, summary, snap))
        outcomes[case] = [k["difficulty"] for k in s["skills"]]
        require(any(outcomes[case]) == (case == "high"), "Unexpected mastery transition")
    return outcomes


def source_checks(tok):
    def doc(text, name, split="train"):
        h = hashlib.sha256(text.encode()).hexdigest()
        return Document(
            "development-document-v1",
            "fixture",
            "english",
            "a" * 64,
            "b" * 64,
            h,
            TOKENIZER,
            name,
            name,
            name,
            name,
            split,
            0,
            len(tok.encode(text)),
            False,
        )

    def try_rows(texts, edit=None):
        docs = [doc(t, str(i), "validation" if i == 0 else "train") for i, t in enumerate(texts)]
        approved = {(m.dataset_sha256, m.document): (m.source, m.purpose, m.text_sha256, m.split) for m in docs}
        gate = Admission(tok, approved)
        if edit:
            docs[-1] = replace(docs[-1], **edit)
        for m, t in zip(docs, texts):
            gate.admit(m, t, tok.encode(t))
        return gate

    val = "A rainy day brought cool air to our home. " * 20
    train = "We walked past a quiet garden and stopped at the red gate. " * 32
    try_rows([val, train])
    for bad in (val, val + " End.", "The bunny is a hare.", "A fox is smaller than a wolf."):
        rejects(lambda: try_rows([val, bad]))
    for edit in (
        dict(split="development"),
        dict(family="0"),
        dict(seed_group="0"),
        dict(template="0"),
        dict(replay=True),
        dict(tokenizer_sha256="bad"),
        dict(usable=1),
        dict(dataset_sha256="bad"),
    ):
        rejects(lambda: try_rows([val, train], edit))
    # A deliberately crowded pair of replay rows must fail even with a valid source type.
    gate = try_rows([val, train])
    replay = replace(doc(train, "spacing"), replay=True, source="wpc_forward", purpose="replay")
    gate.rows["replay"] = [(replay, tuple(tok.encode(train) * 4), {"synthetic-chain"})] * 2
    gate.sample(dict(source="replay", cursor=0, id=1))
    rejects(lambda: gate.sample(dict(source="replay", cursor=1, id=2)))
    return dict(rejected=13, validation_first=True, chains=53, spacing=1536)


def symbol_bands(tok):
    gen = WorldGenerator(1701, "development")
    lengths = []
    for level in range(3):
        sizes = {len(tok.encode(next(cases(gen, 0, j, 0, level, tok)).expected)) for j in range(12)}
        require(sizes == set(range(1 + level * 4, 5 + level * 4)), "Name coverage mismatch")
        lengths.append(sorted(sizes))
    return lengths


@torch.inference_mode()
def cpu(tok, model):
    totals = []
    symbol_bands(tok)
    for layout in ("causal_ntp", "prefix_lm"):
        for enabled in (False, True):
            windows = plan_update(initial())["windows"]
            rows = [
                observation(
                    dict(w, layout=layout, memory=enabled, source=source, skill=pool[0] if pool else None, retrieval=0),
                    tok,
                    fixture=True,
                )
                for source, pool, w in zip(SOURCES, POOL, windows)
            ]
            built = collate(rows, tok)
            require(built.batch.input_ids.shape == (9, 1024) and built.stats["padding"] == 0, "Window shape")
            require(bool(built.memory) == enabled, "Missing evidence channel")
            _, metrics = development_loss(model, built, 2)
            totals.append(dict(metrics, layout=layout))
        rows = examples(tok, layout, 2)
        both = collate(rows, tok)

        def hidden(batch):
            b = batch.batch
            mask = torch.from_numpy(b.attention_allow_mask) if b.attention_allow_mask is not None else None
            return model.forward_hidden(
                torch.from_numpy(b.input_ids),
                attention_allow_mask=mask,
                num_loops=2,
                mem_batch=batch.memory,
                mem_query_len=b.prefix_len,
            )[0]

        out = hidden(both)
        for j, row in enumerate(rows):
            single = collate([row], tok)
            torch.testing.assert_close(hidden(single)[0], out[j], atol=3e-5, rtol=3e-5)
        row = rows[0]
        from dev_slm.memory.library import Record

        long = Record("long", "key", "episodic", "The kite lamp drum wagon log. " * 40, "doc")
        truncated = collate([replace(row, book=Book(row.book.scope, (long,)))], tok)
        require(truncated.memory is None, "Partial record exposed")
        changed = replace(
            row, book=Book(row.book.scope, tuple(replace(r, text=r.text + " Revised.") for r in row.book.records))
        )
        require(
            not torch.equal(collate([changed], tok).memory.unique_ep_ids, collate([row], tok).memory.unique_ep_ids),
            "Revision did not replace evidence",
        )
        altered = replace(row, ids=row.ids[:380] + tuple(reversed(row.ids[380:])))
        first = collate([row], tok)
        second = collate([altered], tok)
        torch.testing.assert_close(first.memory.origins[:, :3], second.memory.origins[:, :3])
        torch.testing.assert_close(hidden(first)[:, :384], hidden(second)[:, :384], atol=3e-5, rtol=3e-5)
        rejects(lambda: collate([replace(row, ids=(2,) + row.ids[1:])], tok))
        rejects(lambda: collate([replace(row, book=Book(replace(row.book.scope, session="private"), ()))], tok))
        empty = collate([replace(row, book=Book(row.book.scope, ()))], tok)
        require(empty.memory is None and empty.stats["empty"] > 0, "Empty read")
    return totals


@torch.inference_mode()
def frozen(tok, model, out):
    rows = []
    start = perf_counter()
    try:
        reader = LibraryReader(model.eval(), tok, loops=8)
        gen = WorldGenerator(1701)
        for domain in range(4):
            w = gen.world(domain, 0)
            for p in [*primary(w), *goal_use(w), *list(controls(w))[:5]]:
                r, _ = trial(reader, p, calls=4, rank=True)
                rows.append(dict(r, domain=w.domain.noun, world=0))
        report = summarize(rows, seed=1701, draws=10000)
        require(
            parse_action("nonsense", ("yes", "no")) is None and any(not r["support_at_decision"] for r in rows),
            "Invalid or missing-support check",
        )
        from dev_slm.train.telemetry import commit, score_metrics

        atomic(out / "frozen.json", report)
        commit(out, initial(), "frozen", score_metrics(report))
        costs = {}
        for depth in (4, 12):
            r, _ = trial(LibraryReader(model, tok, loops=depth), next(primary(gen.world(0, 0))), calls=4, rank=False)
            costs[str(depth)] = r["seconds"]
        s = initial()
        s["update"] = 100
        summary = review(model, tok, s, n=1)
        apply_review(s, summary, _fingerprint(model))
        require(s["skills"][0]["reason"] == "provisional", "Underpowered review")
        return dict(
            worlds=4,
            mode="development smoke",
            trials=len(rows),
            complete=report["macro_complete"],
            support=report["retrieval"]["full_at_decision"],
            seconds=perf_counter() - start,
            mean_trial_seconds=report["cost"]["mean_seconds"],
            cost_seconds=costs,
        )
    finally:
        model.core.unmerge_entry_lora()
        require(_fingerprint(model) == TENSORS, "Frozen model changed")


def catalog(root):
    path = root / "stores/reference_v8k.sqlite"
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        rows, unique = db.execute("select count(*),count(distinct hash) from spans where split='reference'").fetchone()
        manifests = [(k, json.loads(v)) for k, v in db.execute("select * from sources")]
        excluded = sum(m["audit"]["pinned"] for _, m in manifests)
        require((rows, unique, excluded) == (519540, 507274, 4748), "Unexpected catalog")
        for name, m in manifests:
            require(
                m["split"] == "reference"
                and m["tokenizer_sha256"] == TOKENIZER
                and sha(root / f"stores/{name}_store/episodic_store.json") == m["sha256"],
                "Reference identity",
            )
        return dict(indexed=rows, distinct=unique, excluded=excluded)
    finally:
        db.close()


def recovery(runtime):
    checks = rehearse()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save(root, initial(), runtime, {"config": Pilot().identity}, 1, {})
        rejects(lambda: resume(root, runtime, {}, 1))
        restored, _ = resume(root, runtime, {"config": Pilot().identity}, 1)
        require(restored == initial(), "Invalid zero cursor")
    return dict(checks, step_zero_round_trip=True)


def dashboard_check(out):
    import threading
    from urllib.error import HTTPError
    from urllib.request import urlopen

    from dev_slm.train.telemetry import dashboard, fixture
    from dev_slm.ui.server import WorkbenchRegistry, create_workbench_server

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        demo = root / "demo"
        require(not dashboard(root, "demo")["events"], "Missing run")
        fixture(demo)
        atomic(demo / "readiness.json", dict(checks=[dict(id="mock_failure", status="fail")]))
        path = demo / "events.jsonl"
        before = dashboard(root, "demo")
        require(
            before["events"][1]["skills"]["discrimination"]["reason"] == "prerequisite_practice",
            "Advanced without a mastered prerequisite",
        )
        require(before["events"][3]["skills"]["symbols"]["reason"] == "advance_one_level", "Missing promotion")
        require(before["events"][3]["skills"]["composition"]["reason"] == "provisional", "Missing sample warning")
        source = [json.loads(line) for line in path.read_bytes().splitlines()]
        for raw, public in zip(source, before["events"], strict=True):
            require(
                raw["metrics"] == public["metrics"]
                and raw["skills"] == public["skills"]
                and raw["update"] * 32768 == public["positions"],
                "Dashboard trend mismatch",
            )
        require(before["blockers"] == ["mock_failure"] and before["mode"] == "simulation", "Wrong fixture status")
        with path.open("ab") as f:
            f.write(b"bad\n{")
        import os

        os.utime(path, (1, 1))
        after = dashboard(root, "demo")
        require(after["events"] == before["events"] and len(after["warnings"]) == 2, "Invalid partial recovery")
        rejects(lambda: dashboard(root, ".."))
        server = create_workbench_server(WorkbenchRegistry(runs_dir=root), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/development/"
            with urlopen(url + "demo", timeout=5) as f:
                require(json.load(f) == after, "API mismatch")
            try:
                urlopen(url + "%2e%2e", timeout=5)
            except HTTPError as exc:
                require(exc.code == 400, "Unexpected error")
            else:
                raise ValueError("Traversal accepted")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
    return dict(updates=5, skills=13, partial=True, corrupt=True, stale=True, local=True)


def forecast(tok, measured):
    from dev_slm.eval.development_review import needs_baseline
    from dev_slm.eval.world_probes import probes
    from dev_slm.train.development import RETENTION_N, SCREEN_N

    gen = WorldGenerator(1701)
    sizes = [[len(list(cases(gen, 0, 0, i, d, tok))) for d in range(3)] for i in range(13)]
    lengths = [row[0] for row in sizes]
    trials = sum(128 * sum(lengths[i] for i in selected(u)) for u in REVIEWS)
    suite = list(probes(gen, 0, 0))
    phase_trials = 5 * 64 * len(suite)
    state = initial()
    fresh = baseline = retained = 0
    for u in REVIEWS:
        state["update"] = u
        results = {}
        retention = {}
        for i, k in enumerate(state["skills"]):
            for b in k["baselines"]:
                retained += 64 * sizes[i][b["difficulty"]]
                retention[f"{i}/{b['difficulty']}"] = {"screen": [64, 64]}
            if i in selected(u):
                n = 64 * sizes[i][k["difficulty"]]
                fresh += 2 * n
                if needs_baseline(state, i):
                    baseline += n * (RETENTION_N // SCREEN_N)
                results[SKILLS[i]] = dict(families=64, names=[64, 64], wording=[64, 64], baseline=[1024, 1024])
        apply_review(state, dict(**ticket(state, "fixture"), results=results, retention=retention), "fixture")
    return dict(
        skills=lengths,
        rotating_trials=trials,
        phase_diagnostics=phase_trials,
        all_diagnostics_per_skill=len(suite) * 64 * 13 * len(REVIEWS),
        phase_candidate_scores=5 * 64 * sum(len(p.options) for p in suite if p.expected != "unknown"),
        all_pass=dict(
            fresh=fresh,
            baseline=baseline,
            retention=retained,
            max_extra=retained * (RETENTION_N // SCREEN_N - 1),
            total=fresh + baseline + retained,
            cpu_hours=(fresh + baseline + retained + phase_trials) * measured / 3600,
        ),
        cpu_hours=(trials + phase_trials) * measured / 3600,
        trial_seconds=measured,
        assumptions="64 fresh families in two forms, 1024 for baseline, 64 for each unflagged retest. "
        "Initial and all-pass scenarios use one measured mean. "
        "Candidate ranking cost and ordinary validation may differ from this estimate.",
    )


def run(root, out, config, index=None, approval_sha256=None):
    from dev_slm.train.telemetry import start

    root = root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start(out, "frozen")
    checks = []

    def add(key, status, evidence):
        checks.append(dict(id=key, status=status, evidence=evidence))
        print(key, status, flush=True)

    def check(key, fn, available=True):
        if not available:
            add(key, "blocked", "Missing prerequisite")
            return
        try:
            result = fn()
            add(key, "pass", result)
            return result
        except FileNotFoundError as e:
            add(key, "blocked", str(e))
        except Exception as e:
            add(key, "fail", f"{type(e).__name__}: {e}")

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    def code():
        info = dict(
            branch=git("branch", "--show-current"),
            revision=git("rev-parse", "HEAD"),
            torch=str(torch.__version__),
            dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
        )
        require(
            info["branch"].startswith("task/") and not git("merge-base", "--is-ancestor", "aff78b4", "HEAD"),
            "Verify branch and prerequisite API manually",
        )
        return info

    check("code", code)
    check("config", lambda: Pilot.load(config).identity)

    def isolation():
        import ast
        import inspect

        from dev_slm.train import development

        modules = [inspect.getsource(development), Path(__file__).read_text(encoding="utf8")]
        for source in modules:
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    require(
                        name.split(".")[-1] not in {"advance", "step", "reserve", "protocol", "train_loop"},
                        "Forbidden preflight dispatch",
                    )
        return dict(entry_points=["plan", "readiness"], automatic_launch=False)

    check("isolation", isolation)
    tok_path = root / "shards/dev500m_v3_v8k/tokenizer.json"
    ck = root / "checkpoints/unified_2m/initial.pt"
    assets = [
        ck,
        tok_path,
        *sorted((root / "stores").glob("*v8k*/episodic_store.json")),
        *sorted((root / "stores").glob("*.sqlite")),
    ]

    def hashes():
        return {str(p.relative_to(root)): sha(p) for p in assets if p.is_file()}

    before = hashes()
    add("asset_hashes", "pass" if len(before) >= 5 else "blocked", before)
    check("reference", lambda: catalog(root))
    data = check("inventory", lambda: inventory(root))
    if data:
        for name, item in data.items():
            if item.get("tokenizer") != TOKENIZER or item.get("spacing", 0) < 1536:
                add("shard_identity", "blocked" if item.get("missing") else "fail", name)

    tok = None

    def tokenizer():
        nonlocal tok
        t = DevelopmentalTokenizer.load(tok_path)
        require(
            sha(tok_path) == TOKENIZER
            and t.vocab_size == 8192
            and t.token_to_id("\n") == 272
            and all(t.token_to_id(v) == i for i, v in enumerate(CONTROL_TOKENS)),
            "Tokenizer mismatch",
        )
        tok = t
        return dict(ids=t.vocab_size, registers=t.reg_ids, pad=t.pad_id, eos=t.eos_id, newline=272)

    check("tokenizer", tokenizer)
    check("source_rejection", lambda: source_checks(tok), tok)
    documents = None

    def proof():
        nonlocal documents
        from dev_slm.data.corpus import PackedCorpus
        from dev_slm.data.development_sources import reviewed_index
        from dev_slm.train.development import REVIEWS

        packed = (index / "manifest.json").is_file() and (index / "index/windows.jsonl").is_file()
        if packed:
            candidate = PackedCorpus(index, tok, approval_sha256=approval_sha256)
        else:
            candidate = reviewed_index(index, approval_sha256, tok)
        state = initial()
        for u in range(1, 3053):
            plan = plan_update(state)
            for w in plan["windows"]:
                if packed:
                    saved = candidate.slots[w["id"]]
                    require(all(saved[k] == v for k, v in w.items()), "Frozen curriculum address drift")
                elif w["source"] in ("english", "dialogue", "replay"):
                    candidate.sample(w)
            if u in REVIEWS:
                snap = f"proof-{u}"
                apply_review(state, dict(**ticket(state, snap), results={}, retention={}), snap)
        candidate.last.clear()
        documents = candidate
        if packed and not approval_sha256:
            add("candidate_index", "pass", dict(sha256=candidate.digest, windows=len(candidate.slots)))
            return None
        return candidate.identity()

    if index:
        if tok and (index / "index/windows.jsonl").is_file() and not approval_sha256:
            try:
                proof()
            except Exception as exc:
                documents = None
                add("provenance", "fail", f"{type(exc).__name__}: {exc}")
            else:
                add("provenance", "blocked", "Candidate inspected. Independent release review still pending.")
        else:
            check("provenance", proof, tok)
    else:
        add(
            "provenance",
            "blocked",
            "Mixed sources lack an approved document index, split proof and forward replay ledger.",
        )
    check("controller", controller_checks)

    def schedule():
        plan = simulate(out)
        require(plan["enabled"] == 52251 and plan["causal"] == 73248 and plan["memory"] == MEM, "Bad schedule")
        return {k: v for k, v in plan.items() if k != "milestones"}

    check("schedule", schedule)
    check("metadata_replay", rehearse)

    def integrated():
        from dev_slm.train.development_runtime import prepared_update

        details = {}
        for size in (4, 8):
            _, plan, batches = prepared_update(initial(), tok, None, size, fixture=True)
            require(len(batches) == 32 // size, "Microbatch drift")
            details[size] = dict(
                loops=plan["loops"],
                scored=[sum(b.stats["scored"][i] for b in batches) for i in range(4)],
                physical=sum(b.stats["physical"] for b in batches),
            )
        return details

    check("integration", integrated, tok)
    check("dashboard", lambda: dashboard_check(out))

    def generator():
        result = audit(tok, 1701, 128)
        require(
            not result["shortcut_alarm"]
            and result["support_present"] == result["fixed_goal_pairs"] == result["length_matched_pairs"] == 2048,
            "Generator quarantine",
        )
        return result

    generator_ok = check("generator", generator, tok)
    runtime = None

    def initialize():
        nonlocal runtime
        runtime = setup(ck)
        model, optimizer, ema, sched = runtime
        require(not optimizer.adamw.state and not optimizer.muon.state and not ema.shadow, "Unexpected history")
        return dict(
            tier=model.cfg.tier,
            named_sha256=_fingerprint(model),
            partition=optimizer.param_counts,
            inference=1968936,
            total=2083624,
            null_bias=model.null_mem_bias.item(),
            merged=False,
            steps=0,
            decay_at=sched.decay_start_step + 1,
        )

    check("identity", initialize)
    check("recovery", lambda: recovery(runtime), runtime)
    model = runtime[0] if runtime else None
    check("fixture_batches", lambda: cpu(tok, model), model and tok)

    def materialize():
        from dev_slm.train.development_runtime import prepared_update

        with torch.inference_mode():
            _, p, batches = prepared_update(initial(), tok, documents, 8)
            return [development_loss(model, b, p["loops"])[1] for b in batches]

    if documents:
        check("real_batches", materialize, model)
    else:
        add("real_batches", "blocked", "English, dialogue and WPC represented by explicit shape fixtures only.")
    for n in (8, 4):
        if torch.cuda.is_available():
            check(f"cuda_{n}", lambda: gpu(tok, model, n), model and tok)
        else:
            add(f"cuda_{n}", "unverified", "CUDA unavailable")
    diag = check("frozen", lambda: frozen(tok, model, out), model and generator_ok)
    check("forecast", lambda: forecast(tok, diag["mean_trial_seconds"]), diag)
    after = hashes()
    add(
        "unchanged",
        "pass"
        if before == after and model and _fingerprint(model) == TENSORS
        else "blocked"
        if not model and before == after
        else "fail",
        dict(files=after, named_sha256=_fingerprint(model) if model else None),
    )
    add("optimizer_capacity", "unverified", "No accumulated optimizer update or numerical trajectory replay.")
    add("authorization", "blocked", "Owner decision pending. No automatic launch.")
    software = [
        c
        for c in checks
        if c["id"] not in ("provenance", "real_batches", "authorization", "optimizer_capacity", "cuda_4", "cuda_8")
    ]

    def status(items):
        return next((x for x in ("fail", "blocked", "unverified") if any(i["status"] == x for i in items)), "pass")

    verdict = dict(
        software=status(software),
        real_data=status([c for c in checks if c["id"] in ("provenance", "real_batches")]),
        hardware=status([c for c in checks if c["id"].startswith("cuda")]),
        optimizer="unverified",
        authorization="blocked",
    )
    report = dict(schema=SCHEMA, mode="frozen", real_optimizer_steps=0, checks=checks, verdict=verdict)
    atomic(out / "readiness.json", report)
    lines = [
        "# Unified 2M readiness",
        "",
        "Zero project optimizer updates. No launch, sealed evaluation or benchmark.",
        "",
        *(f"- **{k}** {v}" for k, v in verdict.items()),
    ]
    for c in checks:
        lines += ["", f"## {c['id']} · {c['status']}", "", "```json", json.dumps(c["evidence"], indent=2), "```"]
    atomic(out / "readiness.md", "\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("."))
    parser.add_argument("--index", type=Path)
    parser.add_argument("--approval-sha256")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = run(args.assets, args.out, args.config, args.index, args.approval_sha256)
    print(report["verdict"])
    raise SystemExit(int(any(c["status"] == "fail" for c in report["checks"])))
