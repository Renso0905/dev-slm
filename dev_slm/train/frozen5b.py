"""Frozen real-input diagnostics. No optimizer dispatch, approval or confirmation interfaces."""

import argparse
import hashlib
import random
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dev_slm.architecture import build_reader
from dev_slm.data.corpus import PackedCorpus, sha
from dev_slm.data.development_stream import collate
from dev_slm.eval.generalization import _fingerprint
from dev_slm.eval.library_reader import LibraryReader
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import atomic, digest, initial
from dev_slm.train.pilot import environment, export_ema
from dev_slm.train.trainer import development_loss


def fingerprint(state, tok, corpus, size):
    cursor, plan, batches = rt.prepared_update(state, tok, corpus, size)
    h = hashlib.sha256(digest([cursor, plan]).encode())
    for batch in batches:
        h.update(digest([batch.origins, batch.stats["scored"]]).encode())
        for segment in (batch.batch, *batch.segments):
            for x in (segment.input_ids, segment.ntp_labels, segment.mtp_labels, segment.attention_allow_mask):
                if x is not None:
                    h.update(x.tobytes())
        if batch.memory:
            for x in vars(batch.memory).values():
                if torch.is_tensor(x):
                    h.update(x.numpy().tobytes())
    return h.hexdigest()


def restart(runtime, tok, corpus):
    meta = dict(release=corpus.digest)

    def draws():
        return random.random(), np.random.rand(), torch.rand(1).item(), torch.rand(1, device="cuda").item()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rt.save(root, initial(), runtime, meta, "fixture", dict(update=0))
        expected = draws()
        before = [fingerprint(initial(), tok, corpus, b) for b in (4, 8)]
        state, _ = rt.resume(root, runtime, meta, "fixture")
        if expected != draws() or before != [fingerprint(state, tok, corpus, b) for b in (4, 8)]:
            raise ValueError("Changed recovery materialization")
        return before


def reader_fixture(ck, tok, corpus):
    model, _, ema, _ = rt.setup(ck)
    model.core.unmerge_entry_lora()
    ema.update(model, step=2442)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "export.pt"
        summary = export_ema(
            path, model, ema, initial(), dict(release=corpus.digest), sha(corpus.root / "audit/confirmation-final.json")
        )
        restored, payload = load_checkpoint_model(path)
        if payload["summary"] != summary or _fingerprint(restored) != rt.TENSORS or summary["status"] != "fixture":
            raise ValueError("Invalid EMA round trip")

    def behavior(net):
        reader = build_reader(net, tok, eval_loops=8, use_cuda_graph=False)

        def free():
            return (
                reader.score_continuations("The lamp", [" red", " blue"]),
                reader.generate("The lamp", max_new_tokens=4),
                list(reader.copy_trace),
            )

        results = [free()]
        ids = tok.encode("lamp red blue")
        with reader.visible_passage(ids, [True] * len(ids)):
            results.append(free())
        with MemoryManager(tok) as m:
            scope = Scope("fixture", "train")
            m.publish(scope, [Record("local", str(i), "semantic", "lamp blue red.", "page") for i in range(2)])
            read = m.read(scope, "lamp")
            if len(read.hits) != 1 or len(read.hits[0].origins) != 2:
                raise ValueError("Missing duplicate")
            r = LibraryReader(net, tok, loops=8)
            results.append((r.rank("lamp", m, read, ["red", "blue"]), r.respond("lamp", m, read, max_ids=4)))
        return results

    if behavior(model) != behavior(restored):
        raise ValueError("Changed response or copy action")
    return summary


def isolation(model, rows, tok):
    p = collate(rows, tok)
    tail = rows[-1].segments
    edit = replace(rows[-1], segments=(tuple(reversed(tail[0])), *tail[1:]))
    if edit == rows[-1]:
        raise ValueError("No intervention")
    q = collate([*rows[:-1], edit], tok)
    if p.origins != q.origins:
        raise ValueError("Pointer contamination")
    if p.memory:
        torch.testing.assert_close(p.memory.origins, q.memory.origins)

    def logits(x):
        z = torch.from_numpy(x.input_ids).to("cuda")
        mask = None if x.attention_allow_mask is None else torch.from_numpy(x.attention_allow_mask).to("cuda")
        return model.forward_logits(z, num_loops=4, attention_allow_mask=mask)[0]

    affected = 0
    for x, y in zip((p.batch, *p.segments), (q.batch, *q.segments), strict=True):
        keep = np.all(x.input_ids == y.input_ids, axis=1)
        affected += int((~keep).sum())
        if keep.any():
            for key in ("ntp_labels", "mtp_labels"):
                np.testing.assert_array_equal(getattr(x, key)[keep], getattr(y, key)[keep])
            np.testing.assert_array_equal(x.attention_allow_mask, y.attention_allow_mask)
            torch.testing.assert_close(logits(x)[keep], logits(y)[keep], atol=0, rtol=0)
    if affected != 1:
        raise ValueError("Wrong segment")
    return len(p.segments)


def contrast(model, corpus, tok):
    """Measure the actual marginal change using the same frozen tensors and public inputs."""
    from dev_slm.train.development import ENDS, Pilot

    reports = []
    for phase, (lo, hi) in enumerate(zip([0, *ENDS[:-1]], ENDS, strict=True), 1):
        for width in (4, 8):
            found = 0
            for start in range(32 * lo + 1, 32 * hi + 1, width):
                slots = [corpus.slots[i] for i in range(start, start + width)]
                if not any(w["layout"] == "prefix_lm" and w["source"] == "naming" and w["memory"] for w in slots):
                    continue
                p = collate([corpus.observe(w, tok) for w in slots], tok)
                if not p.stats["positives"]:
                    continue
                without = replace(p, memory=replace(p.memory, target_pos_ep_idx=None), stats=dict(p.stats, positives=0))
                active, metrics = development_loss(model, p, 8)
                control, baseline = development_loss(model, without, 8)
                main = int((p.batch.ntp_labels != -100).sum())
                scale = main / p.stats["scored"][0]
                raw = metrics["infonce_loss"]
                delta = float(active - control)
                expected = scale * Pilot().losses["infonce"] * raw
                if (
                    "infonce_loss" in baseline
                    or not 0 < delta
                    or abs(delta - expected) > 1e-4
                    or abs(metrics["sequence_loss"] - baseline["sequence_loss"]) > 1e-5
                ):
                    raise ValueError("Contrastive contribution mismatch")
                reports.append(
                    dict(
                        phase=phase,
                        width=width,
                        start=start,
                        positives=p.stats["positives"],
                        head1=main,
                        total=p.stats["scored"][0],
                        raw=raw,
                        delta=delta,
                        expected=expected,
                        weighted_share=delta / active.item(),
                    )
                )
                found += 1
                if found == 2:
                    break
            if found != 2:
                raise ValueError("Missing phase coverage")
    return reports


def run(index, assets, out):
    tok = DevelopmentalTokenizer.load(index / "index/tokenizer.json")
    corpus = PackedCorpus(index, tok)
    ck = assets / "checkpoints/unified_2m/initial.pt"
    runtime = rt.setup(ck, "cuda")
    model = runtime[0]
    model.core.unmerge_entry_lora()
    result = dict(manifest=corpus.digest, environment=environment(), updates=0, rows=[], isolated={})
    result["restart"] = restart(runtime, tok, corpus)
    result["reader"] = reader_fixture(ck, tok, corpus)
    print("recovery and EMA ok", flush=True)
    with torch.inference_mode():
        result["contrast"] = contrast(model, corpus, tok)
        print("contrastive pairs", len(result["contrast"]), flush=True)
        for layout in ("causal_ntp", "prefix_lm"):
            chosen = {}
            for i, w in corpus.slots.items():
                if w["layout"] != layout:
                    continue
                kind = "practical" if i in corpus.conversations else w["source"]
                if kind not in chosen:
                    chosen[kind] = i
                if len(chosen) == 10:
                    break
            if len(chosen) != 10:
                raise ValueError("Missing source")
            rows = {k: corpus.observe(corpus.slots[i], tok) for k, i in chosen.items()}
            replay = rows.pop("replay")
            samples = {name: [row] for name, row in dict(rows, replay=replay).items()}
            for width in (4, 8):
                mixed = [*list(rows.values())[: width - 1], replay]
                result["isolated"][layout + str(width)] = isolation(model, mixed, tok)
                samples["mixed" + str(width)] = mixed
            for k, items in samples.items():
                p = collate(items, tok)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                loss, m = development_loss(model, p, 8)
                torch.cuda.synchronize()
                result["rows"].append(
                    dict(
                        layout=layout,
                        source=k,
                        seconds=perf_counter() - start,
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        physical=m["physical"],
                        allocated=m["compute_positions"],
                        valid=m["valid"],
                        scored=m["scored"],
                        sequence_loss=m["sequence_loss"],
                        loss=loss.item(),
                        positives=m["positives"],
                    )
                )
                print(layout, k, loss.item(), flush=True)
    if sha(ck) != rt.INITIAL or _fingerprint(model) != rt.TENSORS:
        raise ValueError("Changed checkpoint")
    atomic(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("index", "assets", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
