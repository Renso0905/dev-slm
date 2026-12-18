"""Local Workbench profile for saved Unified Readout checkpoints and existing 10M runs."""

import argparse
import json
import logging
import pickle
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import ENDS
from dev_slm.ui import WorkbenchRegistry, create_workbench_server
from dev_slm_readout.model import TIER, scratch
from dev_slm_readout.reader import RecursiveReader

STORE = "dev500m_v3_v8k_store"


def ten_million(tier):
    return "10M" in tier.upper().split("-")


def describe(payload):
    position = payload["position"]
    update = position["state"]["update"]
    contract = payload["contract"]
    if not (
        payload["schema"] == "unified-ten-checkpoint.1"
        and contract["tier"] == TIER
        and contract["tokenizer"] == TOKENIZER
        and contract["mode"] == "production"
        and type(update) is int
        and 0 < update <= ENDS[-1]
        and position["cursor"]["update"] == position["totals"]["update"] == update
    ):
        raise ValueError("Unrecognized Unified checkpoint")
    return update, position["totals"]["heads"][0]


@dataclass(frozen=True)
class Snapshot:
    path: Path
    update: int
    targets: int

    @property
    def run_id(self):
        return f"unified-2m-{self.update}"

    def load(self, device):
        if self.path.is_symlink() or sha(self.path) != self.path.stem:
            raise ValueError("Checkpoint checksum mismatch")
        payload = torch.load(self.path, weights_only=True, map_location="cpu")
        if describe(payload) != (self.update, self.targets):
            raise ValueError("Checkpoint identity changed")
        model = scratch()
        model.load_state_dict(payload["model"], strict=True)
        if _fingerprint(model) != payload["position"]["weights"]:
            raise ValueError("Checkpoint weights changed")
        return model.eval().requires_grad_(False).to(device)


class Catalog:
    """Read only published, immutable checkpoint files. Never open the trainer's journal for writing."""

    def __init__(self, runs):
        self.runs = Path(runs)
        self.lock = threading.Lock()
        self.cache = {}
        self.index = {}
        self.stamp = None

    def snapshots(self):
        folder = self.runs / "readout-training"
        pointer = folder / "latest.json"
        receipt = self.runs / "readout-receipt.json"
        with self.lock:
            try:
                stamp = pointer.stat().st_mtime_ns, receipt.stat().st_mtime_ns, folder.stat().st_mtime_ns
                if stamp == self.stamp:
                    return self.index
                head = json.loads(pointer.read_bytes())
                if head != json.loads(receipt.read_bytes()):
                    return self.index
            except (OSError, ValueError):
                return self.index
            found = {}
            for path in folder.glob("*.pt"):
                if path.is_symlink() or not re.fullmatch(r"[0-9a-f]{64}", path.stem):
                    continue
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                key = (path, stat.st_size, stat.st_mtime_ns)
                if key not in self.cache:
                    try:
                        payload = torch.load(path, map_location="meta", weights_only=True, mmap=True)
                        self.cache[key] = Snapshot(path, *describe(payload))
                        del payload
                    except (KeyError, OSError, RuntimeError, ValueError, TypeError, EOFError, pickle.UnpicklingError):
                        logging.exception("Could not index %s", path.name)
                        continue
                snap = self.cache[key]
                if snap.update < head["update"] or (snap.update == head["update"] and path.stem == head["sha256"]):
                    found[snap.run_id] = snap
            if f"unified-2m-{head['update']}" in found:
                self.index = dict(sorted(found.items(), key=lambda item: -item[1].update))
                self.stamp = stamp
            return self.index


class Playground(WorkbenchRegistry):
    def __init__(self, readout_runs, **kwargs):
        super().__init__(**kwargs)
        self.catalog = Catalog(readout_runs)
        self._stores = None
        self._standard = []
        self._refreshed = -float("inf")
        self._refresh_lock = threading.Lock()

    def list_stores(self):
        if self._stores is None:
            self._stores = super().list_stores()
        return self._stores

    def standard_runs(self):
        with self._refresh_lock:
            if time.monotonic() - self._refreshed > 30:
                self._standard = [
                    r
                    for r in super().list_runs()
                    if r["has_checkpoint"] and ten_million(r["tier"]) and not (self.runs_dir / r["id"]).is_symlink()
                ]
                self._refreshed = time.monotonic()
            return self._standard

    def list_runs(self):
        snaps = self.catalog.snapshots()
        unified = [
            dict(
                id=s.run_id,
                arch="m3",
                tier=TIER,
                status="saved",
                has_checkpoint=True,
                checkpoint_kind="latest" if i == 0 else "stage" if s.update in ENDS else "saved",
                update=s.update,
                unified=True,
                tokenizer="dev500m_v3_v8k",
                default_store=STORE,
                summary=dict(total_tokens_seen=s.update * 32768, targets=s.targets),
            )
            for i, s in enumerate(snaps.values())
        ]
        return unified + self.standard_runs()

    def _get_model(self, run_id, device_str):
        if run_id not in {r["id"] for r in self.standard_runs()}:
            raise ValueError("Model is disconnected from this Workbench")
        model, arch, tier = super()._get_model(run_id, device_str)
        if not ten_million(tier):
            raise ValueError("Unexpected model tier")
        return model, arch, tier

    def _get_store(self, store_id, **kwargs):
        if not isinstance(store_id, str) or Path(store_id).name != store_id or store_id in ("", ".", ".."):
            raise ValueError("Invalid local store")
        return super()._get_store(store_id, **kwargs)

    def _readout(self, snap, prompt, options):
        device = options.get("device", "cpu")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("cpu", "cuda"):
            raise ValueError("Unknown device")
        tok_path = self.shards_dir / "dev500m_v3_v8k/tokenizer.json"
        if sha(tok_path) != TOKENIZER:
            raise ValueError("Unified 2M needs its original tokenizer")
        if str(tok_path) not in self._tok_cache:
            self._tok_cache[str(tok_path)] = DevelopmentalTokenizer.load(tok_path)
        tok = self._tok_cache[str(tok_path)]
        key = (snap.path.stem, device)
        if key not in self._model_cache:
            self._model_cache[key] = snap.load(device), "m3", TIER, snap.path.stat().st_mtime
        self._model_cache.move_to_end(key)
        while len(self._model_cache) > self.max_cached_models:
            self._model_cache.popitem(last=False)
        model = self._model_cache[key][0]
        tokens = max(1, min(int(options.get("max_new_tokens", 32)), 256))
        if len(tok.encode(prompt)) + len(tok.reg_ids) + tokens > model.cfg.max_seq_len:
            raise ValueError("Shorten the prompt or lower the output length for Unified 2M.")
        store = self._get_store(STORE) if options.get("use_memory") else None
        reader = RecursiveReader(
            model,
            tok,
            eval_loops=max(1, min(int(options.get("num_loops", 8)), 12)),
            episodic_store=store,
            use_cuda_graph=False,
        )
        output = reader.generate(
            prompt,
            max_new_tokens=tokens,
            temperature=max(0.0, min(float(options.get("temperature", 0)), 2.0)),
            top_k=max(0, min(int(options.get("top_k", 40)), 512)),
            stop_on_newline=options.get("stop_on_newline", False),
        )
        return dict(
            run_id=snap.run_id,
            update=snap.update,
            arch="m3",
            tier=TIER,
            device=device,
            loops_run=reader.last_loops_run,
            output=output,
            store_used=STORE if store is not None else None,
            query_text=reader.last_query_text,
            retrieved_episodes=reader.last_retrieved_episodes,
            error=None,
        )

    def generate_for_runs(self, *, run_ids, prompt, **options):
        snaps = self.catalog.snapshots()
        rows = []
        for key in run_ids:
            if key not in snaps:
                rows.extend(super().generate_for_runs(run_ids=[key], prompt=prompt, **options))
                continue
            start = time.monotonic()
            try:
                with self._lock:
                    row = self._readout(snaps[key], prompt, options)
            except Exception as exc:
                row = dict(run_id=key, error=str(exc))
            rows.append(dict(row, latency_ms=round(1000 * (time.monotonic() - start), 1)))
        return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--readout-runs", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7864)
    args = parser.parse_args()
    torch.set_num_threads(2)
    registry = Playground(
        args.readout_runs,
        runs_dir=args.workspace / "runs",
        shards_dir=args.workspace / "shards",
        stores_dir=args.workspace / "stores",
    )
    print("Indexed", len(registry.list_runs()), "checkpoints", flush=True)
    with create_workbench_server(registry, host="127.0.0.1", port=args.port) as server:
        print(f"Workbench at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
