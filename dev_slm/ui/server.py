"""Zero-dependency HTTP server for prompting, side-by-side comparison, memory inspection, and monitoring."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from dev_slm.architecture import build_reader
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.model import DenseBaselineLM, RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer

_INDEX_HTML_PATH = Path(__file__).with_name("index.html")


class WorkbenchRegistry:
    """Discovers local runs, shards, and episodic stores and serves cached model inference."""

    def __init__(
        self,
        *,
        runs_dir: str | Path = "runs",
        shards_dir: str | Path = "shards",
        stores_dir: str | Path = "stores",
        max_cached_models: int = 2,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.shards_dir = Path(shards_dir)
        self.stores_dir = Path(stores_dir)
        self.max_cached_models = max(1, max_cached_models)

        self._lock = threading.Lock()
        self._model_cache: OrderedDict[tuple[str, str], tuple[DenseBaselineLM | RecursiveSLM, str, str, float]] = (
            OrderedDict()
        )
        self._tok_cache: dict[str, DevelopmentalTokenizer] = {}
        self._store_cache: dict[str, TokenIdEpisodicStore] = {}

    def _find_checkpoint(self, run_dir: Path) -> tuple[Path | None, str | None]:
        final_p = run_dir / "checkpoint_final.pt"
        if final_p.exists():
            return final_p, "final"
        latest_p = run_dir / "checkpoint_latest.pt"
        if latest_p.exists():
            return latest_p, "latest"
        return None, None

    def _resolve_tokenizer_path(self, run_id: str, summary: dict[str, Any] | None = None) -> Path | None:
        # 1. Exact metadata recorded in train_summary.json (prevents V=4096/V=8192 mismatch).
        if summary is None:
            sp = self.runs_dir / run_id / "train_summary.json"
            if sp.exists():
                try:
                    summary = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    summary = None
        if isinstance(summary, dict):
            cfg_dict = summary.get("config") or {}
            raw_sdir = cfg_dict.get("shards_dir") if isinstance(cfg_dict, dict) else None
            if raw_sdir:
                raw_path = Path(raw_sdir)
                cand = raw_path / "tokenizer.json"
                if not cand.is_absolute():
                    for base in (self.runs_dir.parent, self.shards_dir.parent, Path.cwd()):
                        rel_cand = base / cand
                        if rel_cand.exists():
                            return rel_cand
                    by_name = self.shards_dir / raw_path.name / "tokenizer.json"
                    if by_name.exists():
                        return by_name
                elif cand.exists():
                    return cand

        # 2. Match explicit version/vocab tags (v3/v8k/v2) before generic corpus size hints.
        run_lower = run_id.lower()
        candidates: list[Path] = []
        if self.shards_dir.exists():
            for p in sorted(self.shards_dir.glob("*/tokenizer.json")):
                candidates.append(p)
        expected_v = summary.get("vocab_size") if isinstance(summary, dict) else None
        if expected_v is not None:
            for p in reversed(candidates):
                try:
                    v_cand = DevelopmentalTokenizer.load(p).vocab_size
                    if v_cand == int(expected_v):
                        return p
                except Exception:
                    continue
        for ver_tag in ("v3", "v8k", "v2"):
            if ver_tag in run_lower:
                for p in reversed(candidates):
                    if ver_tag in p.parent.name.lower() or (ver_tag == "v8k" and "v3" in p.parent.name.lower()):
                        return p
        for token_tag, shard_hint in (("500m", "dev500m"), ("50m", "dev50m"), ("1b", "dev1b"), ("2b", "dev2b")):
            if token_tag in run_lower:
                for p in candidates:
                    if p.parent.name.lower() == shard_hint:
                        return p
        return candidates[-1] if candidates else None

    def _resolve_default_store(
        self, run_id: str, arch: str | None, summary: dict[str, Any] | None = None
    ) -> str | None:
        if arch not in ("m2", "m3") or not self.stores_dir.exists():
            return None
        stores = [
            p.name for p in sorted(self.stores_dir.iterdir()) if p.is_dir() and (p / "episodic_store.json").exists()
        ]
        if not stores:
            return None
        if summary is None:
            sp = self.runs_dir / run_id / "train_summary.json"
            if sp.exists():
                try:
                    summary = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    summary = None
        if isinstance(summary, dict):
            cfg_dict = summary.get("config") or {}
            raw_store = cfg_dict.get("store_dir") if isinstance(cfg_dict, dict) else None
            if raw_store:
                s_name = Path(raw_store).name
                if s_name in stores:
                    return s_name
        run_lower = run_id.lower()
        for ver_tag in ("v3", "v8k"):
            if ver_tag in run_lower:
                for s in reversed(stores):
                    if "v3" in s.lower() or "v8k" in s.lower():
                        return s
        # Prefer model-specific refreshed store (e.g. dev500m_store_m2_2m -> m2_2m_500m) or v2 store for m3.
        for s in stores:
            s_low = s.lower()
            tier_match = any(t in run_lower and t in s_low for t in ("2m", "5m", "10m"))
            if "500m" in run_lower and "500m" in s_low and tier_match:
                return s
        if arch == "m3":
            for s in stores:
                if "v2" in s.lower():
                    return s
        for tag in ("500m", "50m"):
            if tag in run_lower:
                for s in stores:
                    if tag in s.lower():
                        return s
        return stores[0]

    def list_stores(self) -> list[dict[str, Any]]:
        if not self.stores_dir.exists():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(self.stores_dir.iterdir()):
            meta_p = p / "episodic_store.json"
            if p.is_dir() and meta_p.exists():
                try:
                    data = json.loads(meta_p.read_text(encoding="utf-8"))
                    out.append(
                        {
                            "id": p.name,
                            "num_episodes": len(data.get("episodes", [])),
                            "key_dim": int(data.get("key_dim", 0)),
                            "max_episodes": int(data.get("max_episodes", 0)),
                        }
                    )
                except Exception:
                    continue
        return out

    def list_runs(self) -> list[dict[str, Any]]:
        if not self.runs_dir.exists():
            return []
        runs: list[dict[str, Any]] = []
        for run_dir in sorted(self.runs_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            ckpt_path, ckpt_kind = self._find_checkpoint(run_dir)
            summary_path = run_dir / "train_summary.json"
            eval_path = run_dir / "eval_full.json"

            summary: dict[str, Any] | None = None
            if summary_path.exists():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except Exception:
                    summary = None

            eval_data: dict[str, Any] | None = None
            if eval_path.exists():
                try:
                    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
                except Exception:
                    eval_data = None

            if ckpt_path is None and summary is None and eval_data is None:
                continue

            cfg = (summary or {}).get("config", {}) if isinstance(summary, dict) else {}
            arch = str(cfg.get("arch") or (eval_data or {}).get("arch") or "unknown")
            tier = str(cfg.get("tier") or (eval_data or {}).get("tier") or "unknown")
            status = str((summary or {}).get("status") or ("completed" if ckpt_kind == "final" else "running"))

            tok_path = self._resolve_tokenizer_path(run_dir.name)
            runs.append(
                {
                    "id": run_dir.name,
                    "arch": arch,
                    "tier": tier,
                    "status": status,
                    "has_checkpoint": ckpt_path is not None,
                    "checkpoint_kind": ckpt_kind,
                    "tokenizer": str(tok_path.parent.name) if tok_path is not None else None,
                    "default_store": self._resolve_default_store(run_dir.name, arch),
                    "summary": summary,
                    "eval_compact": _compact_eval_summary(eval_data) if eval_data is not None else None,
                }
            )
        return runs

    def _get_tokenizer(self, run_id: str) -> DevelopmentalTokenizer:
        tok_path = self._resolve_tokenizer_path(run_id)
        if tok_path is None:
            raise FileNotFoundError(f"No tokenizer.json found under {self.shards_dir} for run '{run_id}'")
        key = str(tok_path)
        tok = self._tok_cache.get(key)
        if tok is None:
            tok = DevelopmentalTokenizer.load(tok_path)
            self._tok_cache[key] = tok
        return tok

    def _get_store(self, store_id: str, *, keys_path: Path | None = None) -> TokenIdEpisodicStore:
        store_path = self.stores_dir / store_id
        if not (store_path / "episodic_store.json").exists():
            raise FileNotFoundError(f"Episodic store not found: {store_id}")
        eff_keys = keys_path if (keys_path is not None and keys_path.exists()) else None
        key = f"{store_path}|{eff_keys or ''}"
        st = self._store_cache.get(key)
        if st is None:
            st = TokenIdEpisodicStore.load(store_path, keys_path=eff_keys)
            self._store_cache[key] = st
        return st

    def _get_model(self, run_id: str, device_str: str) -> tuple[DenseBaselineLM | RecursiveSLM, str, str]:
        run_dir = self.runs_dir / run_id
        ckpt_path, _ = self._find_checkpoint(run_dir)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found in {run_dir}")

        mtime = ckpt_path.stat().st_mtime
        cache_key = (run_id, device_str)
        cached = self._model_cache.get(cache_key)
        if cached is not None and cached[3] == mtime:
            self._model_cache.move_to_end(cache_key)
            return cached[0], cached[1], cached[2]

        model, ckpt = load_checkpoint_model(ckpt_path, device=device_str)
        arch = str(ckpt["arch"])
        tier = str(ckpt["tier"])

        self._model_cache[cache_key] = (model, arch, tier, mtime)
        self._model_cache.move_to_end(cache_key)
        while len(self._model_cache) > self.max_cached_models:
            _, evicted = self._model_cache.popitem(last=False)
            del evicted
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return model, arch, tier

    def generate_for_runs(
        self,
        *,
        run_ids: Sequence[str],
        prompt: str,
        max_new_tokens: int = 80,
        num_loops: int = 8,
        temperature: float = 0.0,
        top_k: int = 40,
        use_memory: bool = True,
        stop_on_newline: bool = False,
        device: str = "auto",
        store_override: str | None = None,
    ) -> list[dict[str, Any]]:
        if device == "auto":
            eff_dev = "cuda" if torch.cuda.is_available() else "cpu"
        elif device in ("cuda", "cpu"):
            eff_dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        else:
            raise ValueError(f"Unsupported device: {device}")

        max_new = max(1, min(int(max_new_tokens), 256))
        loops = max(1, min(int(num_loops), 24))
        temp = max(0.0, min(float(temperature), 2.0))
        tk = max(0, min(int(top_k), 512))

        results: list[dict[str, Any]] = []
        with self._lock:
            for run_id in run_ids:
                t0 = time.perf_counter()
                try:
                    model, arch, tier = self._get_model(run_id, eff_dev)
                    tok = self._get_tokenizer(run_id)
                    store: TokenIdEpisodicStore | None = None
                    store_name: str | None = None
                    if arch in ("m2", "m3") and use_memory:
                        store_name = store_override or self._resolve_default_store(run_id, arch)
                        if store_name:
                            run_keys = self.runs_dir / run_id / "episodic_keys.npz"
                            store = self._get_store(
                                store_name,
                                keys_path=run_keys if (store_override is None and run_keys.exists()) else None,
                            )

                    backend = build_reader(
                        model,
                        tok,
                        device=eff_dev,
                        eval_loops=None if arch == "m0" else loops,
                        episodic_store=store,
                        use_cuda_graph=False,
                    )
                    output = backend.generate(
                        prompt,
                        max_new_tokens=max_new,
                        temperature=temp,
                        top_k=tk,
                        stop_on_newline=stop_on_newline,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    results.append(
                        {
                            "run_id": run_id,
                            "arch": arch,
                            "tier": tier,
                            "device": eff_dev,
                            "loops_run": backend.last_loops_run,
                            "latency_ms": round(elapsed_ms, 1),
                            "output": output,
                            "store_used": store_name,
                            "query_text": backend.last_query_text,
                            "retrieved_episodes": backend.last_retrieved_episodes,
                            "error": None,
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "run_id": run_id,
                            "error": str(exc),
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        }
                    )
        return results

    def search_store(self, *, store_id: str, query: str, hop1_k: int = 5, hop2_k: int = 3) -> dict[str, Any]:
        with self._lock:
            store = self._get_store(store_id)
            ep_ids = store.retrieve_two_hop_pool(query, hop1_k=hop1_k, hop2_k=hop2_k)
            return {
                "store_id": store_id,
                "query": query,
                "results": [{"id": int(eid), "text": store.get(eid).text} for eid in ep_ids],
            }


def _compact_eval_summary(eval_data: dict[str, Any]) -> dict[str, Any]:
    """Extract clean flat benchmark numbers from eval_full.json for fast UI table rendering."""
    out: dict[str, Any] = {"zero_adapt": {}, "teach_lora": {}}
    for label, block in (eval_data.get("zero_adapt") or {}).items():
        m3 = ((block.get("scorecard_no_premises") or {}).get("pillars") or {}).get("3_benchmark_mastery") or {}
        en_p = block.get("entailment_with_premises") or {}
        en_np = m3.get("entailment") or {}
        iso_np = ((en_np.get("isolation_breakdown") or {}).get("strictly_isolated_48_chains") or {}).get(
            "trial_accuracy"
        )
        out["zero_adapt"][label] = {
            "vpmts": (m3.get("vpmts") or {}).get("overall_trial_accuracy"),
            "sort_ctx": ((m3.get("vpmts_sorting") or {}).get("contextual_in_prompt") or {}).get(
                "overall_item_accuracy"
            ),
            "sort_stat": ((m3.get("vpmts_sorting") or {}).get("static_e") or {}).get("overall_item_accuracy"),
            "lrffc": (m3.get("lrffc") or {}).get("overall_trial_accuracy"),
            "iv": (m3.get("intraverbal") or {}).get("overall_trial_accuracy"),
            "reading": (m3.get("reading") or {}).get("overall_trial_accuracy"),
            "ent_np_53": en_np.get("overall_trial_accuracy"),
            "ent_np_iso48": iso_np,
            "ent_p_53": en_p.get("overall_53"),
            "ent_p_iso48": en_p.get("isolated_48"),
        }

    tl = eval_data.get("teach_lora") or {}
    if tl:
        en_tl = tl.get("entailment") or {}
        out["teach_lora"] = {
            "vpmts": (tl.get("vpmts") or {}).get("overall"),
            "reading": (tl.get("reading") or {}).get("overall"),
            "lrffc": (tl.get("lrffc") or {}).get("overall"),
            "ent_np_53": (en_tl.get("no_premises") or {}).get("overall_53"),
            "ent_np_iso48": (en_tl.get("no_premises") or {}).get("isolated_48"),
            "ent_p_53": (en_tl.get("with_premises") or {}).get("overall_53"),
            "ent_p_iso48": (en_tl.get("with_premises") or {}).get("isolated_48"),
        }
    return out


def create_workbench_server(
    registry: WorkbenchRegistry,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""

    from dev_slm.train.telemetry import contained, dashboard

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_html(_INDEX_HTML_PATH.read_bytes())
                return
            if path.startswith("/api/development"):
                if (host not in ("127.0.0.1", "localhost") or self.client_address[0] != "127.0.0.1"
                    or self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost")):
                    self._send_json({"error":"Local only"}, HTTPStatus.FORBIDDEN)
                    return
                root = registry.runs_dir
                if path == "/api/development":
                    names = []
                    for folder in root.iterdir() if root.exists() else ():
                        try:
                            run = contained(root, folder.name)
                            if (run/"run_manifest.json").is_file():
                                names.append(folder.name)
                        except ValueError:
                            continue
                    self._send_json({"runs":sorted(names)})
                    return
                try:
                    self._send_json(dashboard(root, path.removeprefix("/api/development/")))
                except ValueError:
                    self._send_json({"error":"Invalid run"},HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/health":
                self._send_json({"ok": True, "cuda_available": torch.cuda.is_available()})
                return
            if path == "/api/runs":
                self._send_json({"runs": registry.list_runs(), "cuda_available": torch.cuda.is_available()})
                return
            if path == "/api/stores":
                self._send_json({"stores": registry.list_stores()})
                return
            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/generate":
                run_ids = body.get("run_ids") or []
                prompt = str(body.get("prompt", ""))
                if not run_ids or not prompt:
                    self._send_json({"error": "run_ids and prompt are required"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    results = registry.generate_for_runs(
                        run_ids=[str(r) for r in run_ids],
                        prompt=prompt,
                        max_new_tokens=int(body.get("max_new_tokens", 80)),
                        num_loops=int(body.get("num_loops", 8)),
                        temperature=float(body.get("temperature", 0.0)),
                        top_k=int(body.get("top_k", 40)),
                        use_memory=bool(body.get("use_memory", True)),
                        stop_on_newline=bool(body.get("stop_on_newline", False)),
                        device=str(body.get("device", "auto")),
                        store_override=body.get("store_id") or None,
                    )
                    self._send_json({"results": results})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/api/memory_search":
                store_id = str(body.get("store_id", ""))
                query = str(body.get("query", ""))
                if not store_id or not query:
                    self._send_json({"error": "store_id and query are required"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    res = registry.search_store(
                        store_id=store_id,
                        query=query,
                        hop1_k=int(body.get("hop1_k", 5)),
                        hop2_k=int(body.get("hop2_k", 3)),
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), _Handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Dev-SLM Workbench & Monitor UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--shards-dir", type=Path, default=Path("shards"))
    parser.add_argument("--stores-dir", type=Path, default=Path("stores"))
    args = parser.parse_args(argv)

    registry = WorkbenchRegistry(runs_dir=args.runs_dir, shards_dir=args.shards_dir, stores_dir=args.stores_dir)
    server = create_workbench_server(registry, host=args.host, port=args.port)
    print(f"Dev-SLM Workbench UI listening at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
