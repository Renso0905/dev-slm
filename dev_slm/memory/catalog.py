"""Build a local reference catalog from both historical V8K stores, or inspect a bounded read."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer

SOURCES = ("dev500m_v3_v8k", "dev100m_v3_v8k_stage2")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "publish", "search", "ask"))
    p.add_argument("--catalog", type=Path, default=Path("stores/reference_v8k.sqlite"))
    p.add_argument("--query")
    p.add_argument("--records", type=Path, help="JSON list of versioned reference records")
    p.add_argument("--world", default="archive")
    p.add_argument("--edition", type=int, default=1)
    p.add_argument("--time", type=int, default=0)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/unified_2m/initial.pt"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--snapshot", help="Identifier or date of the local snapshot")
    p.add_argument("--calls", type=int, default=4)
    args = p.parse_args(argv)
    tok = DevelopmentalTokenizer.load(Path("shards") / SOURCES[0] / "tokenizer.json")
    scope = Scope(args.world, "reference", args.edition, time=args.time)
    if args.action == "build":
        if not args.snapshot or args.catalog.exists():
            p.error("Build requires --snapshot and a new catalog path")
        started = perf_counter()
        args.catalog.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.catalog.with_suffix(args.catalog.suffix + ".building")
        tmp.touch(exist_ok=False)
        try:
            with MemoryManager(tok, tmp) as manager:
                for name in SOURCES:
                    manifest = manager.import_store(
                        Path("stores") / (name + "_store"),
                        name,
                        Path("shards") / name / "tokenizer.json",
                        args.snapshot,
                    )
                    print(json.dumps({name: manifest}), flush=True)
            tmp.rename(args.catalog)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        print(json.dumps(dict(bytes=args.catalog.stat().st_size, seconds=perf_counter() - started)))
    elif args.action == "publish":
        if not args.records:
            p.error("Publish requires a --records file")
        records = [Record(**r) for r in json.loads(args.records.read_text(encoding="utf8"))]
        args.catalog.parent.mkdir(parents=True, exist_ok=True)
        with MemoryManager(tok, args.catalog) as manager:
            manager.publish(scope, records)
            print(json.dumps(dict(records=len(records), revision=manager.revision)))
    else:
        if not args.catalog.is_file() or not args.query:
            p.error("Search requires an existing catalog and --query")
        with MemoryManager(tok, args.catalog) as manager:
            result = manager.read(scope, args.query, calls=args.calls)
            output = asdict(result)
            if args.action == "ask":
                from dev_slm.eval.library_reader import LibraryReader
                from dev_slm.eval.torch_backend import load_checkpoint_model

                model, payload = load_checkpoint_model(args.checkpoint, device=args.device)
                reader = LibraryReader(model.requires_grad_(False), tok)
                output["training_positions"] = payload["summary"].get("total_tokens_seen")
                output["answer"], output["actions"] = reader.respond(args.query + "\nAnswer:", manager, result)
            print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
