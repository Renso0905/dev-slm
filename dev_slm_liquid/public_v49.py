"""Public Benchmark V2 free-response adapter for v4.9. No private or ranking interface."""

import argparse
import json
from pathlib import Path

import torch

from benchmark5s.final import execute
from benchmark_v2.record import digest
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import Scope

from .bundle_v49 import SEEDS, load_bundle
from .contexts import Event
from .scan import Row
from .supplied import load, mask

LIMIT = 16


@torch.inference_mode()
def respond(model, tok, prompt, records):
    """Fresh state per turn. The benchmark supplies any allowed history as text."""
    text = tok.encode(prompt)
    ids = [*text, *tok.reg_ids]
    pages = [tok.encode(r) for r in records]
    if model.training or not text or len(ids) + LIMIT > model.cfg.max_seq_len or sum(map(len, pages)) > 96:
        raise ValueError("Invalid public input or model")
    x = torch.tensor([ids])
    allow = mask(len(ids), len(text), x.device)
    mem = None
    if records:
        store = TokenIdEpisodicStore(max_episodes=len(records))
        selected = [store.add_episode(r, p) for r, p in zip(records, pages, strict=True)]
        batch = pack_chunk_episodes(store, [[selected]], k_mem=96, chunk_size=len(ids) + LIMIT, pad_id=tok.pad_id)
        visible = model.forward_prelude_hidden(x, attention_allow_mask=allow)[:, : len(text)]
        mem = model.encode_episodic_memory(batch, query_ctx=visible.mean(1))
        actual = mem.sources.ids[mem.sources.valid].tolist()
        if actual != [i for page in pages for i in page]:
            raise ValueError("Changed public evidence")
    row = Row(Scope("public-v49", "development"), (Event("prompt", 0, len(text)),), len(text))
    opts = dict(encoded_mem=mem, num_loops=8, use_cache=True, pointer_features=True)
    h, cache, _ = model.forward_hidden(x, rows=(row,), attention_allow_mask=allow, **opts)
    stops = {tok.eos_id, tok.token_to_id("\n")}
    emitted = []
    while len(emitted) < LIMIT:
        if mem is None:
            action = [int(model.embedder.project_logits(h[:, -1:]).argmax(-1).item())]
        else:
            action, _ = model.pointer.choose(h[:, -1:], mem.sources, model.embedder, LIMIT - len(emitted), stops)
        if action[0] in stops:
            break
        emitted.extend(action)
        if len(emitted) < LIMIT:
            h, cache, _ = model.forward_hidden(torch.tensor([action]), past_cache=cache, **opts)
    return tok.decode(emitted, skip_special_tokens=True).strip()


def run(tok, out, seed):
    folder = out / str(seed)
    model = load_bundle(folder / "v49.pt")
    if model.seed != seed:
        raise ValueError("Seed mismatch")
    before = _fingerprint(model)
    results, rows = execute(tok, lambda prompt, records: respond(model, tok, prompt, records))
    if _fingerprint(model) != before or len(rows) != 436:
        raise ValueError("Public evaluation drift")
    with (folder / "public.turns").open("x") as f:
        json.dump(rows, f, allow_nan=False)
    with (folder / "public.json").open("x") as f:
        json.dump(dict(seed=seed, fingerprint=before, log=digest(rows), scores=results), f, allow_nan=False)
    print(seed, results["qualified"], results["invalid"])


def verify(folder, tok, seed, fingerprint):
    """Replay the public scorer against logged free replies and independently reconstructed evidence."""
    result = json.loads((folder / "public.json").read_text())
    logged = json.loads((folder / "public.turns").read_text())
    if (result["seed"], result["fingerprint"], result["log"], len(logged)) != (seed, fingerprint, digest(logged), 436):
        raise ValueError("Invalid public run")
    replies = iter(row["raw"] for row in logged)
    scores, rows = execute(tok, lambda prompt, records: next(replies))
    if digest(rows) != result["log"] or digest(scores) != digest(result["scores"]):
        raise ValueError("Cannot reproduce public evaluation")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    run(load(args.tokenizer), args.out, args.seed)
