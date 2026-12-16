"""M16-D frozen evidence diagnostics. Only this opt-in replay adjusts memory bias."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.tokenizer import DevelopmentalTokenizer

MODES = ("original", "filter", "uniform", "boost")
BUDGET = 96
PASSES = 8


def unique_match(prompt: str, facts: list[str]) -> int | None:
    """M16-D lexical control. Abstain on mixed formats, absent evidence and ambiguous matches."""
    if len(facts) < 2 or any(not re.fullmatch(r"[a-z]+ is called [a-z]+\.", f.lower().strip()) for f in facts):
        return None
    query = set(re.findall("[a-z]+", prompt.lower()))
    bags = [set(re.findall("[a-z]+", f.lower())) for f in facts]
    hits = {i for i, bag in enumerate(bags) for w in query & bag if sum(w in other for other in bags) == 1}
    return next(iter(hits)) if len(hits) == 1 else None


def prepare(prompt, facts, mode, tokenizer):
    """Select spans and mark real tokens eligible for the fixed offset. The final slot is null memory."""
    if mode not in MODES:
        raise ValueError(mode)
    selected = unique_match(prompt, facts)
    if mode == "filter" and selected is not None:
        facts = [facts[selected]]
    spans = [tokenizer.encode(f) for f in facts]
    if not spans or not all(spans) or sum(map(len, spans)) > BUDGET:
        raise ValueError("Expected nonempty evidence within the 96-token memory budget")
    offsets = [0.0] * (BUDGET + 1)
    cursor = 0
    for i, span in enumerate(spans):
        if mode == "uniform" or (mode == "boost" and i == selected):
            offsets[cursor : cursor + len(span)] = [4.0] * len(span)
        cursor += len(span)
    return spans, offsets


def _norm(text):
    return re.sub("[^a-z0-9 ]", "", text.lower()).strip()


def score(replies, answers):
    """The four trials of each world must stay together, including after length bucketing."""
    if not answers or len(answers) % 4:
        raise ValueError("Expected complete four-question sets")
    hits = [_norm(a) == b for a, b in zip(replies, answers, strict=True)]
    return {"free": sum(hits), "complete": sum(all(hits[i : i + 4]) for i in range(0, len(hits), 4))}


def _generate(model, tok, batch):
    width = len(batch[0][1])
    ids = torch.tensor([p + list(tok.reg_ids) for _, p, _, _ in batch], device="cuda")
    store = TokenIdEpisodicStore(max_episodes=1024)
    packed = [[[store.add_episode("", span) for span in spans]] for _, _, spans, _ in batch]
    mb = pack_chunk_episodes(store, packed, chunk_size=ids.size(1) + 12, k_mem=BUDGET, pad_id=tok.pad_id)
    if mb is None or mb.chunk_tok_valid.sum().item() != sum(len(s) for _, _, spans, _ in batch for s in spans):
        raise ValueError("Unexpected memory truncation")
    memory = model.encode_episodic_memory(mb.to("cuda"))
    offsets = torch.tensor([row[3] for row in batch], device="cuda")[:, None, None, :]
    original = model._compute_mem_bias

    def adjusted(hidden, mem):
        bias = original(hidden, mem)
        if mem.n_chunks != 1 or mem.k_tok_live is not None or bias.shape[-1] != offsets.shape[-1]:
            raise ValueError("Expected one chunk with per-episode memory keys")
        return (bias.float() + offsets).to(bias.dtype)

    stop = {tok.eos_id, tok.token_to_id("\n")}
    words = [[] for _ in batch]
    done = [False] * len(batch)
    # The CLI owns the model. Restore its original method even on an interrupted read.
    with patch.object(model, "_compute_mem_bias", adjusted):
        for _ in range(8):
            mask = torch.from_numpy(build_prefix_lm_allow_mask(ids.size(1), width)).to("cuda")
            hidden, _, loops = model.forward_hidden(
                ids, num_loops=PASSES, attention_allow_mask=mask, encoded_mem=memory
            )
            if loops != PASSES:
                raise RuntimeError("Incomplete read")
            token = model.embedder.project_logits(hidden[:, -1:]).float()[:, 0].argmax(-1)
            for j, t in enumerate(token.tolist()):
                if t in stop:
                    done[j] = True
                if not done[j]:
                    words[j].append(t)
            if all(done):
                break
            ids = torch.cat((ids, token[:, None]), dim=1)
    return [tok.decode(seq, skip_special_tokens=True).strip() for seq in words]


@torch.inference_mode()
def replay(model, tok, rows, mode):
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        prompt = row["prompt"]
        spans, offsets = prepare(prompt, row["facts"], mode, tok)
        ids = list(tok.encode(prompt))
        buckets[len(ids)].append((i, ids, spans, offsets))
    replies = [""] * len(rows)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for group in buckets.values():
            for start in range(0, len(group), 128):
                batch = group[start : start + 128]
                for (i, *_), answer in zip(batch, _generate(model, tok, batch), strict=True):
                    replies[i] = answer
    return replies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True, help="Local d16_design.json")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted local inference export")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--condition", required=True, help="For example 1/question/five")
    args = parser.parse_args()
    if not re.fullmatch(r"[12]/(question|alternate)/(two|five)", args.condition):
        parser.error("Expected a direct naming condition")
    design = json.loads(args.design.read_text(encoding="utf8"))
    with args.checkpoint.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    if digest not in design["sha"].values():
        parser.error("Checkpoint does not match the study")
    test = design["tests"][args.condition]
    rows = [design["inputs"][i] for i in test["ids"]]
    # Use condition-specific targets. Deduplicated input records can occur in more than one test.
    answers = [r["options"][y] for r, y in zip(rows, test["targets"], strict=True)]
    stimuli = [{"prompt": r["prompt"], "facts": r["facts"]} for r in rows]
    torch.set_num_threads(2)
    tok = DevelopmentalTokenizer.load(args.tokenizer)
    model, _ = load_checkpoint_model(args.checkpoint, device="cuda")
    model.eval().requires_grad_(False)
    model.core.merge_entry_lora_for_inference()
    results = {mode: score(replay(model, tok, stimuli, mode), answers) for mode in MODES}
    print(json.dumps(dict(checkpoint=digest, condition=args.condition, trials=len(rows), results=results), indent=2))


if __name__ == "__main__":
    main()
