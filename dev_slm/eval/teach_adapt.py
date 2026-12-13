"""Brief LoRA task adaptation strictly on disjoint entailment-lab teach_episodes."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dev_slm.data.collator import IGNORE_INDEX, build_prefix_lm_allow_mask
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.model import DenseBaselineLM, RecursiveSLM, TransformerBlock
from dev_slm.tokenizer import DevelopmentalTokenizer


@dataclass(frozen=True)
class TeachAdaptConfig:
    lora_rank: int = 8
    lora_alpha: float = 16.0
    steps: int = 100
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.01
    eval_loops: int = 6
    use_prefix_lm: bool = True
    seed: int = 42


def _attach_teach_lora_hooks(
    model: DenseBaselineLM | RecursiveSLM,
    *,
    rank: int,
    alpha: float,
) -> tuple[list[nn.Parameter], list[Any]]:
    """Freeze all base params and attach lightweight LoRA hooks to all TransformerBlock linears."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_params: list[nn.Parameter] = []
    handles: list[Any] = []
    scale = alpha / float(rank)

    blocks: list[TransformerBlock] = (
        list(model.blocks) if isinstance(model, DenseBaselineLM) else [model.prelude, model.core, model.coda]
    )

    # Note: TransformerBlock calls F.linear on lin.weight directly, so we wrap _apply_linear cleanly
    # via an attached ModuleDict on each block (keeping base weights 100% frozen).
    for blk in blocks:
        teach_a = nn.ParameterDict()
        teach_b = nn.ParameterDict()
        for name in blk._LINEAR_NAMES:
            lin: nn.Linear = getattr(blk, name)
            a = nn.Parameter(torch.empty(rank, lin.in_features, device=lin.weight.device, dtype=torch.float32))
            b = nn.Parameter(torch.zeros(lin.out_features, rank, device=lin.weight.device, dtype=torch.float32))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            teach_a[name] = a
            teach_b[name] = b
            lora_params.extend([a, b])
        blk.add_module("_teach_lora_a", teach_a)
        blk.add_module("_teach_lora_b", teach_b)

        orig_apply = blk._apply_linear

        def _wrapped_apply(
            x: torch.Tensor,
            name: str,
            *,
            use_entry_lora: bool,
            _orig=orig_apply,
            _ta=teach_a,
            _tb=teach_b,
            _scale=scale,
        ) -> torch.Tensor:
            out = _orig(x, name, use_entry_lora=use_entry_lora)
            delta = F.linear(F.linear(x, _ta[name].to(x.dtype)), _tb[name].to(x.dtype))
            return out + (_scale * delta)

        blk._apply_linear = _wrapped_apply  # type: ignore[method-assign]
        handles.append((blk, orig_apply))

    return lora_params, handles


def extract_teach_choice_episodes(suite_name: str, suite: Any) -> list[Any]:
    """Extract disjoint choice teaching episodes (with .prompt, .choices, .target_index)."""
    if suite_name == "vpmts":
        return [*suite.teach_identical_episodes, *suite.teach_non_identical_episodes]
    if suite_name in ("reading", "lrffc", "entailment"):
        return list(suite.teach_episodes)
    raise ValueError(f"Unsupported choice suite for teach adaptation: {suite_name}")


def adapt_model_on_teach_choices(
    base_model: DenseBaselineLM | RecursiveSLM,
    tokenizer: DevelopmentalTokenizer,
    teach_episodes: Sequence[Any],
    cfg: TeachAdaptConfig | None = None,
    *,
    device: torch.device | str | None = None,
    episodic_store: TokenIdEpisodicStore | None = None,
) -> tuple[DenseBaselineLM | RecursiveSLM, dict[str, float]]:
    """Adapt lightweight LoRA strictly via choice-set CE over episode.choices on disjoint teach_episodes.

    Optimizing softmax cross-entropy over only the episode's shuffled choices teaches the task
    decision operator (matching/reading/LRFFC/entailment) without crushing held-out vocab priors.
    """
    if not teach_episodes:
        raise ValueError("teach_episodes cannot be empty")
    adapt_cfg = cfg or TeachAdaptConfig(steps=60, batch_size=8, lr=1e-3, weight_decay=0.05)
    torch.manual_seed(adapt_cfg.seed)
    rng = random.Random(adapt_cfg.seed)

    dev = torch.device(device) if device is not None else next(base_model.parameters()).device
    adapted = copy.deepcopy(base_model).to(dev)
    if isinstance(adapted, RecursiveSLM):
        adapted.core.unmerge_entry_lora()

    lora_params, _ = _attach_teach_lora_hooks(adapted, rank=adapt_cfg.lora_rank, alpha=adapt_cfg.lora_alpha)
    optim = torch.optim.AdamW(lora_params, lr=adapt_cfg.lr, weight_decay=adapt_cfg.weight_decay)

    # Pre-encode each teach episode's prefix + candidate choice token lists once.
    encoded: list[tuple[list[int], list[list[int]], int, Any]] = []
    max_len = adapted.cfg.max_seq_len
    for ep in teach_episodes:
        p_ids = tokenizer.encode(ep.prompt)
        if len(p_ids) > max_len - 16:
            p_ids = p_ids[-(max_len - 16) :]
        c_lists: list[list[int]] = []
        for ch in ep.choices:
            full = tokenizer.encode(f"{ep.prompt} {ch}")
            c_ids = full[len(p_ids) :] if full[: len(p_ids)] == p_ids else tokenizer.encode(f" {ch}")
            c_lists.append([*c_ids, tokenizer.eos_id])

        mem_batch = None
        if (
            isinstance(adapted, RecursiveSLM)
            and adapted.cfg.use_episodic_memory
            and episodic_store is not None
            and len(episodic_store) > 0
        ):
            q_text = tokenizer.decode(p_ids[-48:], skip_special_tokens=True)
            ep_ids = episodic_store.retrieve_two_hop_pool(q_text, hop1_k=3, hop2_k=3)
            if ep_ids:
                mem_batch = pack_chunk_episodes(
                    episodic_store,
                    [[ep_ids]],
                    chunk_size=max(1, len(p_ids) + len(tokenizer.reg_ids)),
                    k_mem=96,
                    pad_id=tokenizer.pad_id,
                )
        encoded.append((p_ids, c_lists, int(ep.target_index), mem_batch))

    amp_enabled = dev.type == "cuda"
    adapted.train()
    first_loss = 0.0
    last_loss = 0.0

    for step in range(adapt_cfg.steps):
        optim.zero_grad(set_to_none=True)
        batch_items = [encoded[rng.randrange(len(encoded))] for _ in range(min(adapt_cfg.batch_size, len(encoded)))]
        step_loss = torch.zeros((), device=dev, dtype=torch.float32)

        for p_ids, c_lists, target_idx, mem_batch in batch_items:
            p_len = len(p_ids)
            prefix = [*p_ids, *tokenizer.reg_ids]
            prefix_t = torch.tensor([prefix], dtype=torch.long, device=dev)
            allow = (
                torch.from_numpy(build_prefix_lm_allow_mask(len(prefix), p_len)).to(dev)
                if (adapt_cfg.use_prefix_lm and p_len > 0)
                else None
            )
            ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp_enabled else nullcontext()
            with ctx:
                enc_mem = (
                    adapted.encode_episodic_memory(mem_batch.to(dev))
                    if (isinstance(adapted, RecursiveSLM) and mem_batch is not None)
                    else None
                )
                if isinstance(adapted, RecursiveSLM):
                    logits, cache, loops_run = adapted.forward_logits(
                        prefix_t,
                        num_loops=adapt_cfg.eval_loops,
                        attention_allow_mask=allow,
                        use_cache=True,
                        encoded_mem=enc_mem,
                    )
                else:
                    logits, cache = adapted.forward_logits(prefix_t, attention_allow_mask=allow, use_cache=True)
                    loops_run = 0

                first_lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
                n_choices = len(c_lists)
                scores = torch.stack([first_lp[ids[0]] for ids in c_lists])

                max_tail = max(len(ids) - 1 for ids in c_lists)
                if max_tail > 0 and cache is not None:
                    tail_in = torch.full((n_choices, max_tail), tokenizer.pad_id, dtype=torch.long, device=dev)
                    for i, ids in enumerate(c_lists):
                        if len(ids) > 1:
                            tail_in[i, : len(ids) - 1] = torch.tensor(ids[:-1], dtype=torch.long, device=dev)
                    if isinstance(adapted, RecursiveSLM):
                        exp_cache = cache.expand_batch(n_choices)
                        exp_mem = enc_mem.expand_batch(n_choices) if enc_mem is not None else None
                        t_logits, _, _ = adapted.forward_logits(
                            tail_in, num_loops=loops_run, past_cache=exp_cache, use_cache=False, encoded_mem=exp_mem
                        )
                    else:
                        exp_dense = [
                            (k.expand(n_choices, -1, -1, -1), v.expand(n_choices, -1, -1, -1)) for k, v in cache
                        ]
                        t_logits, _ = adapted.forward_logits(tail_in, past_kvs=exp_dense, use_cache=False)

                    t_lp = F.log_softmax(t_logits.float(), dim=-1)
                    extra = []
                    for i, ids in enumerate(c_lists):
                        if len(ids) > 1:
                            extra.append(sum(t_lp[i, j, ids[j + 1]] for j in range(len(ids) - 1)))
                        else:
                            extra.append(torch.zeros((), device=dev, dtype=torch.float32))
                    scores = scores + torch.stack(extra)

                target_t = torch.tensor([target_idx], dtype=torch.long, device=dev)
                loss = F.cross_entropy(scores.unsqueeze(0), target_t)
            step_loss = step_loss + loss / float(len(batch_items))

        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optim.step()
        val = float(step_loss.detach().item())
        if step == 0:
            first_loss = val
        last_loss = val

    adapted.eval()
    return adapted, {
        "teach_episodes": float(len(teach_episodes)),
        "teach_lora_params": float(sum(p.numel() for p in lora_params)),
        "first_loss": round(first_loss, 5),
        "final_loss": round(last_loss, 5),
    }


def extract_teach_pairs(suite_name: str, suite: Any) -> list[tuple[str, str]]:
    """Extract (episode.prompt, target_answer) pairs strictly from a suite's disjoint teach split."""
    if suite_name == "vpmts":
        eps = [*suite.teach_identical_episodes, *suite.teach_non_identical_episodes]
        return [(ep.prompt, ep.target_word) for ep in eps]
    if suite_name == "reading":
        return [(ep.prompt, ep.target_letter) for ep in suite.teach_episodes]
    if suite_name == "lrffc":
        return [(ep.prompt, ep.target_word) for ep in suite.teach_episodes]
    if suite_name == "intraverbal":
        return [(ep.prompt, ep.reference_answer) for ep in suite.teach_episodes]
    if suite_name == "entailment":
        return [(ep.prompt, ep.target_word) for ep in suite.teach_episodes]
    raise ValueError(f"Unsupported suite for teach adaptation: {suite_name}")


def adapt_model_on_teach_pairs(
    base_model: DenseBaselineLM | RecursiveSLM,
    tokenizer: DevelopmentalTokenizer,
    teach_pairs: Sequence[tuple[str, str]],
    cfg: TeachAdaptConfig | None = None,
    *,
    device: torch.device | str | None = None,
) -> tuple[DenseBaselineLM | RecursiveSLM, dict[str, float]]:
    """Return a deep-copied model briefly LoRA-adapted strictly on disjoint (prompt, answer) pairs.

    Trains causal NTP loss strictly on answer tokens + '<eos>' (all prompt & <reg_0..2> positions
    masked to -100), leaving base_model untouched.
    """
    if not teach_pairs:
        raise ValueError("teach_pairs cannot be empty")
    adapt_cfg = cfg or TeachAdaptConfig()
    torch.manual_seed(adapt_cfg.seed)
    rng = random.Random(adapt_cfg.seed)

    dev = torch.device(device) if device is not None else next(base_model.parameters()).device
    adapted = copy.deepcopy(base_model).to(dev)
    if isinstance(adapted, RecursiveSLM):
        adapted.core.unmerge_entry_lora()

    lora_params, _ = _attach_teach_lora_hooks(adapted, rank=adapt_cfg.lora_rank, alpha=adapt_cfg.lora_alpha)
    optim = torch.optim.AdamW(lora_params, lr=adapt_cfg.lr, weight_decay=adapt_cfg.weight_decay)

    # Pre-encode all teach examples once: [prompt_ids, <reg_0..3>, answer_ids, <eos>].
    encoded: list[tuple[list[int], int]] = []
    max_len = adapted.cfg.max_seq_len
    for prompt, answer in teach_pairs:
        p_ids = tokenizer.encode(prompt)
        full = tokenizer.encode(f"{prompt} {answer}")
        ans_ids = full[len(p_ids) :] if full[: len(p_ids)] == p_ids else tokenizer.encode(f" {answer}")
        seq = [*p_ids, *tokenizer.reg_ids, *ans_ids, tokenizer.eos_id]
        if len(seq) > max_len + 1:
            overflow = len(seq) - (max_len + 1)
            p_ids = p_ids[overflow:]
            seq = [*p_ids, *tokenizer.reg_ids, *ans_ids, tokenizer.eos_id]
        encoded.append((seq, len(p_ids)))

    amp_enabled = dev.type == "cuda"
    adapted.train()
    first_loss = 0.0
    last_loss = 0.0

    for step in range(adapt_cfg.steps):
        optim.zero_grad(set_to_none=True)
        batch_items = [encoded[rng.randrange(len(encoded))] for _ in range(min(adapt_cfg.batch_size, len(encoded)))]
        step_loss = torch.zeros((), device=dev, dtype=torch.float32)

        for seq, p_len in batch_items:
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=dev)
            tgt = torch.full((1, len(seq) - 1), IGNORE_INDEX, dtype=torch.long, device=dev)
            first_pred = p_len + len(tokenizer.reg_ids) - 1
            tgt[0, first_pred:] = torch.tensor(seq[first_pred + 1 :], dtype=torch.long, device=dev)
            allow = (
                torch.from_numpy(build_prefix_lm_allow_mask(len(seq) - 1, p_len)).to(dev)
                if (adapt_cfg.use_prefix_lm and p_len > 0)
                else None
            )
            ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp_enabled else nullcontext()
            with ctx:
                if isinstance(adapted, RecursiveSLM):
                    logits, _, _ = adapted.forward_logits(
                        inp, num_loops=adapt_cfg.eval_loops, attention_allow_mask=allow
                    )
                else:
                    logits, _ = adapted.forward_logits(inp, attention_allow_mask=allow)
                loss = F.cross_entropy(
                    logits.float().view(-1, logits.shape[-1]), tgt.view(-1), ignore_index=IGNORE_INDEX
                )
            step_loss = step_loss + loss / float(len(batch_items))

        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optim.step()
        val = float(step_loss.detach().item())
        if step == 0:
            first_loss = val
        last_loss = val

    adapted.eval()
    return adapted, {
        "teach_examples": float(len(teach_pairs)),
        "teach_lora_params": float(sum(p.numel() for p in lora_params)),
        "first_loss": round(first_loss, 5),
        "final_loss": round(last_loss, 5),
    }
