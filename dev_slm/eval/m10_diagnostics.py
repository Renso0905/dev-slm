"""M10 zero-retraining diagnostic suite and M9 endpoint-convergence audit.

Runs strictly read-only diagnostics on saved checkpoints (no training, no edits
to the official entailment-lab harness or frozen pretraining store):
1. M9 training-account audit: token-0 endpoint NLL vs. token-1..23 prose NLL,
   binary endpoint accuracy, complete switch groups, and per-loop (r=1..8)
   margin/drift across M5 bound, unpaired roles, empty memory, and text prefix.
2. Experiment A (cue switching): hold memory fixed, swap immediate vs. derived
   cue on opposition/coordination and temporal worlds, with frequency-equalized
   and 1-link cue-comprehension controls.
3. Link-switching & channel ablation: hold cue fixed, independently swap links
   across 4-variant switch cubes (plus relabeled worlds for symbol equivariance)
   comparing empty, single-fact, M5 bound, M5 + distractors, M4+M5 retrieval,
   and text prefix.
4. Experiment B (frozen-weight list linking / Miconi & Kay): connect two
   separate chains with one bridge, replace the bridge, and roll it back.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dev_slm.data.binding import HEADINGS, PREFIX, TARGET, Binding, memory_spans, variants
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_relations import ProceduralRelationalWorldGenerator, collect_entailment_lab_banned_words
from dev_slm.eval.continuation import M9_RUNS, sha
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, extract_episodic_query_text, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore, extract_index_terms, pack_chunk_episodes
from dev_slm.memory.association import AssociationGraph
from dev_slm.model import EncodedEpisodicMemory, RecursiveKVCache, RecursiveSLM
from dev_slm.model.cooperation import ReadState
from dev_slm.model.layers import allow_mask_to_additive
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import BUDGET, SHARDS, prefix_targets

NEUTRAL_CANDIDATES: tuple[str, ...] = (
    "garden",
    "letter",
    "dance",
    "dream",
    "earth",
    "fruit",
    "grass",
    "magic",
    "metal",
    "money",
    "music",
    "paper",
    "party",
    "peace",
    "plant",
    "radio",
    "shape",
    "smile",
    "sound",
    "space",
    "stick",
    "storm",
    "story",
    "track",
    "trade",
    "truth",
    "value",
    "video",
    "visit",
    "voice",
    "world",
    "month",
)

# One representative per antonym pair from ProceduralRelationalWorldGenerator.adjectives
# so synthetic opposition worlds never inherit pretrained lexical antonymy.
NON_ANTONYM_ADJECTIVES: tuple[str, ...] = (
    "sluggish",
    "clumsy",
    "lucid",
    "vivid",
    "sturdy",
    "keen",
    "frantic",
    "rowdy",
    "glossy",
    "dense",
    "prompt",
    "spry",
    "steep",
    "broad",
    "hollow",
    "mellow",
    "tart",
    "savory",
    "ornate",
    "scarce",
    "rigid",
    "opaque",
    "steady",
    "humble",
    "thrifty",
    "candid",
    "cheerful",
    "eager",
    "tense",
    "polished",
    "lively",
)


def select_screened_pools(
    tok: DevelopmentalTokenizer,
    *,
    banned: set[str] | frozenset[str] | None = None,
) -> dict[str, list[str]]:
    """Return disjoint familiar (M9) and fresh unseen single-token word pools."""
    deny = set(collect_entailment_lab_banned_words() if banned is None else banned)
    leak_filter = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)

    def _is_clean(word: str) -> bool:
        if word in deny:
            return False
        if len(tok.encode(word)) != 1 or len(tok.encode(" " + word)) != 1:
            return False
        if extract_index_terms(word) != (word,):
            return False
        return leak_filter.is_safe_document(word)

    familiar = Binding([8] * 4, 1701, "bound", tok, banned=deny).names
    fam_set = set(familiar)

    fresh: list[str] = []
    for word in (*NEUTRAL_CANDIDATES, *NON_ANTONYM_ADJECTIVES):
        if word not in fam_set and word not in fresh and _is_clean(word):
            fresh.append(word)

    if len(fresh) < 18:
        vocab = ProceduralRelationalWorldGenerator()
        for word in (*vocab.adjectives, *vocab.entities):
            if word not in fam_set and word not in fresh and _is_clean(word):
                fresh.append(word)

    if len(fresh) < 12:
        raise ValueError(f"Expected at least 12 fresh screened single-token aliases, found {len(fresh)}")
    return {"familiar": familiar, "fresh": fresh}


def world_bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Mean and percentile 95% CI resampling whole worlds."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    mean = float(arr.mean())
    if arr.size == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": mean, "ci_low": float(lo), "ci_high": float(hi), "n": int(arr.size)}


def _amp_ctx(device: torch.device, use_bf16: bool):
    return torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()


@torch.no_grad()
def forward_per_loop_last_logits(
    model: RecursiveSLM,
    input_ids: torch.Tensor,
    *,
    attention_allow_mask: torch.Tensor | None,
    enc_mem: EncodedEpisodicMemory | None,
    record_loops: Sequence[int] = (1, 2, 3, 4, 6, 8),
    use_bf16: bool = True,
    return_cache: bool = False,
) -> (
    tuple[dict[int, torch.Tensor], dict[int, float]]
    | tuple[dict[int, torch.Tensor], dict[int, float], RecursiveKVCache | None]
):
    """Compute exact final-position logits at each loop depth in one forward pass, plus cosine drift."""
    r_max = max(record_loops)
    want = set(record_loops)
    device = input_ids.device

    with _amp_ctx(device, use_bf16):
        x0 = model.embedder.embed(input_ids)
        add_mask = (
            allow_mask_to_additive(attention_allow_mask, dtype=x0.dtype) if attention_allow_mask is not None else None
        )
        x_pre, v0, pre_kv, pre_conv = model.prelude.forward_cached(
            x0,
            model.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            return_v0=True,
            use_cache=return_cache,
        )
        assert v0 is not None
        h = x_pre
        recent_states: list[torch.Tensor] = []
        read_state = ReadState()
        max_hist = model.cfg.loop_attn_res_window if model.cfg.use_loop_attn_res else 1
        core_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        core_convs: list[tuple[torch.Tensor, torch.Tensor]] = []

        logits_by_loop: dict[int, torch.Tensor] = {}
        drift_by_loop: dict[int, float] = {}
        coda_kv = coda_conv = None
        for r in range(r_max):
            prev_last = h[:, -1, :].float()
            h, p_kv, p_conv = model._core_loop_step_cached(
                h,
                x_pre,
                v0,
                add_mask,
                loop_idx=r,
                use_cache=return_cache,
                enc_mem=enc_mem,
                recent_states=recent_states,
                read_state=read_state,
            )
            recent_states.append(h)
            if len(recent_states) > max_hist:
                recent_states = recent_states[-max_hist:]
            if return_cache and p_kv is not None:
                core_kvs.append(p_kv)
                if p_conv is not None:
                    core_convs.append(p_conv)
            cur_last = h[:, -1, :].float()
            cos_val = F.cosine_similarity(cur_last, prev_last, dim=-1).mean().item()
            step = r + 1
            drift_by_loop[step] = float(1.0 - cos_val)
            is_final = step == r_max
            if step in want or (return_cache and is_final):
                out, _, c_kv, c_conv = model.coda.forward_cached(
                    h,
                    model.rope,
                    attn_mask=add_mask,
                    is_causal=(add_mask is None),
                    use_cache=(return_cache and is_final),
                )
                if return_cache and is_final:
                    coda_kv, coda_conv = c_kv, c_conv
                if step in want:
                    last_h = model.final_norm(out[:, -1:, :])
                    logits_by_loop[step] = model.embedder.project_logits(last_h)[:, 0, :].float()

    if not return_cache:
        return logits_by_loop, drift_by_loop
    cache = (
        RecursiveKVCache(
            prelude_kv=pre_kv,
            core_kvs=core_kvs,
            coda_kv=coda_kv,
            num_loops=r_max,
            prelude_conv=pre_conv,
            core_convs=(core_convs if core_convs else None),
            coda_conv=coda_conv,
        )
        if (pre_kv is not None and coda_kv is not None)
        else None
    )
    return logits_by_loop, drift_by_loop, cache


@torch.no_grad()
def score_prompt_choices(
    backend: TorchSlmEvalBackend,
    prompt: str,
    choices: Sequence[str],
    *,
    boundary: str = "\n",
    facts: Sequence[str] = (),
    channel: str = "m5_bound",
    distractors: Sequence[str] = (),
    loops: int = 8,
    record_loops: Sequence[int] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Score choices identically across channels, returning full, first-token, and per-loop metrics."""
    assert isinstance(backend.model, RecursiveSLM)
    tok = backend.tokenizer
    model = backend.model
    continuations = format_choice_continuations(choices, boundary=boundary)

    eff_prompt = prompt
    enc_mem: EncodedEpisodicMemory | None = None
    retrieved_texts: list[str] = []
    evidence_groups_ids: list[list[int]] = []

    if channel == "text_prefix":
        prefix_block = " ".join(facts)
        eff_prompt = f"{prefix_block}\n{prompt}" if prefix_block else prompt
        prompt_ids = tok.encode(eff_prompt)
    elif channel == "empty":
        prompt_ids = tok.encode(eff_prompt)
    elif channel in ("m5_bound", "m5_independent", "m5_with_distractors", "ordinary_retrieval"):
        prompt_ids = tok.encode(eff_prompt)
        extra_facts = list(distractors) if channel in ("m5_with_distractors", "ordinary_retrieval") else []
        all_facts = [*facts, *extra_facts]
        if all_facts:
            store = TokenIdEpisodicStore(max_episodes=max(4, len(all_facts)), key_dim=model.cfg.mem_key_dim)
            for text in all_facts:
                store.add_episode(text, tok.encode(text))
            backend.episodic_store = store
            q_text = extract_episodic_query_text(prompt)
            if channel == "ordinary_retrieval":
                model.refresh_store_dense_keys(store, device=backend.device, pad_id=tok.pad_id)
                assoc = AssociationGraph(store)
                dense_q = backend._compute_dense_query(tok.encode(q_text))
                ep_ids = assoc.retrieve(q_text, dense_q, budget=backend.mem_k_tokens)
                backend.bind_evidence = True
            else:
                ep_ids = store.all_episode_ids()
                backend.bind_evidence = channel != "m5_independent"
            enc_mem = backend._encode_selected(prompt_ids, q_text, ep_ids)
            retrieved_texts = [str(r["text"]) for r in backend.last_retrieved_episodes]
            evidence_groups_ids = list(backend.last_evidence_groups)
    else:
        raise ValueError(f"Unknown evidence channel: {channel}")

    cont_id_lists = backend._encode_continuations(eff_prompt, prompt_ids, continuations)
    per_loop: dict[int, list[float]] = {}
    drift: dict[int, float] = {}

    # Fast path: use CUDAGraphEvalRunner when per-loop trajectory is not requested.
    if not record_loops and backend._graph_runner is not None:
        old_loops = backend.eval_loops
        backend.eval_loops = loops
        try:
            g_full = backend._score_continuations_cuda_graph(prompt_ids, cont_id_lists, enc_mem)
            g_first = backend._score_continuations_cuda_graph(
                prompt_ids, [[ids[0]] for ids in cont_id_lists], enc_mem
            )
        finally:
            backend.eval_loops = old_loops
        if g_full is not None and g_first is not None:
            return {
                "full_scores": g_full,
                "first_scores": g_first,
                "per_loop_first_scores": per_loop,
                "drift": drift,
                "retrieved_texts": retrieved_texts,
                "evidence_complete": all(f in retrieved_texts for f in facts) if facts else True,
                "n_groups": len(evidence_groups_ids),
            }

    prefix_t, prefix_mask = backend._build_prefix_ids_and_mask(prompt_ids)
    if record_loops:
        rec = sorted({*record_loops, loops})
        logits_map, drift, cache = forward_per_loop_last_logits(
            model,
            prefix_t,
            attention_allow_mask=prefix_mask,
            enc_mem=enc_mem,
            record_loops=rec,
            use_bf16=backend.use_amp_bf16,
            return_cache=True,
        )
        for step in record_loops:
            lp = F.log_softmax(logits_map[step][0], dim=-1)
            per_loop[step] = [float(lp[ids[0]].item()) for ids in cont_id_lists]
        first_lp = F.log_softmax(logits_map[loops][0], dim=-1)
        loops_run = loops
    else:
        with _amp_ctx(backend.device, backend.use_amp_bf16):
            logits, cache, loops_run = model.forward_logits(
                prefix_t,
                num_loops=loops,
                attention_allow_mask=prefix_mask,
                use_cache=True,
                encoded_mem=enc_mem,
            )
        first_lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)

    first_scores = [float(first_lp[ids[0]].item()) for ids in cont_id_lists]
    full_scores = list(first_scores)

    max_tail = max(len(ids) - 1 for ids in cont_id_lists)
    if max_tail > 0 and cache is not None:
        n_choices = len(cont_id_lists)
        tail_inputs = torch.full((n_choices, max_tail), tok.pad_id, dtype=torch.long, device=backend.device)
        for i, ids in enumerate(cont_id_lists):
            tail = ids[:-1]
            if tail:
                tail_inputs[i, : len(tail)] = torch.tensor(tail, dtype=torch.long, device=backend.device)
        with _amp_ctx(backend.device, backend.use_amp_bf16):
            tail_logits, _, _ = model.forward_logits(
                tail_inputs,
                num_loops=loops_run,
                past_cache=cache.expand_batch(n_choices),
                use_cache=False,
                encoded_mem=enc_mem.expand_batch(n_choices) if enc_mem is not None else None,
            )
        tail_lp = F.log_softmax(tail_logits.float(), dim=-1)
        for i, ids in enumerate(cont_id_lists):
            for step_idx in range(len(ids) - 1):
                full_scores[i] += float(tail_lp[i, step_idx, ids[step_idx + 1]].item())

    return {
        "full_scores": full_scores,
        "first_scores": first_scores,
        "per_loop_first_scores": per_loop,
        "drift": drift,
        "retrieved_texts": retrieved_texts,
        "evidence_complete": all(f in retrieved_texts for f in facts) if facts else True,
        "n_groups": len(evidence_groups_ids),
    }


def _pack_spans_batch(
    tok: DevelopmentalTokenizer,
    span_rows: Sequence[Sequence[tuple[int, ...]]],
    *,
    chunk_size: int,
    budget: int,
) -> Any:
    scratch = TokenIdEpisodicStore(max_episodes=max(4, sum(len(r) for r in span_rows) + 4))
    packed = [[[scratch.add_episode("", span) for span in spans]] for spans in span_rows]
    return pack_chunk_episodes(scratch, packed, chunk_size=chunk_size, k_mem=budget, pad_id=tok.pad_id)


@torch.no_grad()
def audit_m9_accounts(
    model: RecursiveSLM,
    tok: DevelopmentalTokenizer,
    device: torch.device,
    *,
    pools: dict[str, list[str]],
    seed: int = 9101,
    groups_per_cell: int = 16,
    record_loops: Sequence[int] = (1, 2, 3, 4, 6, 8),
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Measure M9 token-0 endpoint NLL vs. token-1..23 prose NLL and per-loop margin on held-out accounts."""
    rng = random.Random(seed)
    leak_filter = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
    results: dict[str, Any] = {}

    for pool_name in ("familiar", "fresh"):
        names_pool = pools[pool_name]
        pool_out: dict[str, Any] = {}
        for hops in (1, 2):
            groups_data: list[list[dict[str, Any]]] = []
            for g_idx in range(groups_per_cell):
                names = rng.sample(names_pool, 6)
                order = rng.sample(range(2 * hops), 2 * hops)
                frame = g_idx % len(HEADINGS)
                reverse = g_idx % 2
                style = g_idx % 3
                group = list(variants(names, order, frame, reverse, style))
                foil_pair = sorted({a.path[-1] for a in group})
                if len(foil_pair) != 2:
                    raise ValueError("Expected exactly two balanced endpoints per switch group")
                rows: list[dict[str, Any]] = []
                for acc in group:
                    if not leak_filter.is_safe_document("\n".join((*acc.facts, acc.prefix + " " + acc.text))):
                        raise ValueError("Unsafe diagnostic account")
                    pre_ids = tok.encode(acc.prefix)[-PREFIX:]
                    txt_ids = tok.encode(acc.text)[:TARGET]
                    if len(pre_ids) != PREFIX or len(txt_ids) != TARGET:
                        raise ValueError("Unexpected account token length")
                    true_end = acc.path[-1]
                    foil_end = foil_pair[1] if true_end == foil_pair[0] else foil_pair[0]
                    true_tok = tok.encode(true_end)[0]
                    foil_tok = tok.encode(foil_end)[0]
                    if txt_ids[0] != true_tok:
                        raise ValueError("First target token mismatch")
                    rows.append(
                        {
                            "account": acc,
                            "pre_ids": pre_ids,
                            "txt_ids": txt_ids,
                            "true_tok": true_tok,
                            "foil_tok": foil_tok,
                            "bound_spans": memory_spans(acc, tok.encode, "bound", BUDGET),
                            "roles_spans": memory_spans(acc, tok.encode, "roles", BUDGET),
                        }
                    )
                groups_data.append(rows)

            flat_rows = [r for grp in groups_data for r in grp]
            n_rows = len(flat_rows)
            group_size = 2**hops

            cell_out: dict[str, Any] = {}
            for channel in ("m5_bound", "mem_unpaired", "mem_empty", "text_prefix"):
                if channel == "text_prefix":
                    # Pad/truncate variable prefix lengths to common length inside batch via per-row eval.
                    tok0_nlls: list[float] = []
                    prose_nlls: list[float] = []
                    full_nlls: list[float] = []
                    margins: list[float] = []
                    hits: list[int] = []
                    loop_margins: dict[int, list[float]] = {r: [] for r in record_loops}
                    loop_hits: dict[int, list[int]] = {r: [] for r in record_loops}
                    loop_drifts: dict[int, list[float]] = {r: [] for r in range(1, max(record_loops) + 1)}

                    for row in flat_rows:
                        acc = row["account"]
                        pref_text = " ".join(acc.facts) + " " + acc.prefix
                        p_ids = tok.encode(pref_text)
                        t_ids = row["txt_ids"]
                        w_t = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
                        inputs, labels, allow = prefix_targets(w_t, tok.reg_ids, len(p_ids))
                        with _amp_ctx(device, use_bf16):
                            hidden, _, _ = model.forward_hidden(
                                inputs,
                                num_loops=max(record_loops),
                                attention_allow_mask=allow,
                                checkpoint_loops=False,
                            )
                            logits = model.embedder.project_logits(hidden[:, -TARGET:]).float()
                        per_pos = F.cross_entropy(logits[0], labels[0], reduction="none")
                        tok0_nlls.append(float(per_pos[0].item()))
                        prose_nlls.append(float(per_pos[1:].mean().item()))
                        full_nlls.append(float(per_pos.mean().item()))

                        lp0 = F.log_softmax(logits[0, 0], dim=-1)
                        margin = float((lp0[row["true_tok"]] - lp0[row["foil_tok"]]).item())
                        margins.append(margin)
                        hits.append(int(margin > 0.0))

                        # Per-loop at token-0 prediction position (prefix + reg_ids).
                        p_only = torch.tensor([p_ids + list(tok.reg_ids)], dtype=torch.long, device=device)
                        p_allow = allow[: len(p_ids) + len(tok.reg_ids), : len(p_ids) + len(tok.reg_ids)]
                        l_map, d_map = forward_per_loop_last_logits(
                            model,
                            p_only,
                            attention_allow_mask=p_allow,
                            enc_mem=None,
                            record_loops=record_loops,
                            use_bf16=use_bf16,
                        )
                        for step, step_l in l_map.items():
                            slp = F.log_softmax(step_l[0], dim=-1)
                            sm = float((slp[row["true_tok"]] - slp[row["foil_tok"]]).item())
                            loop_margins[step].append(sm)
                            loop_hits[step].append(int(sm > 0.0))
                        for step, dv in d_map.items():
                            loop_drifts[step].append(dv)
                else:
                    windows_np = np.asarray([r["pre_ids"] + r["txt_ids"] for r in flat_rows], dtype=np.int64)
                    windows_t = torch.tensor(windows_np, dtype=torch.long, device=device)
                    inputs, labels, allow = prefix_targets(windows_t, tok.reg_ids, PREFIX)

                    mem_batch = None
                    if channel == "m5_bound":
                        mem_batch = _pack_spans_batch(
                            tok,
                            [r["bound_spans"] for r in flat_rows],
                            chunk_size=PREFIX + TARGET + len(tok.reg_ids),
                            budget=BUDGET,
                        ).to(device)
                    elif channel == "mem_unpaired":
                        mem_batch = _pack_spans_batch(
                            tok,
                            [r["roles_spans"] for r in flat_rows],
                            chunk_size=PREFIX + TARGET + len(tok.reg_ids),
                            budget=BUDGET,
                        ).to(device)

                    with _amp_ctx(device, use_bf16):
                        hidden, _, _ = model.forward_hidden(
                            inputs,
                            num_loops=max(record_loops),
                            attention_allow_mask=allow,
                            mem_batch=mem_batch,
                            checkpoint_loops=False,
                        )
                        logits = model.embedder.project_logits(hidden[:, -TARGET:]).float()

                    per_pos = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none"
                    )
                    per_pos = per_pos.view(n_rows, TARGET)
                    tok0_nlls = per_pos[:, 0].cpu().tolist()
                    prose_nlls = per_pos[:, 1:].mean(dim=1).cpu().tolist()
                    full_nlls = per_pos.mean(dim=1).cpu().tolist()

                    lp0 = F.log_softmax(logits[:, 0, :], dim=-1)
                    true_t = torch.tensor([r["true_tok"] for r in flat_rows], dtype=torch.long, device=device)
                    foil_t = torch.tensor([r["foil_tok"] for r in flat_rows], dtype=torch.long, device=device)
                    idx_t = torch.arange(n_rows, device=device)
                    m_t = lp0[idx_t, true_t] - lp0[idx_t, foil_t]
                    margins = m_t.cpu().tolist()
                    hits = (m_t > 0.0).int().cpu().tolist()

                    # Per-loop trajectory on prefix + registers.
                    p_len_total = PREFIX + len(tok.reg_ids)
                    p_only = inputs[:, :p_len_total]
                    p_allow = allow[:p_len_total, :p_len_total]
                    enc_mem = None
                    if mem_batch is not None:
                        with _amp_ctx(device, use_bf16):
                            q_ctx = None
                            if model.wm_refiner is not None:
                                q_ctx = model.forward_prelude_hidden(p_only, attention_allow_mask=p_allow).mean(dim=1)
                            enc_mem = model.encode_episodic_memory(mem_batch, query_ctx=q_ctx)
                    l_map, d_map = forward_per_loop_last_logits(
                        model,
                        p_only,
                        attention_allow_mask=p_allow,
                        enc_mem=enc_mem,
                        record_loops=record_loops,
                        use_bf16=use_bf16,
                    )
                    loop_margins = {}
                    loop_hits = {}
                    for step, step_l in l_map.items():
                        slp = F.log_softmax(step_l, dim=-1)
                        sm = slp[idx_t, true_t] - slp[idx_t, foil_t]
                        loop_margins[step] = sm.cpu().tolist()
                        loop_hits[step] = (sm > 0.0).int().cpu().tolist()
                    loop_drifts = {step: [dv] for step, dv in d_map.items()}

                # Group-level complete switch accuracy
                group_all_correct = [
                    int(all(hits[i : i + group_size])) for i in range(0, n_rows, group_size)
                ]
                group_acc = [float(np.mean(hits[i : i + group_size])) for i in range(0, n_rows, group_size)]
                group_margins = [float(np.mean(margins[i : i + group_size])) for i in range(0, n_rows, group_size)]

                cell_out[channel] = {
                    "trials": n_rows,
                    "groups": len(group_all_correct),
                    "tok0_nll": float(np.mean(tok0_nlls)),
                    "prose_nll": float(np.mean(prose_nlls)),
                    "full_nll": float(np.mean(full_nlls)),
                    "endpoint_acc": world_bootstrap_ci(group_acc, seed=seed),
                    "complete_groups": int(sum(group_all_correct)),
                    "complete_group_rate": float(np.mean(group_all_correct)),
                    "margin": world_bootstrap_ci(group_margins, seed=seed),
                    "per_loop": {
                        str(step): {
                            "acc": float(np.mean(loop_hits[step])),
                            "margin": float(np.mean(loop_margins[step])),
                            "drift": float(np.mean(loop_drifts[step])),
                        }
                        for step in record_loops
                    },
                }
            pool_out[f"{hops}_link"] = cell_out
        results[pool_name] = pool_out
    return results


def probe_cue_switching(
    backend: TorchSlmEvalBackend,
    *,
    fresh_pool: Sequence[str],
    seed: int = 9201,
    bound_only: bool = False,
    n_worlds: int = 24,
) -> dict[str, Any]:
    """Experiment A: hold memory fixed, swap immediate vs. derived cue, with frequency and 1-link controls."""
    rng = random.Random(seed)
    worlds: list[dict[str, Any]] = []
    for w_idx in range(n_worlds):
        a, b, c, d, e = rng.sample(list(fresh_pool), 5)
        # Create two counterbalanced role assignments per base world so static priors cancel.
        for swap_bc in (False, True):
            mid, end = (c, b) if swap_bc else (b, c)
            flip_fact_order = bool((w_idx + int(swap_bc)) % 2)
            flip_choice_order = bool(w_idx % 2)
            choices = [end, mid] if flip_choice_order else [mid, end]
            mid_idx = choices.index(mid)
            end_idx = choices.index(end)
            worlds.append(
                {
                    "world_id": w_idx,
                    "a": a,
                    "mid": mid,
                    "end": end,
                    "d": d,
                    "e": e,
                    "choices": choices,
                    "mid_idx": mid_idx,
                    "end_idx": end_idx,
                    "flip_fact_order": flip_fact_order,
                }
            )

    def _run_condition(
        condition_name: str,
        channel: str,
        build_spec,
    ) -> dict[str, Any]:
        world_pair_hits: list[float] = []
        world_imm_hits: list[float] = []
        world_der_hits: list[float] = []
        world_der_mid: list[float] = []
        world_imm_margin_first: list[float] = []
        world_der_margin_first: list[float] = []
        world_imm_margin_full: list[float] = []
        world_der_margin_full: list[float] = []
        loop_der_mid: dict[int, list[int]] = {r: [] for r in (1, 2, 4, 8)}
        loop_der_margin: dict[int, list[float]] = {r: [] for r in (1, 2, 4, 8)}
        loop_imm_margin: dict[int, list[float]] = {r: [] for r in (1, 2, 4, 8)}

        # Group by base world_id so bootstrap resamples whole worlds.
        by_world: dict[int, list[dict[str, Any]]] = {}
        for w in worlds:
            by_world.setdefault(w["world_id"], []).append(w)

        total_trials = 0
        imm_correct_n = 0
        der_correct_n = 0
        der_mid_n = 0
        pair_correct_n = 0
        first_tok_pair_n = 0

        for _, subworlds in sorted(by_world.items()):
            w_p, w_i, w_d, w_dm = [], [], [], []
            w_im1, w_dm1, w_imf, w_dmf = [], [], [], []
            for w in subworlds:
                facts, imm_prompt, der_prompt, boundary = build_spec(w)
                rec_loops = (1, 2, 4, 8) if channel != "empty" else ()
                res_imm = score_prompt_choices(
                    backend,
                    imm_prompt,
                    w["choices"],
                    boundary=boundary,
                    facts=facts,
                    channel=channel,
                    record_loops=rec_loops,
                )
                res_der = score_prompt_choices(
                    backend,
                    der_prompt,
                    w["choices"],
                    boundary=boundary,
                    facts=facts,
                    channel=channel,
                    record_loops=rec_loops,
                )
                mid_i, end_i = w["mid_idx"], w["end_idx"]

                imm_hit_full = int(int(np.argmax(res_imm["full_scores"])) == mid_i)
                der_hit_full = int(int(np.argmax(res_der["full_scores"])) == end_i)
                der_chose_mid = int(int(np.argmax(res_der["full_scores"])) == mid_i)
                pair_hit = int(imm_hit_full and der_hit_full)

                imm_hit_first = int(int(np.argmax(res_imm["first_scores"])) == mid_i)
                der_hit_first = int(int(np.argmax(res_der["first_scores"])) == end_i)
                first_tok_pair_n += int(imm_hit_first and der_hit_first)

                imm_m_full = res_imm["full_scores"][mid_i] - res_imm["full_scores"][end_i]
                der_m_full = res_der["full_scores"][end_i] - res_der["full_scores"][mid_i]
                imm_m_first = res_imm["first_scores"][mid_i] - res_imm["first_scores"][end_i]
                der_m_first = res_der["first_scores"][end_i] - res_der["first_scores"][mid_i]

                if rec_loops:
                    for step in rec_loops:
                        s_imm = res_imm["per_loop_first_scores"][step]
                        s_der = res_der["per_loop_first_scores"][step]
                        loop_imm_margin[step].append(s_imm[mid_i] - s_imm[end_i])
                        loop_der_margin[step].append(s_der[end_i] - s_der[mid_i])
                        loop_der_mid[step].append(int(s_der[mid_i] > s_der[end_i]))

                total_trials += 1
                imm_correct_n += imm_hit_full
                der_correct_n += der_hit_full
                der_mid_n += der_chose_mid
                pair_correct_n += pair_hit

                w_p.append(pair_hit)
                w_i.append(imm_hit_full)
                w_d.append(der_hit_full)
                w_dm.append(der_chose_mid)
                w_im1.append(imm_m_first)
                w_dm1.append(der_m_first)
                w_imf.append(imm_m_full)
                w_dmf.append(der_m_full)

            world_pair_hits.append(float(np.mean(w_p)))
            world_imm_hits.append(float(np.mean(w_i)))
            world_der_hits.append(float(np.mean(w_d)))
            world_der_mid.append(float(np.mean(w_dm)))
            world_imm_margin_first.append(float(np.mean(w_im1)))
            world_der_margin_first.append(float(np.mean(w_dm1)))
            world_imm_margin_full.append(float(np.mean(w_imf)))
            world_der_margin_full.append(float(np.mean(w_dmf)))

        return {
            "condition": condition_name,
            "channel": channel,
            "pairs": total_trials,
            "immediate_correct": imm_correct_n,
            "derived_correct": der_correct_n,
            "derived_chose_middle": der_mid_n,
            "complete_cue_pairs_full": pair_correct_n,
            "complete_cue_pairs_first_tok": first_tok_pair_n,
            "immediate_acc": world_bootstrap_ci(world_imm_hits, seed=seed),
            "derived_acc": world_bootstrap_ci(world_der_hits, seed=seed),
            "derived_middle_rate": world_bootstrap_ci(world_der_mid, seed=seed),
            "complete_pair_rate": world_bootstrap_ci(world_pair_hits, seed=seed),
            "margin_immediate_full": world_bootstrap_ci(world_imm_margin_full, seed=seed),
            "margin_derived_full": world_bootstrap_ci(world_der_margin_full, seed=seed),
            "margin_immediate_first": world_bootstrap_ci(world_imm_margin_first, seed=seed),
            "margin_derived_first": world_bootstrap_ci(world_der_margin_first, seed=seed),
            "per_loop": {
                str(step): {
                    "imm_margin": float(np.mean(loop_imm_margin[step])),
                    "der_margin": float(np.mean(loop_der_margin[step])),
                    "der_middle_rate": float(np.mean(loop_der_mid[step])),
                }
                for step in (1, 2, 4, 8)
                if loop_imm_margin[step]
            },
        }

    def opp_base(w):
        f1 = f"{w['a']} is the opposite of {w['mid']}."
        f2 = f"{w['mid']} is the opposite of {w['end']}."
        facts = [f2, f1] if w["flip_fact_order"] else [f1, f2]
        return (
            facts,
            f"Question: Which word is the opposite of {w['a']}?\nAnswer:",
            f"Question: Which word means the same as {w['a']}?\nAnswer:",
            "\n",
        )

    def opp_freq_equalized(w):
        f1 = f"{w['a']} is the opposite of {w['mid']}."
        f2 = f"{w['mid']} is the opposite of {w['end']}."
        # Extra unrelated mention of end so mid and end both appear exactly twice.
        f3 = f"{w['end']} is near {w['d']}."
        facts = [f2, f3, f1] if w["flip_fact_order"] else [f1, f2, f3]
        return (
            facts,
            f"Question: Which word is the opposite of {w['a']}?\nAnswer:",
            f"Question: Which word means the same as {w['a']}?\nAnswer:",
            "\n",
        )

    def opp_end_more_frequent(w):
        f1 = f"{w['a']} is the opposite of {w['mid']}."
        f2 = f"{w['mid']} is the opposite of {w['end']}."
        f3 = f"{w['end']} is near {w['d']}."
        f4 = f"{w['end']} is near {w['e']}."
        facts = [f3, f2, f1, f4] if w["flip_fact_order"] else [f1, f4, f2, f3]
        return (
            facts,
            f"Question: Which word is the opposite of {w['a']}?\nAnswer:",
            f"Question: Which word means the same as {w['a']}?\nAnswer:",
            "\n",
        )

    def opp_one_link_comprehension(w):
        # 1-link cue check: both candidates are direct 1-hop neighbors of anchor a, under different relations!
        f1 = f"{w['a']} is the opposite of {w['mid']}."
        f2 = f"{w['a']} means the same as {w['end']}."
        facts = [f2, f1] if w["flip_fact_order"] else [f1, f2]
        return (
            facts,
            f"Question: Which word is the opposite of {w['a']}?\nAnswer:",
            f"Question: Which word means the same as {w['a']}?\nAnswer:",
            "\n",
        )

    def temporal_cue(w):
        f1 = f"{w['a']} comes before {w['mid']}."
        f2 = f"{w['mid']} comes before {w['end']}."
        facts = [f2, f1] if w["flip_fact_order"] else [f1, f2]
        return (
            facts,
            f"Question: Which comes right after {w['a']}?\nAnswer:",
            f"Question: Which comes last after {w['a']}?\nAnswer:",
            "\n",
        )

    def temporal_one_link_direction(w):
        # 1-link directional cue check on identical word order: a comes before mid; end comes before a.
        f1 = f"{w['a']} comes before {w['mid']}."
        f2 = f"{w['end']} comes before {w['a']}."
        facts = [f2, f1] if w["flip_fact_order"] else [f1, f2]
        return (
            facts,
            f"Question: Which comes after {w['a']}?\nAnswer:",
            f"Question: Which comes before {w['a']}?\nAnswer:",
            "\n",
        )

    specs = [
        ("opp_1link_comprehension", opp_one_link_comprehension),
        ("opp_2link_base", opp_base),
        ("opp_2link_freq_equal", opp_freq_equalized),
        ("opp_2link_end_more_freq", opp_end_more_frequent),
        ("temporal_1link_direction", temporal_one_link_direction),
        ("temporal_2link_imm_vs_final", temporal_cue),
    ]

    output: dict[str, Any] = {}
    for cond_name, spec_fn in specs:
        output[cond_name] = {}
        for channel in (("m5_bound",) if bound_only else ("m5_bound", "text_prefix", "empty")):
            output[cond_name][channel] = _run_condition(cond_name, channel, spec_fn)
    return output


def probe_link_and_channel(
    backend: TorchSlmEvalBackend,
    *,
    fresh_pool: Sequence[str],
    seed: int = 9301,
    bound_only: bool = False,
    n_worlds: int = 16,
) -> dict[str, Any]:
    """Hold cue fixed, swap link 1 and link 2 independently across channels and relabeling."""
    rng = random.Random(seed)
    base_worlds: list[dict[str, Any]] = []
    for w_idx in range(n_worlds):
        # 6 core entities + 6 extra entities for unrelated distractors
        picked = rng.sample(list(fresh_pool), 12)
        core = picked[:6]
        relabeled = rng.sample([w for w in fresh_pool if w not in core], 6)
        extra = picked[6:]
        order = rng.sample(range(4), 4)
        base_worlds.append({"id": w_idx, "core": core, "relabeled": relabeled, "extra": extra, "order": order})

    def _build_switch_cube(words: Sequence[str], order: Sequence[int], family: str, direction: str):
        a, d, b, e, c, f = words
        mids = (b, e)
        ends = (c, f)

        def _fact(x: str, y: str) -> str:
            if family == "temporal":
                if direction == "before":
                    x, y = y, x
                return f"{x} comes before {y}."
            return f"{x} is the opposite of {y}."

        cube = []
        for i in (0, 1):
            for j in (0, 1):
                raw = [_fact(a, mids[i]), _fact(d, mids[1 - i]), _fact(b, ends[j]), _fact(e, ends[1 - j])]
                facts = [raw[k] for k in order]
                # Keep option order fixed [c, f]; target flips on either link swap.
                target = i ^ j
                cube.append(
                    {
                        "i": i,
                        "j": j,
                        "facts": facts,
                        "fact1_only": [raw[0], raw[1]],
                        "fact2_only": [raw[2], raw[3]],
                        "target": target,
                    }
                )
        if family == "temporal":
            prompt = f"Question: Which comes {direction} {a}?\nAnswer:"
        else:
            prompt = f"Question: Which word means the same as {a}?\nAnswer:"
        return prompt, [c, f], cube

    def _eval_family(
        family: str, direction: str, channels: Sequence[str], *, use_relabel: bool = False
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ch in (("m5_bound",) if bound_only else channels):
            world_acc: list[float] = []
            world_all4: list[float] = []
            world_margins_full: list[float] = []
            world_margins_first: list[float] = []
            swaps_total = 0
            swaps_changed = 0
            swaps_both_correct = 0
            ev_complete = 0
            trials_total = 0

            for bw in base_worlds:
                words = bw["relabeled"] if use_relabel else bw["core"]
                prompt, options, cube = _build_switch_cube(words, bw["order"], family, direction)
                ex = bw["extra"]
                distractors = [
                    f"{ex[0]} is near {ex[1]}.",
                    f"{ex[2]} is near {ex[3]}.",
                    f"{ex[4]} is near {ex[5]}.",
                    f"{ex[1]} is near {ex[4]}.",
                ]
                hits_full: list[int] = []
                w_m_full: list[float] = []
                w_m_first: list[float] = []
                for variant in cube:
                    if ch == "fact1_only":
                        use_facts, eff_ch = variant["fact1_only"], "m5_bound"
                    elif ch == "fact2_only":
                        use_facts, eff_ch = variant["fact2_only"], "m5_bound"
                    else:
                        use_facts, eff_ch = variant["facts"], ch
                    res = score_prompt_choices(
                        backend,
                        prompt,
                        options,
                        boundary="\n",
                        facts=use_facts,
                        channel=eff_ch,
                        distractors=distractors,
                        record_loops=(),
                    )
                    tgt = variant["target"]
                    foil = 1 - tgt
                    hits_full.append(int(int(np.argmax(res["full_scores"])) == tgt))
                    w_m_full.append(res["full_scores"][tgt] - res["full_scores"][foil])
                    w_m_first.append(res["first_scores"][tgt] - res["first_scores"][foil])
                    ev_complete += int(res["evidence_complete"])
                    trials_total += 1

                # Pairwise swap sensitivity across the 4-variant cube
                for bit in (1, 2):
                    for idx in range(4):
                        if not (idx & bit):
                            swaps_total += 1
                            swaps_both_correct += int(hits_full[idx] and hits_full[idx ^ bit])
                            swaps_changed += int(hits_full[idx] == hits_full[idx ^ bit])

                world_acc.append(float(np.mean(hits_full)))
                world_all4.append(float(int(all(hits_full))))
                world_margins_full.append(float(np.mean(w_m_full)))
                world_margins_first.append(float(np.mean(w_m_first)))

            out[ch] = {
                "trials": trials_total,
                "groups": len(base_worlds),
                "acc": world_bootstrap_ci(world_acc, seed=seed),
                "complete_groups": int(sum(world_all4)),
                "complete_group_rate": float(np.mean(world_all4)),
                "swaps_total": swaps_total,
                "swaps_changed": swaps_changed,
                "swaps_both_correct": swaps_both_correct,
                "evidence_complete_rate": ev_complete / max(1, trials_total),
                "margin_full": world_bootstrap_ci(world_margins_full, seed=seed),
                "margin_first": world_bootstrap_ci(world_margins_first, seed=seed),
            }
        return out

    all_channels = (
        "empty",
        "fact1_only",
        "fact2_only",
        "m5_bound",
        "m5_with_distractors",
        "ordinary_retrieval",
        "text_prefix",
    )
    return {
        "temporal_after": _eval_family("temporal", "after", all_channels),
        "temporal_before": _eval_family("temporal", "before", ("empty", "m5_bound", "text_prefix")),
        "temporal_after_relabeled": _eval_family("temporal", "after", ("m5_bound", "text_prefix"), use_relabel=True),
        "opposition_coord": _eval_family("opposition", "same", all_channels),
    }


def probe_bridge_linking(
    backend: TorchSlmEvalBackend,
    *,
    fresh_pool: Sequence[str],
    seed: int = 9401,
    n_worlds: int = 24,
) -> dict[str, Any]:
    """Experiment B (Miconi & Kay): add, replace, and remove a single bridge between chains with frozen weights."""
    rng = random.Random(seed)
    worlds = [rng.sample(list(fresh_pool), 8) for _ in range(n_worlds)]

    out: dict[str, Any] = {}
    for channel in ("m5_bound", "ordinary_retrieval", "text_prefix"):
        # Track affected near (a -> {d, x}), affected far (a -> {e, y}, absent from bridge!),
        # and unaffected local queries (a -> {b, d}, d -> {e, y}).
        near_swings: list[float] = []
        far_swings: list[float] = []
        near_both_right: list[int] = []
        far_both_right: list[int] = []
        near_no_bridge_pref: list[float] = []
        far_no_bridge_pref: list[float] = []
        near_rollback_err: list[float] = []
        far_rollback_err: list[float] = []
        unaff_before: list[int] = []
        unaff_after: list[int] = []
        complete_ev_b1: list[int] = []

        for w in worlds:
            # L0: a -> b -> c ; L1: d -> e ; L2: x -> y ; u = unrelated foil for unaffected check
            a, b, c, d, e, x, y, u = w
            base_facts = [
                f"{a} comes before {b}.",
                f"{b} comes before {c}.",
                f"{d} comes before {e}.",
                f"{x} comes before {y}.",
            ]
            bridge_1 = f"{c} comes before {d}."
            bridge_2 = f"{c} comes before {x}."
            distractors = [f"{u} is near {b}."] if channel == "ordinary_retrieval" else []

            q_a = f"Question: Which comes after {a}?\nAnswer:"
            q_d = f"Question: Which comes after {d}?\nAnswer:"

            def _pref(facts: Sequence[str], prompt: str, opt0: str, opt1: str) -> tuple[float, bool]:
                res = score_prompt_choices(
                    backend,
                    prompt,
                    [opt0, opt1],
                    boundary="\n",
                    facts=facts,
                    channel=channel,
                    distractors=distractors,
                    record_loops=(),
                )
                return float(res["full_scores"][0] - res["full_scores"][1]), bool(res["evidence_complete"])

            # Phase 0: No bridge
            p0_near, _ = _pref(base_facts, q_a, d, x)
            p0_far, _ = _pref(base_facts, q_a, e, y)
            p0_unaff_a, _ = _pref(base_facts, q_a, b, u)
            p0_unaff_d, _ = _pref(base_facts, q_d, e, y)

            # Phase 1: Add bridge c -> d (links a to d and e)
            facts_b1 = [*base_facts, bridge_1]
            p1_near, ev1 = _pref(facts_b1, q_a, d, x)
            p1_far, _ = _pref(facts_b1, q_a, e, y)
            p1_unaff_a, _ = _pref(facts_b1, q_a, b, u)
            p1_unaff_d, _ = _pref(facts_b1, q_d, e, y)

            # Phase 2: Replace bridge with c -> x (links a to x and y)
            facts_b2 = [*base_facts, bridge_2]
            p2_near, _ = _pref(facts_b2, q_a, d, x)
            p2_far, _ = _pref(facts_b2, q_a, e, y)

            # Phase 3: Remove bridge (rollback to base_facts)
            p3_near, _ = _pref(base_facts, q_a, d, x)
            p3_far, _ = _pref(base_facts, q_a, e, y)

            near_no_bridge_pref.append(p0_near)
            far_no_bridge_pref.append(p0_far)
            near_swings.append(p1_near - p2_near)
            far_swings.append(p1_far - p2_far)
            near_both_right.append(int(p1_near > 0.0 and p2_near < 0.0))
            far_both_right.append(int(p1_far > 0.0 and p2_far < 0.0))
            near_rollback_err.append(abs(p3_near - p0_near))
            far_rollback_err.append(abs(p3_far - p0_far))
            unaff_before.append(int(p0_unaff_a > 0.0) + int(p0_unaff_d > 0.0))
            unaff_after.append(int(p1_unaff_a > 0.0) + int(p1_unaff_d > 0.0))
            complete_ev_b1.append(int(ev1))

        out[channel] = {
            "worlds": n_worlds,
            "bridge_near_swing": world_bootstrap_ci(near_swings, seed=seed),
            "bridge_far_swing": world_bootstrap_ci(far_swings, seed=seed),
            "bridge_near_both_right": int(sum(near_both_right)),
            "bridge_near_both_rate": float(np.mean(near_both_right)),
            "bridge_far_both_right": int(sum(far_both_right)),
            "bridge_far_both_rate": float(np.mean(far_both_right)),
            "no_bridge_near_pref": world_bootstrap_ci(near_no_bridge_pref, seed=seed),
            "no_bridge_far_pref": world_bootstrap_ci(far_no_bridge_pref, seed=seed),
            "rollback_max_abs_diff": float(max(max(near_rollback_err), max(far_rollback_err))),
            "unaffected_acc_before": float(sum(unaff_before) / (2 * n_worlds)),
            "unaffected_acc_with_bridge": float(sum(unaff_after) / (2 * n_worlds)),
            "bridge1_evidence_complete_rate": float(np.mean(complete_ev_b1)),
        }
    return out


def run_suite_for_checkpoint(
    name: str,
    run_dir: Path,
    tok: DevelopmentalTokenizer,
    pools: dict[str, list[str]],
    *,
    device: str = "cuda",
    fast: bool = False,
) -> dict[str, Any]:
    ckpt_path = run_dir / "checkpoint_final.pt"
    model, _ = load_checkpoint_model(ckpt_path, device=device)
    assert isinstance(model, RecursiveSLM)
    dev = torch.device(device)
    backend = TorchSlmEvalBackend(
        model,
        tok,
        device=dev,
        eval_loops=8,
        use_cuda_graph=(dev.type == "cuda"),
        bind_evidence=True,
    )
    n_acct = 4 if fast else 16
    n_cue = 6 if fast else 16
    n_link = 4 if fast else 16
    n_bridge = 6 if fast else 16

    m9_audit = audit_m9_accounts(model, tok, dev, pools=pools, groups_per_cell=n_acct)
    print(f"  {name}: audit done", flush=True)
    cue_res = probe_cue_switching(backend, fresh_pool=pools["fresh"], n_worlds=n_cue)
    print(f"  {name}: cue_switching done", flush=True)
    link_res = probe_link_and_channel(backend, fresh_pool=pools["fresh"], n_worlds=n_link)
    print(f"  {name}: link_and_channel done", flush=True)
    bridge_res = probe_bridge_linking(backend, fresh_pool=pools["fresh"], n_worlds=n_bridge)
    print(f"  {name}: bridge_linking done", flush=True)

    del backend, model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "run": run_dir.name,
        "checkpoint_sha256": sha(ckpt_path),
        "m9_account_audit": m9_audit,
        "cue_switching": cue_res,
        "link_and_channel": link_res,
        "bridge_linking": bridge_res,
    }


def _fmt_summary(report: dict[str, Any]) -> str:
    lines: list[str] = ["=== M10 Zero-Retraining Diagnostic Summary ==="]
    for name, data in report["checkpoints"].items():
        lines.append(f"\n[{name}] ({data['run']})")
        aud = data["m9_account_audit"]
        for pool in ("familiar", "fresh"):
            for hop in ("1_link", "2_link"):
                row_parts = []
                for ch in ("m5_bound", "mem_unpaired", "mem_empty", "text_prefix"):
                    c = aud[pool][hop][ch]
                    row_parts.append(
                        f"{ch}: tok0={c['tok0_nll']:.3f} acc={c['endpoint_acc']['mean']:.3f} "
                        f"all={c['complete_groups']}/{c['groups']} m={c['margin']['mean']:+.3f}"
                    )
                lines.append(f"  audit {pool:8s} {hop}: " + " | ".join(row_parts))
        cue = data["cue_switching"]
        for cond in (
            "opp_1link_comprehension",
            "opp_2link_base",
            "opp_2link_freq_equal",
            "temporal_1link_direction",
            "temporal_2link_imm_vs_final",
        ):
            parts = []
            for ch in ("m5_bound", "text_prefix"):
                c = cue[cond][ch]
                parts.append(
                    f"{ch}: imm={c['immediate_correct']}/{c['pairs']} der={c['derived_correct']}/{c['pairs']} "
                    f"mid={c['derived_chose_middle']}/{c['pairs']} pair={c['complete_cue_pairs_full']}/{c['pairs']}"
                )
            lines.append(f"  cue {cond:28s}: " + " | ".join(parts))
        lnk = data["link_and_channel"]["temporal_after"]
        l_parts = [
            f"{ch}: acc={lnk[ch]['acc']['mean']:.3f} all4={lnk[ch]['complete_groups']}/{lnk[ch]['groups']} "
            f"m={lnk[ch]['margin_full']['mean']:+.3f}"
            for ch in ("empty", "fact1_only", "fact2_only", "m5_bound", "ordinary_retrieval", "text_prefix")
        ]
        lines.append("  link temporal_after: " + " | ".join(l_parts))
        br = data["bridge_linking"]
        b_parts = [
            f"{ch}: near={br[ch]['bridge_near_swing']['mean']:+.3f}"
            f"({br[ch]['bridge_near_both_right']}/{br[ch]['worlds']}) "
            f"far={br[ch]['bridge_far_swing']['mean']:+.3f}"
            f"({br[ch]['bridge_far_both_right']}/{br[ch]['worlds']})"
            for ch in ("m5_bound", "ordinary_retrieval", "text_prefix")
        ]
        lines.append("  bridge linking: " + " | ".join(b_parts))
    return "\n".join(lines)


def main() -> None:
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--arms",
        nargs="*",
        choices=list(M9_RUNS.keys()),
        default=["before", "integrated", "roles", "bound"],
    )
    ap.add_argument(
        "--extra-run",
        action="append",
        default=[],
        help="Additional name=path run directory to evaluate (repeatable)",
    )
    ap.add_argument("--output", type=Path, default=Path("runs/m10_diagnostics/m10_diagnostics.json"))
    ap.add_argument("--fast", action="store_true", help="Reduced world counts for smoke testing")
    args = ap.parse_args()

    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    pools = select_screened_pools(tok)
    report: dict[str, Any] = {
        "device": args.device,
        "fast": args.fast,
        "tokenizer_sha256": sha(SHARDS / "tokenizer.json"),
        "pools": {
            "familiar_count": len(pools["familiar"]),
            "fresh_count": len(pools["fresh"]),
            "fresh": pools["fresh"],
        },
        "checkpoints": {},
    }
    run_map: dict[str, Path] = {name: M9_RUNS[name] for name in args.arms}
    for spec in args.extra_run:
        if "=" not in spec:
            ap.error(f"Expected --extra-run name=path, got {spec!r}")
        k, v = spec.split("=", 1)
        run_map[k.strip()] = Path(v.strip())
    for name, run_dir in run_map.items():
        print(f"Running M10 diagnostics on {name} ({run_dir})...", flush=True)
        report["checkpoints"][name] = run_suite_for_checkpoint(
            name, run_dir, tok, pools, device=args.device, fast=args.fast
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(_fmt_summary(report), flush=True)
    print(f"\nSaved full JSON report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
