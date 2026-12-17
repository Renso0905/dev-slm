"""PyTorch SlmEvalBackend connecting M0 Dense and M1/M2/M3 Recursive SLMs to unmodified entailment-lab."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dev_slm.config import DenseBaselineConfig, RecursiveSlmConfig
from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.memory import TokenIdEpisodicStore, extract_index_terms, pack_chunk_episodes
from dev_slm.memory.association import AssociationGraph, evidence_groups, pack_bound_evidence
from dev_slm.model import (
    CUDAGraphEvalRunner,
    DenseBaselineLM,
    DenseKVCache,
    EncodedEpisodicMemory,
    RecursiveKVCache,
    RecursiveSLM,
)
from dev_slm.model.layers import allow_mask_to_additive
from dev_slm.tokenizer import DevelopmentalTokenizer

_BOILERPLATE_PHRASE_RE = re.compile(
    r"\b("
    r"find the uppercase letter for|find the lowercase letter for|find the spoken name for|"
    r"which letter matches|what letter matches|choose the matching|select the matching|"
    r"which word matches|which item belongs|which one is|what comes next|answer with one word"
    r")\b",
    re.IGNORECASE,
)


def _expand_dense_cache(cache: DenseKVCache, batch_size: int) -> DenseKVCache:
    return [(k.expand(batch_size, -1, -1, -1), v.expand(batch_size, -1, -1, -1)) for k, v in cache]


def extract_episodic_query_text(prompt_text: str, *, max_chars: int = 240) -> str:
    """Extract a clean, entity-focused retrieval query from the active prompt block.

    Strips few-shot preamble, ARRAY:/ANSWER: distractor blocks, and TASK:/FRAME:/RELATION:
    boilerplate headers so BM25/dense queries target the actual SAMPLE entity (boosted 3x),
    PREMISE entities, or CUE/QUESTION/PASSAGE content terms.
    """
    text = prompt_text.strip()
    if not text:
        return ""
    if "\n\n" in text:
        text = text.rsplit("\n\n", 1)[-1].strip()
    for marker in ("\nARRAY:", "ARRAY:", "\nANSWER:", "ANSWER:"):
        idx = text.find(marker)
        if idx != -1:
            head = text[:idx].strip()
            if head:
                text = head
            break

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sample_vals: list[str] = []
    premise_vals: list[str] = []
    content_vals: list[str] = []
    has_structured_header = False

    for ln in lines:
        upper = ln.upper()
        if upper.startswith(("TASK:", "FRAME:", "RELATION:", "ARRAY:", "ANSWER:", "CHOICES:", "OPTIONS:")):
            has_structured_header = True
            continue
        if upper.startswith("SAMPLE:"):
            has_structured_header = True
            val = ln.split(":", 1)[1].strip()
            if val:
                sample_vals.append(val)
            continue
        if upper.startswith(("PREMISE:", "PREMISES:", "FACT:", "FACTS:")):
            has_structured_header = True
            val = ln.split(":", 1)[1].strip()
            if val:
                premise_vals.append(val)
            continue
        if upper.startswith(("CUE:", "PROMPT:", "QUESTION:", "PASSAGE:", "SPOKEN:", "LETTER:")):
            has_structured_header = True
            val = ln.split(":", 1)[1].strip()
            val = _BOILERPLATE_PHRASE_RE.sub(" ", val).strip(" :?.!,")
            if val:
                content_vals.append(val)
            continue
        cleaned = _BOILERPLATE_PHRASE_RE.sub(" ", ln).strip()
        if cleaned:
            content_vals.append(cleaned)

    if sample_vals:
        sample_parts = [f"SAMPLE: {v} {v} {v}" for v in sample_vals]
        premise_parts = [f"PREMISE: {v}" for v in premise_vals]
        parts = [*premise_parts, *sample_parts]
        out = " ".join(parts).strip()
    elif has_structured_header:
        premise_parts = [f"PREMISE: {v}" for v in premise_vals]
        out = " ".join([*premise_parts, *content_vals]).strip()
    else:
        out = " ".join(content_vals).strip() or text

    out = re.sub(r"\s+", " ", out).strip()
    if len(out) > max_chars:
        out = out[-max_chars:].strip()
    return out


def load_checkpoint_model(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[DenseBaselineLM | RecursiveSLM, dict[str, Any]]:
    """Load any M0 / M1 / M2 / M3 checkpoint with automatic config reconstruction."""
    from dev_slm.train.trainer import build_model_from_tier

    dev = torch.device(device)
    ckpt: dict[str, Any] = torch.load(Path(checkpoint_path), map_location=dev, weights_only=False)
    state = ckpt["model_state_dict"]
    arch = str(ckpt.get("arch", "m1")).lower()
    tier = str(ckpt.get("tier", "2M"))

    model_cfg_dict = ckpt.get("model_cfg")
    if isinstance(model_cfg_dict, dict):
        if arch == "m0":
            model: DenseBaselineLM | RecursiveSLM = DenseBaselineLM(DenseBaselineConfig(**model_cfg_dict))
        else:
            model = RecursiveSLM(RecursiveSlmConfig(**model_cfg_dict))
    else:
        use_null_mem_bias = "null_mem_bias" in state
        use_reg_jepa = "jepa_pred.weight" in state
        model = build_model_from_tier(
            arch,
            tier,
            use_null_mem_bias=use_null_mem_bias,
            use_reg_jepa=use_reg_jepa,
        )

    model.load_state_dict(state, strict=True)
    model.to(dev)
    model.eval()
    return model, ckpt


def _sample_next_token(logits: torch.Tensor, *, temperature: float = 0.0, top_k: int = 0) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    scaled = logits.float() / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, k=top_k)
        cutoff = vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)
    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class TorchSlmEvalBackend:
    """Evaluates any DenseBaselineLM (M0) or RecursiveSLM (M1/M2/M3) via Stage 1 Mode B/A adapters.

    Enforces v1.2/v1.3 invariants:
    - Prefix-LM prompt prefill (`0..P-1` bidirectional + `<reg_0..3>` causal).
    - Synchronous prompt prefill to `R_stop` with shared KV cache broadcast across all choices
      at identical loop depth `R_stop`.
    - Exact unnormalized chain-rule log-probability sum over full candidate + boundary tokens.
    - Hybrid BM25 + live dense query retrieval + cumulative multi-hop expansion (for R >= 4).
    - Prelude semantic layer pooling (`embed_layer="prelude"`) for contextual sorting/clustering.
    """

    def __init__(
        self,
        model: DenseBaselineLM | RecursiveSLM,
        tokenizer: DevelopmentalTokenizer,
        *,
        device: torch.device | str | None = None,
        eval_loops: int | None = None,
        adaptive_eps: float | None = None,
        use_prefix_lm: bool = True,
        use_amp_bf16: bool = True,
        use_cuda_graph: bool = True,
        episodic_store: TokenIdEpisodicStore | None = None,
        mem_bm25_weight: float = 0.6,
        mem_k_tokens: int = 96,
        embed_layer: str = "prelude",
        use_dense_retrieval: bool = True,
        use_cumulative_multihop: bool = True,
        associative_retrieval: bool = False,
        bind_evidence: bool = False,
    ) -> None:
        if embed_layer not in ("prelude", "coda"):
            raise ValueError(f"embed_layer must be 'prelude' or 'coda', got '{embed_layer}'")
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.eval_loops = eval_loops
        self.adaptive_eps = adaptive_eps
        self.use_prefix_lm = use_prefix_lm
        self.use_amp_bf16 = use_amp_bf16 and self.device.type == "cuda"
        self.use_cuda_graph = (
            use_cuda_graph and isinstance(model, RecursiveSLM) and not model.cfg.unified and self.device.type == "cuda"
        )
        self.copy_trace = []
        self._passage = None
        self.episodic_store = episodic_store
        self.mem_bm25_weight = mem_bm25_weight
        self.mem_k_tokens = mem_k_tokens
        self.embed_layer = embed_layer
        self.use_dense_retrieval = use_dense_retrieval
        self.use_cumulative_multihop = use_cumulative_multihop
        self.associative_retrieval = associative_retrieval
        self.bind_evidence = bind_evidence
        self._association: AssociationGraph | None = None
        self.last_evidence_groups: list[list[int]] = []
        self._history_cache: RecursiveKVCache | None = None
        self.last_loops_run: int = 0
        self.last_query_text: str = ""
        self.last_retrieved_episodes: list[dict[str, object]] = []

        self.model.eval()
        if isinstance(self.model, RecursiveSLM):
            self.model.core.merge_entry_lora_for_inference()
        self._graph_runner: CUDAGraphEvalRunner | None = (
            CUDAGraphEvalRunner(
                self.model,
                dtype=torch.bfloat16 if self.use_amp_bf16 else torch.float32,
            )
            if self.use_cuda_graph and isinstance(self.model, RecursiveSLM)
            else None
        )

    def _compute_dense_query(self, prompt_ids: list[int]) -> np.ndarray | None:
        if (
            not self.use_dense_retrieval
            or not isinstance(self.model, RecursiveSLM)
            or not self.model.cfg.use_episodic_memory
            or self.episodic_store is None
            or self.episodic_store.num_dense_keys == 0
        ):
            return None
        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
        with self._amp_ctx():
            q_vec = self.model.encode_query_vector(prefix_t, attention_allow_mask=prefix_mask)
        return q_vec[0].cpu().numpy()

    @contextmanager
    def visible_passage(self, token_ids, visible, *, record_id=0, version=0):
        """Use a visible original passage as the bounded source for this read only.

        The caller marks text positions explicitly. Instructions, demonstrations and
        answer fields must be false. Remove hidden positions before contextualization.
        """
        if not isinstance(self.model, RecursiveSLM) or not self.model.cfg.unified:
            raise ValueError("Visible copy sources require the unified tier")
        entries = [(i, t) for i, (t, show) in enumerate(zip(token_ids, visible, strict=True)) if show]
        entries = entries[:self.mem_k_tokens]
        previous = self._passage
        self._passage = (entries, record_id, version)
        try:
            yield
        finally:
            self._passage = previous

    def _encode_prompt_episodic_memory(
        self, prompt_ids: list[int], prompt_text: str | None = None
    ) -> EncodedEpisodicMemory | None:
        self.last_query_text = ""
        self.last_retrieved_episodes = []
        self.last_evidence_groups = []
        if self._passage is not None:
            entries, record, version = self._passage
            if not entries:
                return None
            scratch = TokenIdEpisodicStore(max_episodes=1, key_dim=self.model.cfg.mem_key_dim)
            eid = scratch.add_episode("", [token for _, token in entries])
            batch = pack_chunk_episodes(scratch, [[[eid]]], k_mem=self.mem_k_tokens)
            batch.origins[0, 0, :len(entries)] = torch.tensor([(1, record, i, version) for i, _ in entries])
            with self._amp_ctx():
                return self.model.encode_episodic_memory(batch.to(self.device), causal_source=True)
        if (
            not isinstance(self.model, RecursiveSLM)
            or not self.model.cfg.use_episodic_memory
            or self.episodic_store is None
            or len(self.episodic_store) == 0
        ):
            return None
        if prompt_text is not None:
            q_text = extract_episodic_query_text(prompt_text)
        else:
            q_text = extract_episodic_query_text(self.tokenizer.decode(prompt_ids[-96:], skip_special_tokens=True))
        self.last_query_text = q_text
        if not q_text:
            return None

        if self.associative_retrieval:
            # Seed both channels from the same sanitized query. No array or demonstration tokens.
            if self._association is None or self._association.store is not self.episodic_store:
                self._association = AssociationGraph(self.episodic_store)
            dense_q = self._compute_dense_query(self.tokenizer.encode(q_text))
            ep_ids = self._association.retrieve(q_text, dense_q, budget=self.mem_k_tokens)
        else:
            ep_ids = self._legacy_retrieve(q_text, prompt_ids)
        return self._encode_selected(prompt_ids, q_text, ep_ids)

    def _encode_selected(
        self, prompt_ids: list[int], q_text: str, ep_ids: list[int]
    ) -> EncodedEpisodicMemory | None:
        """Read explicit source IDs through the same memory path as ordinary retrieval."""
        assert self.episodic_store is not None and isinstance(self.model, RecursiveSLM)
        self.last_query_text = q_text
        self.last_retrieved_episodes = []
        self.last_evidence_groups = []
        if not ep_ids:
            return None
        chunk_size = max(1, len(prompt_ids) + len(self.tokenizer.reg_ids))
        if self.bind_evidence:
            groups = evidence_groups(self.episodic_store, ep_ids, q_text, budget=self.mem_k_tokens)
            self.last_evidence_groups = groups
            ep_ids = [eid for group in groups for eid in group]
            batch = pack_bound_evidence(
                self.episodic_store, groups, chunk_size=chunk_size,
                k_mem=self.mem_k_tokens, pad_id=self.tokenizer.pad_id,
            )
        else:
            batch = pack_chunk_episodes(
                self.episodic_store, [[ep_ids]], chunk_size=chunk_size,
                k_mem=self.mem_k_tokens, pad_id=self.tokenizer.pad_id,
            )
        self.last_retrieved_episodes = [
            {"id": int(eid), "text": self.episodic_store.get(eid).text} for eid in ep_ids
        ]
        if batch is None:
            return None
        with self._amp_ctx():
            q_ctx = None
            if self.model.wm_refiner is not None:
                prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
                q_ctx = self.model.forward_prelude_hidden(prefix_t, attention_allow_mask=prefix_mask).mean(dim=1)
            return self.model.encode_episodic_memory(batch.to(self.device), query_ctx=q_ctx)

    def _legacy_retrieve(self, q_text: str, prompt_ids: list[int]) -> list[int]:
        assert self.episodic_store is not None and isinstance(self.model, RecursiveSLM)
        dense_q = self._compute_dense_query(prompt_ids)
        min_bm25 = (
            1.2 * math.log(max(2, len(self.episodic_store)))
            if len(self.episodic_store) >= 1_000
            else 0.0
        )
        ep_ids = self.episodic_store.retrieve_two_hop_pool(
            q_text,
            dense_query=dense_q,
            hop1_k=3,
            hop2_k=3,
            bm25_weight=self.mem_bm25_weight,
            min_bm25_score=min_bm25,
        )
        if not ep_ids:
            return []

        # Cumulative 3rd-hop expansion for multi-hop reasoning when eval depth >= 4.
        r_max = self.eval_loops if self.eval_loops is not None else self.model.cfg.r_eval_max
        if self.use_cumulative_multihop and r_max >= 4:
            seen_terms = set(extract_index_terms(q_text, drop_stopwords=True))
            # Prefer bridge expansion from the top hop-2 hits (indices 3..) plus hop-1 anchors.
            prior_weights = [1.0 / float(idx + 1) for idx in range(len(ep_ids))]
            if len(ep_ids) > 3:
                for idx in range(3, len(ep_ids)):
                    prior_weights[idx] += 0.6
            cum_ids = self.episodic_store.retrieve_cumulative_next_hop(
                ep_ids,
                prior_weights,
                query_terms_seen=seen_terms,
                dense_query=dense_q,
                keep_prior=min(3, len(ep_ids)),
                fetch_new=3,
                bm25_weight=self.mem_bm25_weight,
                min_bm25_score=min_bm25,
            )
            seen_eids = set(ep_ids)
            for eid in cum_ids:
                if eid not in seen_eids:
                    ep_ids.append(eid)
                    seen_eids.add(eid)
            ep_ids = ep_ids[:8]

        return ep_ids

    def _amp_ctx(self):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.use_amp_bf16 else nullcontext()

    def _history_mask(self, mask, prefix_len, tail_len):
        if self._history_cache is None:
            return mask
        past = self._history_cache.prelude_kv[0].shape[2]
        if past + prefix_len + tail_len > self.model.cfg.max_seq_len:
            raise ValueError("Session query exceeds local capacity. Stream long observations with observe() first.")
        return F.pad(mask, (past, 0), value=True) if mask is not None else None

    def _build_prefix_ids_and_mask(
        self,
        prompt_ids: list[int],
        *,
        append_reg: bool = True,
        use_prefix_lm: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        reg_reserve = len(self.tokenizer.reg_ids) if append_reg else 0
        max_prompt = self.model.cfg.max_seq_len - reg_reserve - 16
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        if not prompt_ids and not append_reg:
            prompt_ids = [self.tokenizer.bos_id]
        p_len = len(prompt_ids)
        full_prefix = [*prompt_ids, *self.tokenizer.reg_ids] if append_reg else list(prompt_ids)
        ids_t = torch.tensor([full_prefix], dtype=torch.long, device=self.device)
        eff_prefix_lm = self.use_prefix_lm if use_prefix_lm is None else bool(use_prefix_lm)
        mask_t: torch.Tensor | None = None
        if eff_prefix_lm and 0 < p_len < len(full_prefix):
            allow_np = build_prefix_lm_allow_mask(len(full_prefix), p_len)
            mask_t = torch.from_numpy(allow_np).to(self.device)
        return ids_t, mask_t

    def _encode_continuations(
        self, prompt: str, prompt_ids: list[int], continuations: Sequence[str]
    ) -> list[list[int]]:
        """Tokenize candidate continuations using only the trailing prompt line for exact boundary parity."""
        nl_pos = prompt.rfind("\n")
        suffix_prompt = prompt[nl_pos + 1 :] if nl_pos >= 0 else prompt
        suffix_ids = self.tokenizer.encode(suffix_prompt)
        if suffix_ids and prompt_ids[-len(suffix_ids) :] == suffix_ids:
            ref_prompt = suffix_prompt
            ref_ids = suffix_ids
        else:
            ref_prompt = prompt
            ref_ids = prompt_ids

        cont_id_lists: list[list[int]] = []
        for cont in continuations:
            append_eos = cont.endswith("<eos>")
            clean_cont = cont[:-5] if append_eos else cont
            full = self.tokenizer.encode(ref_prompt + clean_cont)
            if full[: len(ref_ids)] == ref_ids:
                cont_ids = full[len(ref_ids) :]
            else:
                cont_ids = self.tokenizer.encode(clean_cont)
            if append_eos:
                cont_ids = [*cont_ids, self.tokenizer.eos_id]
            if not cont_ids:
                cont_ids = [self.tokenizer.eos_id]
            cont_id_lists.append(cont_ids)
        return cont_id_lists

    def _build_padded_prefill_tensors(
        self, prompt_ids: list[int], bucket_len: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        max_prompt = self.model.cfg.max_seq_len - len(self.tokenizer.reg_ids) - 16
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        p_len = len(prompt_ids)
        full_prefix = [*prompt_ids, *self.tokenizer.reg_ids]
        p_total = len(full_prefix)

        prefix_pad = torch.full((1, bucket_len), self.tokenizer.pad_id, dtype=torch.long, device=self.device)
        prefix_pad[0, :p_total] = torch.tensor(full_prefix, dtype=torch.long, device=self.device)

        allow = torch.zeros((bucket_len, bucket_len), dtype=torch.bool, device=self.device)
        if self.use_prefix_lm and p_len > 0:
            allow_np = build_prefix_lm_allow_mask(p_total, p_len)
            allow[:p_total, :p_total] = torch.from_numpy(allow_np).to(self.device)
        else:
            allow[:p_total, :p_total] = torch.tril(
                torch.ones((p_total, p_total), dtype=torch.bool, device=self.device)
            )
        if p_total < bucket_len:
            pad_idx = torch.arange(p_total, bucket_len, device=self.device)
            allow[pad_idx, pad_idx] = True

        add_mask = allow_mask_to_additive(allow, dtype=dtype)
        return prefix_pad, add_mask, p_total

    def _build_padded_tail_mask(
        self, p_total: int, bucket_len: int, tail_len: int, dtype: torch.dtype
    ) -> torch.Tensor:
        allow = torch.zeros((tail_len, bucket_len + tail_len), dtype=torch.bool, device=self.device)
        allow[:, :p_total] = True
        allow[:, bucket_len:] = torch.tril(torch.ones((tail_len, tail_len), dtype=torch.bool, device=self.device))
        return allow_mask_to_additive(allow, dtype=dtype)

    def _score_continuations_cuda_graph(
        self, prompt_ids: list[int], cont_id_lists: list[list[int]], enc_mem: EncodedEpisodicMemory | None
    ) -> list[float] | None:
        assert isinstance(self.model, RecursiveSLM) and self._graph_runner is not None
        max_prompt = self.model.cfg.max_seq_len - len(self.tokenizer.reg_ids) - 16
        eff_prompt = prompt_ids[-max_prompt:] if len(prompt_ids) > max_prompt else prompt_ids
        p_total = len(eff_prompt) + len(self.tokenizer.reg_ids)
        bucket_len = CUDAGraphEvalRunner.pick_prefill_bucket(p_total)
        if bucket_len is None:
            return None

        dtype = self._graph_runner.dtype
        prefix_pad, add_mask, p_total = self._build_padded_prefill_tensors(eff_prompt, bucket_len, dtype)
        with_mem = enc_mem is not None
        k_mem = enc_mem.chunk_tok_ep_idx.shape[-1] if enc_mem is not None else 0
        r_max = self.eval_loops if self.eval_loops is not None else self.model.cfg.r_eval_max

        with self._amp_ctx():
            x0 = self.model.embedder.embed(prefix_pad)
            x_pre, v0, pre_kv, pre_conv = self.model.prelude.forward_cached(
                x0,
                self.model.rope,
                attn_mask=add_mask,
                is_causal=False,
                return_v0=True,
                use_cache=True,
                conv_end_pos=p_total,
            )
            assert v0 is not None and pre_kv is not None
            prefill_bucket = self._graph_runner.get_prefill_bucket(bucket_len, with_mem=with_mem, k_mem=k_mem)
            h, core_kvs, core_convs, loops_run = prefill_bucket.run(
                x_pre,
                v0,
                add_mask,
                num_loops=r_max,
                adaptive_eps=self.adaptive_eps,
                active_pos=p_total - 1,
                enc_mem=enc_mem,
                conv_end_pos=p_total,
            )
            self.last_loops_run = loops_run
            out, _, coda_kv, coda_conv = self.model.coda.forward_cached(
                h,
                self.model.rope,
                attn_mask=add_mask,
                is_causal=False,
                use_cache=True,
                conv_end_pos=p_total,
            )
            assert coda_kv is not None
            last_h = self.model.final_norm(out[:, p_total - 1 : p_total, :])
            first_logits = self.model.embedder.project_logits(last_h)[0, 0, :].float()

        first_log_probs = F.log_softmax(first_logits, dim=-1)
        scores = [float(first_log_probs[ids[0]].item()) for ids in cont_id_lists]

        max_tail = max(len(ids) - 1 for ids in cont_id_lists)
        if max_tail == 0:
            return scores

        n_choices = len(cont_id_lists)
        tail_buckets = CUDAGraphEvalRunner.pick_tail_buckets(n_choices, max_tail)
        if tail_buckets is not None:
            b_tail, t_tail = tail_buckets
            tail_pad = torch.full((b_tail, t_tail), self.tokenizer.pad_id, dtype=torch.long, device=self.device)
            for i, ids in enumerate(cont_id_lists):
                tail = ids[:-1]
                if tail:
                    tail_pad[i, : len(tail)] = torch.tensor(tail, dtype=torch.long, device=self.device)

            tail_mask = self._build_padded_tail_mask(p_total, bucket_len, t_tail, dtype)
            cos, sin = self.model.rope.get_cos_sin(t_tail, offset=p_total, dtype=dtype)
            pre_conv_exp = (
                (pre_conv[0].expand(b_tail, -1, -1), pre_conv[1].expand(b_tail, -1, -1))
                if pre_conv is not None
                else None
            )
            coda_conv_exp = (
                (coda_conv[0].expand(b_tail, -1, -1), coda_conv[1].expand(b_tail, -1, -1))
                if coda_conv is not None
                else None
            )
            with self._amp_ctx():
                tx0 = self.model.embedder.embed(tail_pad)
                tx_pre, tv0, _ = self.model.prelude(
                    tx0,
                    self.model.rope,
                    attn_mask=tail_mask,
                    is_causal=False,
                    return_v0=True,
                    past_kv=(pre_kv[0].expand(b_tail, -1, -1, -1), pre_kv[1].expand(b_tail, -1, -1, -1)),
                    past_conv=pre_conv_exp,
                    use_cache=False,
                    rope_cos_sin=(cos, sin),
                )
                assert tv0 is not None
                tail_bucket = self._graph_runner.get_tail_bucket(
                    b_tail, t_tail, bucket_len, with_mem=with_mem, k_mem=k_mem
                )
                th = tail_bucket.run(
                    tx_pre,
                    tv0,
                    core_kvs,
                    tail_mask,
                    cos,
                    sin,
                    num_loops=loops_run,
                    enc_mem=enc_mem,
                    core_convs=core_convs,
                )
                tout, _, _ = self.model.coda(
                    th,
                    self.model.rope,
                    attn_mask=tail_mask,
                    is_causal=False,
                    past_kv=(coda_kv[0].expand(b_tail, -1, -1, -1), coda_kv[1].expand(b_tail, -1, -1, -1)),
                    past_conv=coda_conv_exp,
                    use_cache=False,
                    rope_cos_sin=(cos, sin),
                )
                tail_logits = self.model.embedder.project_logits(
                    self.model.final_norm(tout[:n_choices, :max_tail, :])
                )
        else:
            sliced_cache = RecursiveKVCache(
                prelude_kv=(pre_kv[0][:, :, :p_total, :], pre_kv[1][:, :, :p_total, :]),
                core_kvs=[(k[:, :, :p_total, :], v[:, :, :p_total, :]) for k, v in core_kvs],
                coda_kv=(coda_kv[0][:, :, :p_total, :], coda_kv[1][:, :, :p_total, :]),
                num_loops=loops_run,
                prelude_conv=pre_conv,
                core_convs=core_convs,
                coda_conv=coda_conv,
            )
            tail_inputs = torch.full((n_choices, max_tail), self.tokenizer.pad_id, dtype=torch.long, device=self.device)
            for i, ids in enumerate(cont_id_lists):
                tail = ids[:-1]
                if tail:
                    tail_inputs[i, : len(tail)] = torch.tensor(tail, dtype=torch.long, device=self.device)
            with self._amp_ctx():
                exp_cache = sliced_cache.expand_batch(n_choices)
                exp_mem = enc_mem.expand_batch(n_choices) if enc_mem is not None else None
                tail_logits, _, _ = self.model.forward_logits(
                    tail_inputs,
                    num_loops=loops_run,
                    past_cache=exp_cache,
                    use_cache=False,
                    encoded_mem=exp_mem,
                )

        tail_log_probs = F.log_softmax(tail_logits.float(), dim=-1)
        for i, ids in enumerate(cont_id_lists):
            for step_idx in range(len(ids) - 1):
                scores[i] += float(tail_log_probs[i, step_idx, ids[step_idx + 1]].item())
        return scores

    def _pointer_prefill(self, ids, mask, memory):
        h, cache, self.last_loops_run = self.model.forward_hidden(
            ids, attention_allow_mask=mask, use_cache=True, past_cache=self._history_cache,
            num_loops=self.eval_loops or self.model.cfg.r_eval_max, adaptive_eps=self.adaptive_eps,
            encoded_mem=memory,
        )
        return h[:, -1:], cache

    def _pointer_scores(self, ids, mask, memory, candidates):
        # All choices start at the same boundary and see exactly the same frozen sources.
        last, cache = self._pointer_prefill(ids, mask, memory)
        n = len(candidates)
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(row, device=self.device) for row in candidates], batch_first=True, padding_value=-100
        )
        memory = memory.expand_batch(n)
        states = last.expand(n, -1, -1)
        if labels.size(1) > 1:
            tail, _, _ = self.model.forward_hidden(
                labels[:, :-1].masked_fill(labels[:, :-1] == -100, self.tokenizer.pad_id),
                past_cache=cache.expand_batch(n), encoded_mem=memory, num_loops=self.last_loops_run,
            )
            states = torch.cat([states, tail], dim=1)
        return self.model.pointer.log_likelihood(states, labels, memory, self.model.embedder).tolist()

    @torch.no_grad()
    def score_continuations(self, prompt: str, continuations: Sequence[str]) -> list[float]:
        if not continuations:
            return []

        prompt_ids = self.tokenizer.encode(prompt)
        cont_id_lists = self._encode_continuations(prompt, prompt_ids, continuations)
        enc_mem = self._encode_prompt_episodic_memory(prompt_ids, prompt_text=prompt)

        if self._history_cache is None and self._graph_runner is not None and isinstance(self.model, RecursiveSLM):
            graphed = self._score_continuations_cuda_graph(prompt_ids, cont_id_lists, enc_mem)
            if graphed is not None:
                return graphed

        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
        prefix_mask = self._history_mask(prefix_mask, prefix_t.shape[1], max(map(len, cont_id_lists)) - 1)
        with self._amp_ctx():
            if enc_mem is not None and enc_mem.sources is not None:
                return self._pointer_scores(prefix_t, prefix_mask, enc_mem, cont_id_lists)
            if isinstance(self.model, RecursiveSLM):
                r_max = self.eval_loops if self.eval_loops is not None else self.model.cfg.r_eval_max
                logits, cache, loops_run = self.model.forward_logits(
                    prefix_t,
                    num_loops=r_max,
                    past_cache=self._history_cache,
                    attention_allow_mask=prefix_mask,
                    use_cache=True,
                    adaptive_eps=self.adaptive_eps,
                    encoded_mem=enc_mem,
                )
                self.last_loops_run = loops_run
            else:
                logits, cache = self.model.forward_logits(
                    prefix_t,
                    attention_allow_mask=prefix_mask,
                    use_cache=True,
                )
                loops_run = 0
                self.last_loops_run = 0

        first_log_probs = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        scores = [float(first_log_probs[ids[0]].item()) for ids in cont_id_lists]

        max_tail = max(len(ids) - 1 for ids in cont_id_lists)
        if max_tail == 0 or cache is None:
            return scores

        n_choices = len(cont_id_lists)
        pad_id = self.tokenizer.pad_id
        tail_inputs = torch.full((n_choices, max_tail), pad_id, dtype=torch.long, device=self.device)
        for i, ids in enumerate(cont_id_lists):
            tail = ids[:-1]
            if tail:
                tail_inputs[i, : len(tail)] = torch.tensor(tail, dtype=torch.long, device=self.device)

        with self._amp_ctx():
            if isinstance(self.model, RecursiveSLM):
                assert isinstance(cache, RecursiveKVCache)
                exp_cache = cache.expand_batch(n_choices)
                exp_mem = enc_mem.expand_batch(n_choices) if enc_mem is not None else None
                tail_logits, _, _ = self.model.forward_logits(
                    tail_inputs,
                    num_loops=loops_run,
                    past_cache=exp_cache,
                    use_cache=False,
                    encoded_mem=exp_mem,
                )
            else:
                assert isinstance(cache, list)
                exp_dense = _expand_dense_cache(cache, n_choices)
                tail_logits, _ = self.model.forward_logits(
                    tail_inputs,
                    past_kvs=exp_dense,
                    use_cache=False,
                )

        tail_log_probs = F.log_softmax(tail_logits.float(), dim=-1)
        for i, ids in enumerate(cont_id_lists):
            for step_idx in range(len(ids) - 1):
                scores[i] += float(tail_log_probs[i, step_idx, ids[step_idx + 1]].item())
        return scores

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 0,
        stop_on_newline: bool = True,
        append_reg: bool = True,
        use_prefix_lm: bool | None = None,
    ) -> str:
        prompt_ids = self.tokenizer.encode(prompt)
        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(
            prompt_ids,
            append_reg=append_reg,
            use_prefix_lm=use_prefix_lm,
        )
        enc_mem = self._encode_prompt_episodic_memory(prompt_ids, prompt_text=prompt)
        prefix_mask = self._history_mask(prefix_mask, prefix_t.shape[1], max_new_tokens)
        stop_ids = {self.tokenizer.eos_id}
        if stop_on_newline:
            nl_id = self.tokenizer.token_to_id("\n")
            if nl_id is not None:
                stop_ids.add(nl_id)

        self.copy_trace = []
        with self._amp_ctx():
            if enc_mem is not None and enc_mem.sources is not None:
                last, cache = self._pointer_prefill(prefix_t, prefix_mask, enc_mem)
                emitted = []
                while len(emitted) < max_new_tokens:
                    action, probs = self.model.pointer.choose(
                        last, enc_mem.sources, self.model.embedder, max_new_tokens - len(emitted),
                        stop_ids, temperature, top_k,
                    )
                    self.copy_trace.append({"ids": action, "route_probabilities": probs})
                    if action[0] in stop_ids:
                        break
                    emitted.extend(action)
                    states, cache, _ = self.model.forward_hidden(
                        torch.tensor([action], device=self.device), past_cache=cache,
                        use_cache=True, encoded_mem=enc_mem, num_loops=self.last_loops_run,
                    )
                    last = states[:, -1:]
                return self.tokenizer.decode(emitted, skip_special_tokens=True).strip()
            if isinstance(self.model, RecursiveSLM):
                r_prefill = self.eval_loops if self.eval_loops is not None else self.model.cfg.r_eval_max
                logits, cache, loops_run = self.model.forward_logits(
                    prefix_t,
                    num_loops=r_prefill,
                    past_cache=self._history_cache,
                    attention_allow_mask=prefix_mask,
                    use_cache=True,
                    adaptive_eps=self.adaptive_eps,
                    encoded_mem=enc_mem,
                )
                self.last_loops_run = loops_run
            else:
                logits, cache = self.model.forward_logits(
                    prefix_t,
                    attention_allow_mask=prefix_mask,
                    use_cache=True,
                )
                loops_run = 0
                self.last_loops_run = 0

        generated: list[int] = []
        next_tok = _sample_next_token(logits[0, -1, :], temperature=temperature, top_k=top_k)
        for _ in range(max_new_tokens):
            if next_tok in stop_ids and generated:
                break
            if next_tok not in stop_ids:
                generated.append(next_tok)
            if len(generated) >= max_new_tokens:
                break
            step_in = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            with self._amp_ctx():
                if isinstance(self.model, RecursiveSLM):
                    assert isinstance(cache, RecursiveKVCache)
                    step_logits, cache, _ = self.model.forward_logits(
                        step_in,
                        num_loops=loops_run,
                        past_cache=cache,
                        use_cache=True,
                        encoded_mem=enc_mem,
                    )
                else:
                    assert isinstance(cache, list)
                    step_logits, cache = self.model.forward_logits(
                        step_in,
                        past_kvs=cache,
                        use_cache=True,
                    )
            next_tok = _sample_next_token(step_logits[0, -1, :], temperature=temperature, top_k=top_k)

        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    @torch.no_grad()
    def embed_words(self, words: Sequence[str], *, prompt: str | None = None) -> np.ndarray:
        """Return [N, d_model] subword-pooled embeddings (static E@P or contextual inside prompt).

        For RecursiveSLM contextual embeddings, defaults to Prelude semantic hidden states
        (`embed_layer="prelude"`) rather than post-Coda next-token logit space.
        """
        if not words:
            return np.zeros((0, self.model.cfg.d_model), dtype=np.float32)

        if prompt is None:
            vecs: list[np.ndarray] = []
            for w in words:
                ids = list(self.tokenizer.encode_word(w)) or [self.tokenizer.pad_id]
                t = torch.tensor([ids], dtype=torch.long, device=self.device)
                e = self.model.embedder.embed(t)[0].float().mean(dim=0)
                vecs.append(e.cpu().numpy())
            return np.stack(vecs, axis=0)

        prompt_ids = self.tokenizer.encode(prompt)
        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
        with self._amp_ctx():
            if isinstance(self.model, RecursiveSLM):
                if self.embed_layer == "prelude":
                    hidden = self.model.forward_prelude_hidden(prefix_t, attention_allow_mask=prefix_mask)
                else:
                    r_max = self.eval_loops if self.eval_loops is not None else self.model.cfg.r_eval_max
                    hidden, _, _ = self.model.forward_hidden(
                        prefix_t,
                        num_loops=r_max,
                        attention_allow_mask=prefix_mask,
                        use_cache=False,
                    )
            else:
                hidden, _ = self.model.forward_hidden(
                    prefix_t,
                    attention_allow_mask=prefix_mask,
                    use_cache=False,
                )
        n_prompt = prefix_t.shape[1] - len(self.tokenizer.reg_ids)
        h_prompt = hidden[0, :n_prompt, :].float().cpu().numpy()
        prompt_seq = prompt_ids[-n_prompt:] if n_prompt > 0 else []

        vecs = []
        for w in words:
            w_ids = list(self.tokenizer.encode_word(w))
            matched: np.ndarray | None = None
            if w_ids:
                w_len = len(w_ids)
                for idx in range(len(prompt_seq) - w_len + 1):
                    if prompt_seq[idx : idx + w_len] == w_ids:
                        matched = h_prompt[idx : idx + w_len].mean(axis=0)
                        break
            if matched is None:
                ids = w_ids or [self.tokenizer.pad_id]
                t = torch.tensor([ids], dtype=torch.long, device=self.device)
                matched = self.model.embedder.embed(t)[0].float().mean(dim=0).cpu().numpy()
            vecs.append(matched)
        return np.stack(vecs, axis=0)
