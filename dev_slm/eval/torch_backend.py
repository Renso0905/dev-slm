"""PyTorch SlmEvalBackend connecting M0 Dense and M1 Recursive SLMs to unmodified entailment-lab."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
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


def _expand_dense_cache(cache: DenseKVCache, batch_size: int) -> DenseKVCache:
    return [(k.expand(batch_size, -1, -1, -1), v.expand(batch_size, -1, -1, -1)) for k, v in cache]


def extract_episodic_query_text(prompt_text: str, *, max_chars: int = 240) -> str:
    """Extract a clean retrieval query from the active prompt block, stripping ARRAY: distractors."""
    text = prompt_text.strip()
    if not text:
        return ""
    # Focus on the trailing episode after any few-shot examples separated by blank lines.
    if "\n\n" in text:
        text = text.rsplit("\n\n", 1)[-1].strip()
    # Strip multiple-choice ARRAY: distractor block so BM25/dense queries target SAMPLE/PREMISE/CUE.
    for marker in ("\nARRAY:", "ARRAY:"):
        idx = text.find(marker)
        if idx != -1:
            head = text[:idx].strip()
            if head:
                text = head
            break
    if len(text) > max_chars:
        text = text[-max_chars:].strip()
    return text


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
    """Evaluates any DenseBaselineLM (M0) or RecursiveSLM (M1) via Stage 1 Mode B/A adapters.

    Enforces v1.2 invariants:
    - Prefix-LM prompt prefill (`0..P-1` bidirectional + `<reg_0..3>` causal).
    - Synchronous prompt prefill to `R_stop` with shared KV cache broadcast across all choices
      at identical loop depth `R_stop`.
    - Exact unnormalized chain-rule log-probability sum over full candidate + boundary tokens.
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
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.eval_loops = eval_loops
        self.adaptive_eps = adaptive_eps
        self.use_prefix_lm = use_prefix_lm
        self.use_amp_bf16 = use_amp_bf16 and self.device.type == "cuda"
        self.use_cuda_graph = use_cuda_graph and isinstance(model, RecursiveSLM) and self.device.type == "cuda"
        self.episodic_store = episodic_store
        self.mem_bm25_weight = mem_bm25_weight
        self.mem_k_tokens = mem_k_tokens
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

    def _encode_prompt_episodic_memory(
        self, prompt_ids: list[int], prompt_text: str | None = None
    ) -> EncodedEpisodicMemory | None:
        self.last_query_text = ""
        self.last_retrieved_episodes = []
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
        ep_ids = self.episodic_store.retrieve_two_hop_pool(
            q_text, hop1_k=3, hop2_k=3, bm25_weight=self.mem_bm25_weight
        )
        if not ep_ids:
            return None
        self.last_retrieved_episodes = [
            {"id": int(eid), "text": self.episodic_store.get(eid).text} for eid in ep_ids
        ]
        batch = pack_chunk_episodes(
            self.episodic_store,
            [[ep_ids]],
            chunk_size=max(1, len(prompt_ids) + len(self.tokenizer.reg_ids)),
            k_mem=self.mem_k_tokens,
            pad_id=self.tokenizer.pad_id,
        )
        if batch is None:
            return None
        with self._amp_ctx():
            return self.model.encode_episodic_memory(batch.to(self.device))

    def _amp_ctx(self):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.use_amp_bf16 else nullcontext()

    def _build_prefix_ids_and_mask(self, prompt_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor | None]:
        max_prompt = self.model.cfg.max_seq_len - len(self.tokenizer.reg_ids) - 16
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        p_len = len(prompt_ids)
        full_prefix = [*prompt_ids, *self.tokenizer.reg_ids]
        ids_t = torch.tensor([full_prefix], dtype=torch.long, device=self.device)
        mask_t: torch.Tensor | None = None
        if self.use_prefix_lm and p_len > 0:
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
            x_pre, v0, pre_kv = self.model.prelude(
                x0, self.model.rope, attn_mask=add_mask, is_causal=False, return_v0=True, use_cache=True
            )
            assert v0 is not None and pre_kv is not None
            prefill_bucket = self._graph_runner.get_prefill_bucket(bucket_len, with_mem=with_mem, k_mem=k_mem)
            h, core_kvs, loops_run = prefill_bucket.run(
                x_pre,
                v0,
                add_mask,
                num_loops=r_max,
                adaptive_eps=self.adaptive_eps,
                active_pos=p_total - 1,
                enc_mem=enc_mem,
            )
            self.last_loops_run = loops_run
            out, _, coda_kv = self.model.coda(
                h, self.model.rope, attn_mask=add_mask, is_causal=False, use_cache=True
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
            with self._amp_ctx():
                tx0 = self.model.embedder.embed(tail_pad)
                tx_pre, tv0, _ = self.model.prelude(
                    tx0,
                    self.model.rope,
                    attn_mask=tail_mask,
                    is_causal=False,
                    return_v0=True,
                    past_kv=(pre_kv[0].expand(b_tail, -1, -1, -1), pre_kv[1].expand(b_tail, -1, -1, -1)),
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
                )
                tout, _, _ = self.model.coda(
                    th,
                    self.model.rope,
                    attn_mask=tail_mask,
                    is_causal=False,
                    past_kv=(coda_kv[0].expand(b_tail, -1, -1, -1), coda_kv[1].expand(b_tail, -1, -1, -1)),
                    use_cache=False,
                    rope_cos_sin=(cos, sin),
                )
                tail_logits = self.model.embedder.project_logits(
                    self.model.final_norm(tout[:n_choices, :max_tail, :])
                )
        else:
            # Fallback for unusually wide choice sets (>8) or long tails (>8): slice cache to exact p_total.
            sliced_cache = RecursiveKVCache(
                prelude_kv=(pre_kv[0][:, :, :p_total, :], pre_kv[1][:, :, :p_total, :]),
                core_kvs=[(k[:, :, :p_total, :], v[:, :, :p_total, :]) for k, v in core_kvs],
                coda_kv=(coda_kv[0][:, :, :p_total, :], coda_kv[1][:, :, :p_total, :]),
                num_loops=loops_run,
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

    @torch.no_grad()
    def score_continuations(self, prompt: str, continuations: Sequence[str]) -> list[float]:
        if not continuations:
            return []

        prompt_ids = self.tokenizer.encode(prompt)
        cont_id_lists = self._encode_continuations(prompt, prompt_ids, continuations)
        enc_mem = self._encode_prompt_episodic_memory(prompt_ids, prompt_text=prompt)

        if self._graph_runner is not None and isinstance(self.model, RecursiveSLM):
            graphed = self._score_continuations_cuda_graph(prompt_ids, cont_id_lists, enc_mem)
            if graphed is not None:
                return graphed

        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
        with self._amp_ctx():
            if isinstance(self.model, RecursiveSLM):
                r_max = self.eval_loops if self.eval_loops is not None else self.model.cfg.r_eval_max
                logits, cache, loops_run = self.model.forward_logits(
                    prefix_t,
                    num_loops=r_max,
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

        # Batched suffix pass over shared prompt KV cache at identical depth `loops_run`.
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
    ) -> str:
        prompt_ids = self.tokenizer.encode(prompt)
        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
        enc_mem = self._encode_prompt_episodic_memory(prompt_ids, prompt_text=prompt)
        stop_ids = {self.tokenizer.eos_id}
        if stop_on_newline:
            nl_id = self.tokenizer.token_to_id("\n")
            if nl_id is not None:
                stop_ids.add(nl_id)

        with self._amp_ctx():
            if isinstance(self.model, RecursiveSLM):
                r_prefill = self.eval_loops if self.eval_loops is not None else self.model.cfg.r_eval_max
                logits, cache, loops_run = self.model.forward_logits(
                    prefix_t,
                    num_loops=r_prefill,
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
        """Return [N, d_model] subword-pooled embeddings (static E@P or contextual inside prompt)."""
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

        # Contextual in-prompt embeddings: encode prompt once via Prefix-LM and pool each word's span.
        prompt_ids = self.tokenizer.encode(prompt)
        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
        with self._amp_ctx():
            if isinstance(self.model, RecursiveSLM):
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
        h_prompt = hidden[0, : len(prompt_ids), :].float().cpu().numpy()
        prompt_seq = prompt_ids[: h_prompt.shape[0]]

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
                # Fallback to static embedding if prompt was truncated past max_seq_len.
                ids = w_ids or [self.tokenizer.pad_id]
                t = torch.tensor([ids], dtype=torch.long, device=self.device)
                matched = self.model.embedder.embed(t)[0].float().mean(dim=0).cpu().numpy()
            vecs.append(matched)
        return np.stack(vecs, axis=0)
