"""PyTorch SlmEvalBackend connecting M0 Dense and M1 Recursive SLMs to unmodified entailment-lab."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.model import DenseBaselineLM, DenseKVCache, RecursiveKVCache, RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer


def _expand_dense_cache(cache: DenseKVCache, batch_size: int) -> DenseKVCache:
    return [(k.expand(batch_size, -1, -1, -1), v.expand(batch_size, -1, -1, -1)) for k, v in cache]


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
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.eval_loops = eval_loops
        self.adaptive_eps = adaptive_eps
        self.use_prefix_lm = use_prefix_lm
        self.use_amp_bf16 = use_amp_bf16 and self.device.type == "cuda"
        self.last_loops_run: int = 0

        self.model.eval()
        if isinstance(self.model, RecursiveSLM):
            self.model.core.merge_entry_lora_for_inference()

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

    @torch.no_grad()
    def score_continuations(self, prompt: str, continuations: Sequence[str]) -> list[float]:
        if not continuations:
            return []

        prompt_ids = self.tokenizer.encode(prompt)
        cont_id_lists: list[list[int]] = []
        for cont in continuations:
            full = self.tokenizer.encode(prompt + cont)
            if full[: len(prompt_ids)] == prompt_ids:
                cont_ids = full[len(prompt_ids) :]
            else:
                cont_ids = self.tokenizer.encode(cont)
            if not cont_ids:
                cont_ids = [self.tokenizer.eos_id]
            cont_id_lists.append(cont_ids)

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
                tail_logits, _, _ = self.model.forward_logits(
                    tail_inputs,
                    num_loops=loops_run,
                    past_cache=exp_cache,
                    use_cache=False,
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
    def generate(self, prompt: str, *, max_new_tokens: int = 32) -> str:
        prompt_ids = self.tokenizer.encode(prompt)
        prefix_t, prefix_mask = self._build_prefix_ids_and_mask(prompt_ids)
        stop_ids = {self.tokenizer.eos_id}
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
                )
                self.last_loops_run = loops_run
            else:
                logits, cache = self.model.forward_logits(
                    prefix_t,
                    attention_allow_mask=prefix_mask,
                    use_cache=True,
                )
                loops_run = 0

        generated: list[int] = []
        next_tok = int(torch.argmax(logits[0, -1, :]).item())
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
                    )
                else:
                    assert isinstance(cache, list)
                    step_logits, cache = self.model.forward_logits(
                        step_in,
                        past_kvs=cache,
                        use_cache=True,
                    )
            next_tok = int(torch.argmax(step_logits[0, -1, :]).item())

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
