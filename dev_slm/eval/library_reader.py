"""Frozen unified-model adapter for external libraries. Historical benchmark readers stay separate."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from dev_slm.eval.torch_backend import TorchSlmEvalBackend
from dev_slm.memory.library import MemoryManager, Read, tokenizer_id


class LibraryReader(TorchSlmEvalBackend):
    """One bounded evidence pool shared by free generation and independent candidate scoring."""

    def __init__(self, model, tokenizer, *, loops: int = 8):
        if not model.cfg.unified or loops not in (4, 8, 12):
            raise ValueError("Expected the unified tier and 4, 8 or 12 loops")
        super().__init__(model, tokenizer, eval_loops=loops, use_cuda_graph=False)
        self.fingerprint = tokenizer_id(tokenizer)
        self._selection = None

    @contextmanager
    def reading(self, manager: MemoryManager, read: Read):
        if self._selection is not None or tokenizer_id(manager.tok) != self.fingerprint:
            raise ValueError("Concurrent read or tokenizer mismatch")
        self._selection = (manager, read)
        self.copy_trace = []
        try:
            yield self
        finally:
            self._selection = None
            self.copy_trace = []

    def _encode_prompt_episodic_memory(self, prompt_ids, prompt_text=None):
        if self._selection is None:
            raise RuntimeError("Select a scoped library read first")
        manager, read = self._selection
        batch = manager.pack(read, chunk_size=len(prompt_ids) + len(self.tokenizer.reg_ids))
        if batch is None:
            return None
        with self._amp_ctx():
            ids, mask = self._build_prefix_ids_and_mask(prompt_ids)
            query = self.model.forward_prelude_hidden(ids, attention_allow_mask=mask).mean(dim=1)
            return self.model.encode_episodic_memory(batch.to(self.device), query_ctx=query)

    @torch.inference_mode()
    def respond(self, prompt: str, manager: MemoryManager, read: Read, *, max_ids: int = 16):
        """Accept only the visible prompt. Never use forced choices to select the free answer."""
        if len(self.tokenizer.encode(prompt)) + len(self.tokenizer.reg_ids) + 16 > self.model.cfg.max_seq_len:
            raise ValueError("Prompt would be truncated")
        if not 1 <= max_ids <= 16:
            raise ValueError("Use at most 16 emitted IDs")
        with self.reading(manager, read):
            value = self.generate(prompt, max_new_tokens=max_ids)
            return value, list(self.copy_trace)

    @torch.inference_mode()
    def rank(self, prompt, manager, read, options):
        with self.reading(manager, read):
            return self.score_continuations(prompt, [f" {value}\n" for value in options])
