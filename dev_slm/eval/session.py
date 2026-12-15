"""M7. Explicit persistent sessions for interactive inference, separate from benchmark evaluation."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import islice

import torch

from dev_slm.eval.recursive_reader import RecursiveReader
from dev_slm.eval.torch_backend import extract_episodic_query_text
from dev_slm.memory import TokenIdEpisodicStore, extract_index_terms, pack_chunk_episodes
from dev_slm.memory.journal import EpisodeJournal
from dev_slm.model.context_field import ContextField, FieldConfig
from dev_slm.model.recursive import RecursiveSLM


class SessionReader(RecursiveReader):
    """One open session per SQLite file. Only explicit observations become durable."""

    def __init__(
        self,
        model,
        tokenizer,
        path,
        *,
        config=FieldConfig(),
        recall_tokens=96,
        eval_loops=8,
        recall_channel="auto",
        **kwargs,
    ):
        if not isinstance(model, RecursiveSLM):
            raise ValueError("Session inference requires RecursiveSLM")
        if recall_tokens < 0 or config.capacity + recall_tokens + len(tokenizer.reg_ids) >= model.cfg.max_seq_len:
            raise ValueError("Leave room for the query and answer within the trained window")
        super().__init__(model, tokenizer, eval_loops=eval_loops, use_cuda_graph=False, **kwargs)
        if recall_channel not in ("auto", "memory", "kv"):
            raise ValueError("Unknown recall channel")
        self.last_channel = None
        if recall_channel == "memory" and (
            self.episodic_store is not None or not model.cfg.use_episodic_memory or recall_tokens > self.mem_k_tokens
        ):
            raise ValueError("Reserve episodic attention for one store and respect mem_k_tokens")
        self.recall_channel = recall_channel
        self._spans = []
        self.config = config
        self.recall_tokens = recall_tokens
        self.last_recalled = []
        self.journal = EpisodeJournal(path, tokenizer)
        try:
            self._rebuild()
        except Exception:
            self.close()
            raise

    @torch.no_grad()
    def _rebuild(self):
        field = ContextField(self.model, self.eval_loops, self.config)
        with self._amp_ctx():
            for source in self.journal.active_turns():
                while True:
                    space = self.config.capacity - field.positions or self.config.block
                    block = list(islice(source, space))
                    if not block:
                        break
                    field.ingest(block)
        self.field = field

    @torch.no_grad()
    def observe(self, text, *, slot=None):
        """A replacement invalidates old centroids as well as old retrieval hits."""
        turn, ids, replaced = self.journal.append(text, slot)
        try:
            if replaced:
                self._rebuild()
            else:
                with self._amp_ctx():
                    self.field.ingest(ids)
        except Exception:
            # SQLite is authoritative. Never answer with a partially updated field.
            self.close()
            raise
        return turn

    @contextmanager
    def _read(self, prompt):
        if self._history_cache is not None:
            raise RuntimeError("Concurrent reads on the same session are unsupported")
        if len(self.tokenizer.encode(prompt)) > self.model.cfg.max_seq_len - len(self.tokenizer.reg_ids) - 16:
            raise ValueError("Stream long observations with observe() before asking a question")
        query = extract_episodic_query_text(prompt)
        hits = self.journal.recall(query, self.recall_tokens) if self.recall_tokens else []
        self.last_recalled = [dict(turn=t, span=s, text=self.tokenizer.decode(ids)) for t, s, ids in hits]
        ids = [token for _, _, part in hits for token in part]
        channel = self.recall_channel
        if channel == "auto" and hits:
            # Avoid duplicating a just-read fact in the causal cache. Only
            # reserve cross-attention if the recent source has lexical support.
            recent = set(self.journal.recent_spans(self.config.recent))
            query_terms = set(extract_index_terms(query))
            direct = any(
                s in recent and len(query_terms.intersection(extract_index_terms(self.tokenizer.decode(p)))) >= 2
                for _, s, p in hits
            )
            channel = (
                "memory" if direct and self.model.cfg.use_episodic_memory and len(ids) <= self.mem_k_tokens else "kv"
            )
        self.last_channel = channel if hits else None
        cache = self.field.cache
        if ids and channel == "kv":
            tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
            with torch.no_grad(), self._amp_ctx():
                _, cache, _ = self.model.forward_hidden(
                    tokens, num_loops=self.eval_loops, past_cache=cache, use_cache=True
                )
        # All M6 reads branch from the same immutable context. Drop the query and
        # every generated hypothesis at exit, including on an exception.
        self._history_cache = cache
        self._spans = hits
        try:
            yield
        finally:
            self._history_cache = None
            self._spans = []

    def _encode_prompt_episodic_memory(self, prompt_ids, prompt_text=None):
        if self.last_channel != "memory" or not self._spans:
            return super()._encode_prompt_episodic_memory(prompt_ids, prompt_text)
        self.last_query_text = extract_episodic_query_text(prompt_text or "")
        self.last_evidence_groups = []
        self.last_retrieved_episodes = []
        scratch = TokenIdEpisodicStore(max_episodes=len(self._spans), key_dim=self.model.cfg.mem_key_dim)
        for _, _, ids in self._spans:
            scratch.add_episode(self.tokenizer.decode(ids), ids)
        batch = pack_chunk_episodes(
            scratch,
            [[scratch.all_episode_ids()]],
            chunk_size=len(prompt_ids) + len(self.tokenizer.reg_ids),
            k_mem=self.mem_k_tokens,
            pad_id=self.tokenizer.pad_id,
        )
        with self._amp_ctx():
            return self.model.encode_episodic_memory(batch.to(self.device))

    def score_continuations(self, prompt, continuations):
        with self._read(prompt):
            return super().score_continuations(prompt, continuations)

    def generate(self, prompt, **kwargs):
        with self._read(prompt):
            return super().generate(prompt, **kwargs)

    def close(self):
        self.journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
