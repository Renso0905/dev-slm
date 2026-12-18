"""Readers for the readout revision. Only visible prompt states condition working memory."""

from dev_slm.eval.library_reader import LibraryReader as OriginalLibraryReader
from dev_slm.eval.recursive_reader import RecursiveReader as OriginalRecursiveReader
from dev_slm.memory.association import evidence_groups, pack_bound_evidence


def encode_pool(reader, prompt_ids, batch):
    if batch is None:
        return None
    with reader._amp_ctx():
        ids, mask = reader._build_prefix_ids_and_mask(prompt_ids)
        length = ids.shape[1] - len(reader.tokenizer.reg_ids)
        query = None
        if length and reader.use_prefix_lm:
            states = reader.model.forward_prelude_hidden(ids, attention_allow_mask=mask)
            query = states[:, :length].mean(dim=1)
        return reader.model.encode_episodic_memory(batch.to(reader.device), query_ctx=query)


class LibraryReader(OriginalLibraryReader):
    def _encode_prompt_episodic_memory(self, prompt_ids, prompt_text=None):
        if self._selection is None:
            raise RuntimeError("Select a scoped library read first")
        manager, read = self._selection
        batch = manager.pack(read, chunk_size=len(prompt_ids) + len(self.tokenizer.reg_ids))
        return encode_pool(self, prompt_ids, batch)


class RecursiveReader(OriginalRecursiveReader):
    def _encode_selected(self, prompt_ids, q_text, ep_ids):
        self.last_query_text = q_text
        store = self.episodic_store
        groups = evidence_groups(store, ep_ids, q_text, budget=self.mem_k_tokens) if ep_ids else []
        self.last_evidence_groups = groups
        self.last_retrieved_episodes = [{"id": eid, "text": store.get(eid).text} for group in groups for eid in group]
        if not groups:
            return None
        batch = pack_bound_evidence(
            store,
            groups,
            chunk_size=len(prompt_ids) + len(self.tokenizer.reg_ids),
            k_mem=self.mem_k_tokens,
            pad_id=self.tokenizer.pad_id,
        )
        return encode_pool(self, prompt_ids, batch)
