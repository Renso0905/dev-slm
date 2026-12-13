"""Model-agnostic evaluation adapters bridging any dev-slm model to unmodified entailment-lab."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

from dev_slm.eval.prompts import (
    build_few_shot_prompt,
    format_choice_continuations,
    retrieve_entailment_premises,
    select_entailment_shots,
    select_intraverbal_shots,
    select_lrffc_shots,
    select_reading_shots,
    select_sorting_shots,
    select_vpmts_shots,
)


class SlmEvalBackend(Protocol):
    """Minimal backend interface implemented by M0/M1/M2/M3 models (and dry-run test stubs)."""

    def score_continuations(self, prompt: str, continuations: Sequence[str]) -> list[float]:
        """Return unnormalized chain-rule log-probability sum for each continuation given prompt."""

    def generate(self, prompt: str, *, max_new_tokens: int = 32) -> str:
        """Generate a continuation string starting immediately after prompt."""

    def embed_words(self, words: Sequence[str], *, prompt: str | None = None) -> np.ndarray:
        """Return [N, D] float embeddings (static E if prompt is None, else contextual in prompt)."""


class DeterministicDryRunBackend:
    """Deterministic hash-based backend for Stage 1 end-to-end harness & scorecard smoke checks."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _hash_float(self, key: str) -> float:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        return -float(int.from_bytes(digest, "little") % 10_000) / 1000.0

    def score_continuations(self, prompt: str, continuations: Sequence[str]) -> list[float]:
        return [self._hash_float(f"{prompt}||{c}") for c in continuations]

    def generate(self, prompt: str, *, max_new_tokens: int = 32) -> str:
        words = re.findall(r"[A-Za-z]+", prompt.lower())
        tail = words[-8:] if len(words) >= 8 else [*words, "story", "event", "answer"]
        return " ".join(tail[: max(1, min(max_new_tokens, 10))])

    def embed_words(self, words: Sequence[str], *, prompt: str | None = None) -> np.ndarray:
        vecs = np.zeros((len(words), self.dim), dtype=np.float32)
        salt = "ctx" if prompt is not None else "static"
        for i, w in enumerate(words):
            seed = int.from_bytes(hashlib.blake2b(f"{salt}:{w}".encode("utf-8"), digest_size=4).digest(), "little")
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self.dim).astype(np.float32)
            vecs[i] = v / (np.linalg.norm(v) + 1e-8)
        return vecs


def balanced_kmeans_partition(
    words: Sequence[str],
    embeddings: np.ndarray,
    *,
    num_groups: int,
    items_per_group: int,
    max_iters: int = 25,
    seed: int = 42,
) -> tuple[frozenset[str], ...]:
    """Exact equal-size clustering via iterative centroids + Hungarian (linear_sum_assignment).

    Always returns `num_groups` mutually disjoint frozensets of exact size `items_per_group`
    partitioning `words`, satisfying entailment_lab.vpmts.sorting's strict validator.
    """
    n = len(words)
    if n != num_groups * items_per_group:
        raise ValueError(f"Expected {num_groups * items_per_group} words, got {n}")
    if embeddings.shape[0] != n:
        raise ValueError(f"Embeddings rows {embeddings.shape[0]} != {n}")

    # L2-normalize embeddings so squared Euclidean distance equals cosine dissimilarity.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    x = embeddings / np.maximum(norms, 1e-8)

    rng = np.random.default_rng(seed)
    # Deterministic k-means++ initialization on unit sphere.
    first = int(rng.integers(0, n))
    centroid_indices = [first]
    for _ in range(1, num_groups):
        chosen = x[centroid_indices]
        dists = np.min(np.sum((x[:, None, :] - chosen[None, :, :]) ** 2, axis=2), axis=1)
        dists[centroid_indices] = -1.0
        centroid_indices.append(int(np.argmax(dists)))
    centroids = x[centroid_indices].copy()

    assignment = np.zeros(n, dtype=np.int64)
    for _ in range(max_iters):
        # Cost matrix [n, num_groups] tiled to [n, n] where each group has items_per_group slots.
        group_cost = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        slot_cost = np.repeat(group_cost, items_per_group, axis=1)
        row_ind, col_ind = linear_sum_assignment(slot_cost)
        new_assignment = np.empty(n, dtype=np.int64)
        new_assignment[row_ind] = col_ind // items_per_group
        if np.array_equal(new_assignment, assignment):
            break
        assignment = new_assignment
        for g in range(num_groups):
            members = x[assignment == g]
            mean_vec = members.mean(axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroids[g] = mean_vec / max(norm, 1e-8)

    piles: list[list[str]] = [[] for _ in range(num_groups)]
    for w, g in zip(words, assignment.tolist(), strict=True):
        piles[g].append(w)
    return tuple(frozenset(p) for p in piles)


class ModeBChoiceAdapter:
    """Official Mode B choice-scoring adapter for VP-MTS, LRFFC, Reading, and Entailment."""

    def __init__(
        self,
        backend: SlmEvalBackend,
        *,
        suite_name: str,
        suite: Any,
        num_shots: int = 4,
        boundary: str = "\n",
        include_premises: bool = False,
        premise_mode: str = "blind_multihop",
    ) -> None:
        self.backend = backend
        self.suite_name = suite_name
        self.suite = suite
        self.num_shots = num_shots
        self.boundary = boundary
        self.include_premises = include_premises
        self.premise_mode = premise_mode
        self.episode_outcomes: list[dict[str, Any]] = []

    def _build_prompt(self, episode: Any) -> str:
        prefix_lines: list[str] = []
        if self.suite_name == "entailment":
            shots = select_entailment_shots(
                episode,
                self.suite.teach_episodes,
                self.suite.met_warmup_chain_ids,
                k=self.num_shots,
            )
            if self.include_premises:
                prefix_lines = retrieve_entailment_premises(
                    episode, self.suite.train_premises, mode=self.premise_mode
                )
        elif self.suite_name == "vpmts":
            shots = select_vpmts_shots(
                episode,
                self.suite.teach_identical_episodes,
                self.suite.teach_non_identical_episodes,
                k=self.num_shots,
            )
        elif self.suite_name == "reading":
            shots = select_reading_shots(episode, self.suite.teach_episodes, k=self.num_shots)
        elif self.suite_name == "lrffc":
            shots = select_lrffc_shots(episode, self.suite.teach_episodes, k=self.num_shots)
        else:
            raise ValueError(f"Unsupported choice suite: {self.suite_name}")
        return build_few_shot_prompt(shots, episode.prompt, prefix_lines=prefix_lines)

    def select_choice(self, episode: Any) -> int:
        prompt = self._build_prompt(episode)
        continuations = format_choice_continuations(episode.choices, boundary=self.boundary)
        scores = self.backend.score_continuations(prompt, continuations)
        pred = int(np.argmax(np.asarray(scores, dtype=np.float64)))
        self.episode_outcomes.append(
            {
                "rung": str(episode.rung.value if hasattr(episode.rung, "value") else episode.rung),
                "chain_id": getattr(episode, "chain_id", None),
                "item_id": episode.item_id,
                "correct": int(pred == episode.target_index),
                "trap_hit": int(
                    getattr(episode, "trap_index", None) is not None and pred == getattr(episode, "trap_index", None)
                ),
            }
        )
        return pred


class BalancedClusteringSortAdapter:
    """VP-MTS Level 3A-3C sorting adapter using static_e or contextual_in_prompt embeddings."""

    def __init__(self, backend: SlmEvalBackend, *, mode: str = "contextual_in_prompt", seed: int = 42) -> None:
        if mode not in ("static_e", "contextual_in_prompt"):
            raise ValueError("mode must be 'static_e' or 'contextual_in_prompt'")
        self.backend = backend
        self.mode = mode
        self.seed = seed

    def sort_items(self, episode: Any) -> tuple[frozenset[str], ...]:
        prompt = episode.prompt if self.mode == "contextual_in_prompt" else None
        embs = self.backend.embed_words(episode.shuffled_words, prompt=prompt)
        return balanced_kmeans_partition(
            episode.shuffled_words,
            embs,
            num_groups=len(episode.categories),
            items_per_group=episode.items_per_category,
            seed=self.seed,
        )


class GenerativeSortAdapter:
    """End-to-end prompted sorting adapter logging exact validity and deterministic repairs."""

    def __init__(self, backend: SlmEvalBackend, *, suite: Any, num_shots: int = 3) -> None:
        self.backend = backend
        self.shots = select_sorting_shots(suite.teach_episodes, k=num_shots)
        self.sort_repairs = 0
        self.raw_exact_trials = 0

    def sort_items(self, episode: Any) -> tuple[frozenset[str], ...]:
        prompt = build_few_shot_prompt(self.shots, episode.prompt)
        raw = self.backend.generate(prompt, max_new_tokens=len(episode.shuffled_words) * 3)
        k = len(episode.categories)
        size = episode.items_per_category
        remaining = set(episode.shuffled_words)
        piles: list[list[str]] = [[] for _ in range(k)]

        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        repaired = len(lines) != k
        for pile, line in zip(piles, lines):
            tokens = re.findall(r"[A-Za-z]+", line.lower())
            for w in tokens:
                if w in remaining and len(pile) < size:
                    pile.append(w)
                    remaining.remove(w)
            if len(pile) != size:
                repaired = True

        if remaining or any(len(p) != size for p in piles):
            repaired = True
            missing = iter(w for w in episode.shuffled_words if w in remaining)
            for pile in piles:
                while len(pile) < size:
                    pile.append(next(missing))

        if repaired:
            self.sort_repairs += 1
        else:
            self.raw_exact_trials += 1
        return tuple(frozenset(p) for p in piles)


class ModeBIntraverbalAdapter:
    """Generative Intraverbal adapter with rung/schema-matched shots."""

    def __init__(self, backend: SlmEvalBackend, *, suite: Any, num_shots: int = 4) -> None:
        self.backend = backend
        self.suite = suite
        self.num_shots = num_shots

    def respond(self, episode: Any) -> str:
        shots = select_intraverbal_shots(episode, self.suite.teach_episodes, k=self.num_shots)
        prompt = build_few_shot_prompt(shots, episode.prompt)
        max_tokens = 48 if episode.response_mode == "description" else 16
        reply = self.backend.generate(prompt, max_new_tokens=max_tokens)
        return reply.splitlines()[0].strip() if reply.strip() else ""
