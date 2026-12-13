"""Rung- & MET-matched Mode B prompt builders, premise retrievers, and Mode A diagnostic clozes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_RELATION_CLOZE_TEMPLATES: dict[str, str] = {
    "SAME_AS": "{sample} means the same as",
    "BIGGER_THAN": "{sample} is bigger than",
    "SMALLER_THAN": "{sample} is smaller than",
    "FASTER_THAN": "{sample} is faster than",
    "SLOWER_THAN": "{sample} is slower than",
    "OPPOSITE_OF": "{sample} is the opposite of",
    "CONTAINS": "{sample} contains",
    "INSIDE": "{sample} is inside",
    "BEFORE": "{sample} comes before",
    "AFTER": "{sample} comes after",
}


def format_shot_block(prompt: str, answer: str) -> str:
    """Format one completed demonstration episode using canonical newline delimiter."""
    return f"{prompt} {answer}"


def build_few_shot_prompt(
    shots: Sequence[tuple[str, str]],
    target_prompt: str,
    *,
    prefix_lines: Sequence[str] = (),
) -> str:
    """Assemble a Mode B few-shot prompt ending cleanly in the episode's raw prompt."""
    blocks: list[str] = [format_shot_block(p, a) for p, a in shots]
    if prefix_lines:
        blocks.append("\n".join(prefix_lines) + "\n" + target_prompt)
    else:
        blocks.append(target_prompt)
    return "\n\n".join(blocks)


def format_choice_continuations(choices: Sequence[str], *, boundary: str = "\n") -> tuple[str, ...]:
    """Return prefix-free candidate continuations (' <choice><boundary>') after 'ANSWER:'."""
    return tuple(f" {choice}{boundary}" for choice in choices)


def select_entailment_shots(
    episode: Any,
    teach_episodes: Sequence[Any],
    met_warmup_chain_ids: frozenset[str] | set[str],
    *,
    k: int = 4,
) -> list[tuple[str, str]]:
    """Select shots strictly from MET warm-up chains matched by entailment_kind and frame."""
    met_pool = [ep for ep in teach_episodes if ep.chain_id in met_warmup_chain_ids]
    exact = [ep for ep in met_pool if ep.entailment_kind == episode.entailment_kind and ep.frame == episode.frame]
    same_kind = [
        ep for ep in met_pool if ep.entailment_kind == episode.entailment_kind and ep.frame != episode.frame
    ]
    remainder = [ep for ep in met_pool if ep.entailment_kind != episode.entailment_kind]

    ordered = [*exact, *same_kind, *remainder]
    seen_items: set[str] = set()
    chosen: list[tuple[str, str]] = []
    for ep in ordered:
        if ep.item_id in seen_items:
            continue
        seen_items.add(ep.item_id)
        chosen.append((ep.prompt, ep.target_word))
        if len(chosen) >= k:
            break
    return chosen


def retrieve_entailment_premises(
    episode: Any,
    train_premises: Sequence[Any],
    *,
    mode: str = "blind_multihop",
    max_hops: int = 3,
) -> list[str]:
    """Retrieve in-context premise sentences for include_premises=True.

    Modes:
    - 'chain_id': Direct parity with OllamaReferenceAgent (selects chains sharing sample_word).
    - 'blind_multihop': Zero oracle chain_id labels; pure lexical hop expansion from sample_word.
    """
    if not train_premises:
        return []
    if mode == "chain_id":
        relevant = {p.chain_id for p in train_premises if episode.sample_word in (p.sample, p.target)}
        return [p.to_sentence() for p in train_premises if p.chain_id in relevant]
    if mode == "blind_multihop":
        frontier: set[str] = {episode.sample_word}
        visited_words: set[str] = set(frontier)
        collected: list[str] = []
        seen_sents: set[str] = set()
        for _ in range(max_hops):
            next_frontier: set[str] = set()
            for edge in train_premises:
                if edge.sample in frontier or edge.target in frontier:
                    sent = edge.to_sentence()
                    if sent not in seen_sents:
                        seen_sents.add(sent)
                        collected.append(sent)
                    for w in (edge.sample, edge.target):
                        if w not in visited_words:
                            visited_words.add(w)
                            next_frontier.add(w)
            frontier = next_frontier
            if not frontier:
                break
        return collected
    raise ValueError(f"Unknown premise retrieval mode: {mode}")


def select_vpmts_shots(
    episode: Any,
    teach_identical: Sequence[Any],
    teach_non_identical: Sequence[Any],
    *,
    k: int = 4,
) -> list[tuple[str, str]]:
    """Select match-type matched VP-MTS shots, prioritizing an identical-trap demo on identical rungs."""
    pool = list(teach_identical if episode.match_type == "identical" else teach_non_identical)
    if episode.match_type == "identical":
        traps = [ep for ep in pool if getattr(ep, "identical_trap_index", None) is not None]
        non_traps = [ep for ep in pool if getattr(ep, "identical_trap_index", None) is None]
        pool = [*traps, *non_traps]
    seen: set[str] = set()
    chosen: list[tuple[str, str]] = []
    for ep in pool:
        if ep.item_id in seen:
            continue
        seen.add(ep.item_id)
        chosen.append((ep.prompt, ep.target_word))
        if len(chosen) >= k:
            break
    return chosen


def select_reading_shots(episode: Any, teach_episodes: Sequence[Any], *, k: int = 4) -> list[tuple[str, str]]:
    """Select letter-case matched Reading Level 3A/3B shots."""
    matched = [ep for ep in teach_episodes if ep.letter_case == episode.letter_case]
    return [(ep.prompt, ep.target_letter) for ep in matched[:k]]


def select_lrffc_shots(episode: Any, teach_episodes: Sequence[Any], *, k: int = 4) -> list[tuple[str, str]]:
    """Select rung- and presentation-matched (PASSAGE vs ARRAY) LRFFC shots."""
    exact = [ep for ep in teach_episodes if ep.rung == episode.rung and ep.presentation == episode.presentation]
    same_pres = [ep for ep in teach_episodes if ep.presentation == episode.presentation and ep.rung != episode.rung]
    remainder = [ep for ep in teach_episodes if ep.presentation != episode.presentation]
    chosen: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ep in (*exact, *same_pres, *remainder):
        key = (ep.item_id, ep.cue_id)
        if key in seen:
            continue
        seen.add(key)
        chosen.append((ep.prompt, ep.target_word))
        if len(chosen) >= k:
            break
    return chosen


def select_intraverbal_shots(episode: Any, teach_episodes: Sequence[Any], *, k: int = 4) -> list[tuple[str, str]]:
    """Select rung- and response_mode-matched Intraverbal shots (ensuring 3C gets 8+ word demos)."""
    exact = [ep for ep in teach_episodes if ep.rung == episode.rung]
    same_mode = [ep for ep in teach_episodes if ep.response_mode == episode.response_mode and ep.rung != episode.rung]
    chosen: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ep in (*exact, *same_mode):
        key = (ep.item_id, ep.cue_id)
        if key in seen:
            continue
        seen.add(key)
        chosen.append((ep.prompt, ep.reference_answer))
        if len(chosen) >= k:
            break
    return chosen


def select_sorting_shots(teach_episodes: Sequence[Any], *, k: int = 3) -> list[tuple[str, str]]:
    """Format up to k (max 3) clean VP-MTS sorting demonstrations as newline-separated groups."""
    shots: list[tuple[str, str]] = []
    for ep in teach_episodes[:k]:
        buckets: dict[str, list[str]] = {}
        for w in ep.shuffled_words:
            buckets.setdefault(ep.word_to_category[w], []).append(w)
        answer = "\n".join(", ".join(sorted(words)) for _, words in sorted(buckets.items()))
        shots.append((ep.prompt, "\n" + answer))
    return shots


def build_mode_a_diagnostic_cloze(episode: Any) -> dict[str, Any]:
    """Build non-official Mode A natural-English cloze probe for diagnostic ablation only."""
    template = _RELATION_CLOZE_TEMPLATES.get(episode.relation, "{sample} relates to")
    return {
        "non_official_diagnostic_only": True,
        "prompt": template.format(sample=episode.sample_word),
        "choices": tuple(episode.choices),
        "boundary": " .",
    }
