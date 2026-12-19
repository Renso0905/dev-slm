"""Frozen action controls. Never supply options, derived labels or answers to the model."""

from copy import copy
from dataclasses import replace
from functools import lru_cache

import torch

from dev_slm.data.worlds import DOMAINS
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes

from .buttons_v41 import question, twins
from .contexts import Bank
from .fork_a_health import greedy
from .scan import cue_key, evidence
from .stream import ObservationText, Reading, observations
from .supplied import LOOPS, target
from .supplied_eval import choose


def score(tok, rows, answers):
    expected = torch.tensor([target(tok, e.correct) for e in rows])
    valid = (answers[:, 1] == tok.token_to_id("\n")) & (
        answers[:, :1] == torch.tensor([target(tok, c)[0] for c in ("red", "blue")])
    ).any(1)
    hit = (answers == expected).all(1)
    flip = valid[::2] & valid[1::2] & (answers[::2, 0] != answers[1::2, 0])
    return dict(
        correct=int(hit.sum()), valid=int(valid.sum()), flips=int(flip.sum()), both=int((hit[::2] & hit[1::2]).sum())
    ), hit


def free(model, tok, rows, h, goal=True):
    answers = []
    for start in range(0, len(rows), 32):
        part = slice(start, start + 32)
        texts = [question(e, goal) for e in rows[part]]
        answers.append(greedy(model, tok, texts, None if h is None else h[part]))
    return score(tok, rows, torch.cat(answers))[0]


def transfer(model, tok, rows, h, invert):
    """One authorized, previously unseen relation in Fork B. No color appears in its text."""
    answers = []
    queries = []
    device = model.cell.P.weight.device
    for start in range(0, len(rows), 24):
        batch = rows[start : start + 24]
        view = copy(model)
        view.frozen_h = h[start : start + len(batch), None]
        store = TokenIdEpisodicStore(max_episodes=len(batch))
        selections = []
        for j, e in enumerate(batch):
            noun = DOMAINS["development"][((start + j) // 2 + 1) % 4].noun
            assert noun != e.device
            relation = "opposite of" if invert else "same as"
            text = f"The {noun} is the {relation} the {e.device}."
            selections.append([[store.add_episode(text, tok.encode(text))]])
            winner = next(c for c in e.options if c != e.correct) if invert else e.correct
            queries.append(replace(e, device=noun, correct=winner))
        memory = pack_chunk_episodes(store, selections, k_mem=96, chunk_size=128, pad_id=tok.pad_id)
        mem = view.encode_episodic_memory(memory.to(device))
        # Select each last register by its unpadded position.
        inputs = [[*tok.encode(question(e, True)), *tok.reg_ids] for e in queries[start:]]
        pad = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in inputs], batch_first=True, padding_value=tok.pad_id
        )
        opts = dict(encoded_mem=mem, num_loops=LOOPS, pointer_features=True)
        end = torch.tensor([len(x) - 1 for x in inputs], device=device)
        ids = pad.to(device)
        idx = torch.arange(len(batch), device=device)
        hidden = view.forward_hidden(ids, **opts)[0]
        stop = tok.token_to_id("\n")
        first = choose(view, hidden[idx, end][:, None], mem, stop, 2)
        ids = torch.nn.functional.pad(ids, (0, 1), value=tok.pad_id)
        ids[idx, end + 1] = torch.tensor([a[0] for a in first], device=device)
        hidden = view.forward_hidden(ids, **opts)[0]
        second = choose(view, hidden[idx, end + 1][:, None], mem, stop, 1)
        answers.extend([[a[0], b[0]] if len(a) == 1 else [-1, -1] for a, b in zip(first, second, strict=True)])
    return score(tok, queries, torch.tensor(answers))


@torch.inference_mode()
def buttons(model, tok, count=120):
    if model.training or count < 1:
        raise ValueError("Require frozen development weights")
    rows = [e for i in range(count) for e in twins(i, "development")]
    cell = model.cell
    device = cell.P.weight.device

    @lru_cache(None)
    def feature(r, delay):
        ids, event = r.encode(tok, "observation")
        if delay:
            # The action has already been emitted. Feedback now arrives after 16 neutral
            # sentences in the same observation. Neither address span changes.
            text = r.text().replace("\nThe indicator", "\n" + "I wait.\n" * delay + "The indicator")
            ids = tok.encode(text)
            event = replace(event, end=len(ids))
        cue = tuple(i for i in ids[: event.cue_end] if i >= 16)
        tokens = torch.tensor(ids, device=device)
        raw = model.forward_prelude_hidden(tokens[None])[0]
        return evidence(cell, event, raw[tokens >= 16], cue, cue_key(model, cue))

    def write(bank, r, delay=0):
        item = feature(r, delay)
        bank.observe(cell, replace(item, event=replace(item.event, uid=str(bank.cursor))))

    def delayed_events(e, gap):
        # A press and its later feedback are separate observations. There is no
        # parser-supplied link or replay of the action when the outcome arrives.
        bank = Bank(e.scope)
        for reading in e.history:
            action, outcome = reading.text().split("\n", 1)
            write(bank, ObservationText(action + "\n"))
            for _ in range(gap):
                write(bank, ObservationText("I wait.\n"))
            write(bank, ObservationText(outcome))
        return bank.current.h

    states = {
        k: []
        for k in ("immediate", "delay", "split_zero", "split_delay", "retention", "return_a", "forced_a", "active_b")
    }
    route = split = saved = 0
    similarities = []
    for i, e in enumerate(rows):
        states["split_zero"].append(delayed_events(e, 0))
        states["split_delay"].append(delayed_events(e, 16))
        first, second = e.history
        key = feature(first, 0).key
        similarities.append(float(feature(first, 0).address @ feature(second, 0).address))
        for delay, name in ((16, "delay"), (0, "immediate")):
            bank = Bank(e.scope)
            write(bank, first, delay)
            write(bank, second, delay)
            states[name].append(bank.current.h)
        a = bank.active
        filler = Reading(e.panel, "valve", "green", True)
        for _ in range(16):
            write(bank, filler)
        states["retention"].append(bank.current.h)
        prior = bank.current.h.clone()
        b = observations(i // 2, "development")[1]
        for _ in range(3):
            write(bank, Reading(b, "valve", "green", False))
        for r in (first, second):
            write(bank, replace(r, panel=b, lit=not r.lit))
        split += int(bank.active != a)
        saved += int(torch.equal(bank.slots[a].h, prior))
        selected, h = bank.read(key, soft=model.design.soft_read)
        route += int(selected == a and bank.active != a)
        states["return_a"].append(h)
        states["forced_a"].append(bank.slots[a].h)
        states["active_b"].append(bank.current.h)

    states = {k: torch.stack(v) for k, v in states.items()}
    results = {k: free(model, tok, rows, h) for k, h in states.items()}
    h = states["immediate"]
    results["plain"] = free(model, tok, rows, h, False)
    results["off"] = free(model, tok, rows, None)
    results["swapped"] = free(model, tok, rows, h.reshape(count, 2, 32, 16).flip(1).reshape_as(h))
    same, ok = transfer(model, tok, rows, h, False)
    opposite, inv = transfer(model, tok, rows, h, True)
    return dict(
        pairs=count,
        mean_key_cosine=sum(similarities) / len(similarities),
        split=split,
        routed_a=route,
        saved_a=saved,
        **results,
        same=same,
        opposite=opposite,
        both_relations=int((ok & inv).sum()),
    )
