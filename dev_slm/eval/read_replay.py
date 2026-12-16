"""Post-hoc comparison on the same ordered frozen observations as the reference reader."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dev_slm.architecture import build_reader
from dev_slm.eval.adapters import ModeBChoiceAdapter
from dev_slm.eval.continuation import checked_record
from dev_slm.eval.m11 import paired_scores
from dev_slm.eval.m11_sweep import compact_scores
from dev_slm.eval.memory_ablation import summary
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, extract_episodic_query_text, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import SHARDS, STORE


class Replay(ModeBChoiceAdapter):
    def __init__(self, reader, suite, candidate, reference):
        super().__init__(reader, suite_name="entailment", suite=suite, num_shots=4, include_premises=False)
        self.candidate, self.reference = candidate, reference
        self.changed = 0
        self.rows = []

    def _predict(self, prompt, choices, row, *, reader=None):
        backend = self.backend if reader is None else reader
        if row["partial"] or not row["ids"] or row["ids"] != [e for g in row["groups"] for e in g]:
            raise ValueError("Expected complete, ordered observations")
        with backend._using(extract_episodic_query_text(prompt), row["ids"]):
            # Bypass the recursive search. Only the last read is being tested.
            scores = TorchSlmEvalBackend.score_continuations(backend, prompt, choices)
        if backend.last_evidence_groups != row["groups"]:
            raise ValueError("Evidence grouping drifted")
        return int(np.argmax(scores))

    def select_choice(self, episode):
        i = len(self.rows)
        own, ref = self.candidate[i], self.reference[i]
        if own["groups"] == ref["groups"]:
            prediction = own["prediction"]
        else:
            self.changed += 1
            prompt = self._build_prompt(episode)
            choices = format_choice_continuations(episode.choices, boundary=self.boundary)
            if self._predict(prompt, choices, own) != own["prediction"]:
                raise ValueError("Could not reproduce original answer")
            prediction = self._predict(prompt, choices, ref)
        trial = (episode.prompt, episode.choices, episode.target_index, episode.chain_id, episode.item_id)
        digest = hashlib.sha256(repr(trial).encode()).hexdigest()
        if digest != own["trial"] or digest != ref["trial"]:
            raise ValueError("Trial identity mismatch")
        self.rows.append(
            dict(
                trial=digest,
                chain_id=episode.chain_id,
                kind=own["kind"],
                hop=own["hop"],
                correct=int(prediction == episode.target_index),
            )
        )
        return prediction


class BranchOff(Replay):
    """Reread every trial with the trained branch removed and the original evidence frozen."""

    def __init__(self, reader, suite, candidate, eager):
        super().__init__(reader, suite, candidate, candidate)
        self.eager = eager
        self.agreement = []

    def select_choice(self, episode):
        i = len(self.rows)
        own = self.candidate[i]
        prompt = self._build_prompt(episode)
        choices = format_choice_continuations(episode.choices, boundary=self.boundary)
        prediction = self._predict(prompt, choices, own)
        if i % 24 == 0:
            check = self._predict(prompt, choices, own, reader=self.eager)
            self.agreement.append(int(check == own["prediction"]))
        trial = (episode.prompt, episode.choices, episode.target_index, episode.chain_id, episode.item_id)
        if hashlib.sha256(repr(trial).encode()).hexdigest() != own["trial"]:
            raise ValueError("Trial identity mismatch")
        self.rows.append(
            dict(
                trial=own["trial"],
                chain_id=episode.chain_id,
                kind=own["kind"],
                hop=own["hop"],
                correct=int(prediction == episode.target_index),
            )
        )
        return prediction


@torch.no_grad()
def replay(run, reference=None):
    from entailment_lab import entailment

    def log(folder):
        return checked_record(folder.with_name(folder.name + "-eval") / "candidate.json", folder)

    record = log(run)
    device = record["protocol"]["device"]
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    model, _ = load_checkpoint_model(run / "checkpoint_final.pt", device=device)
    store = TokenIdEpisodicStore.load(STORE, keys_path=run / "episodic_keys.npz")
    suite = entailment.build_entailment_suite(seed=42, trials_per_edge=3)
    kwargs = dict(device=device, eval_loops=8, episodic_store=store, policy="m4_m7", max_calls=4)
    if reference is None:
        if model.core.read_update is None:
            raise ValueError("Expected an M12 model")
        eager = build_reader(model, tok, **kwargs, use_cuda_graph=False)
        disabled, _ = load_checkpoint_model(run / "checkpoint_final.pt", device=device)
        disabled.core.read_update = None
        adapter = BranchOff(build_reader(disabled, tok, **kwargs), suite, record["rows"], eager)
        entailment.evaluate_entailment(adapter, suite, agent_name="branch-off")
        return dict(
            checkpoint=record["checkpoint"],
            eager_matches=sum(adapter.agreement),
            eager_trials=len(adapter.agreement),
            off_vs_on=compact_scores(summary(adapter.rows, record["rows"], 42)),
        )
    ref = log(reference)
    paired_scores(record, ref)
    reader = build_reader(model, tok, **kwargs)
    adapter = Replay(reader, suite, record["rows"], ref["rows"])
    entailment.evaluate_entailment(adapter, suite, agent_name="evidence-replay")
    return dict(
        checkpoint=record["checkpoint"],
        reference=ref["checkpoint"],
        changed=adapter.changed,
        vs_reference=compact_scores(summary(adapter.rows, ref["rows"], 42)),
        vs_own=compact_scores(summary(adapter.rows, record["rows"], 42)),
        rows=adapter.rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    comparison = parser.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--reference", type=Path)
    comparison.add_argument("--branch-off", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = replay(args.run, args.reference)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False)
    print(result["off_vs_on"]["combined"] if args.branch_off else result["vs_reference"]["combined"])
