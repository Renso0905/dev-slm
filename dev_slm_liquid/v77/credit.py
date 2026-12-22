"""Continuation likelihood of candidate computations, including rejected candidates.

Targets enter only here, after the complete model forward. No operator, permitted
support location, gold path or solver label is provided by the training stream.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Credit:
    sequences: tuple
    operation: torch.Tensor
    hypothesis: torch.Tensor
    synthesis: torch.Tensor
    evidence: tuple
    sources: tuple
    planning: tuple
    binary: tuple = ()

    def terms(self, targets):
        zero = self.operation.new_zeros(())
        # Match the observed shifted continuation, never the prompt. Never join across masked gaps.
        if not len(targets) or int(targets[0]) < 0:
            return zero, zero
        end = next((i for i, j in enumerate(targets.tolist()) if j < 0), len(targets))
        prefix = tuple(targets[:end].tolist())
        matches = [bool(seq) and seq[:end] == prefix[: len(seq)] for seq in self.sequences]
        if not any(matches):
            return zero, zero
        hit = targets.new_tensor(matches, dtype=torch.bool)

        # Marginalize explanations that agree on the continuation. Averaging
        # independent losses keeps a wrong head from hiding behind a strong one.
        def nll(logits):
            return -torch.logsumexp(logits.float().log_softmax(0)[hit], 0)

        terms = [nll(z) for z in (self.operation, self.hypothesis, *self.planning)]
        if self.binary:
            labels, scores = self.binary
            mask = targets.new_tensor([s[:end] == prefix[: len(s)] for s in labels], dtype=torch.bool)
            terms.append(-torch.logsumexp(scores.float().log_softmax(0)[mask], 0))
        else:
            terms.append(nll(self.synthesis))
        proposal = torch.stack(terms).mean()
        # A successful proof needs each link. Each competes against the
        # fetched non-premises and a zero-score null slot, never another link.
        pos = set(self.sources)
        losses = []
        for uid in self.sources:
            alternatives = []
            for names, scores in self.evidence:
                if uid not in names:
                    continue
                neg = [j for j, name in enumerate(names) if name not in pos]
                other = torch.logsumexp(torch.cat((zero[None], scores[neg].float())), 0)
                alternatives.append(F.logsigmoid(scores[names.index(uid)].float() - other))
            if alternatives:
                # A record may be selected on any pass. Log-mean keeps
                # repeating an identical fetch from inflating its score.
                a = torch.stack(alternatives)
                losses.append(torch.log(a.new_tensor(float(len(a)))) - torch.logsumexp(a, 0))
        return (torch.stack(losses).mean() if losses else zero), proposal
