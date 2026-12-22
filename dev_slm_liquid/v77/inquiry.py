"""Learned full-vocabulary queries and bounded challenges using authorized records."""

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import unit


def expand(model, view, visible):
    """Hard terms enter the index. Soft vocabulary attention steers the dense query."""
    if "query" not in view.views:
        return (), torch.zeros_like(view.state)
    # Do not let repeated visible IDs or protocol markers fill this budget.
    logits = F.linear(view.view("query").float(), F.normalize(model.tokens.weight.float(), dim=1))
    excluded = set(visible) | set(range(16)) | {272, 273}
    invalid = [i for i in excluded if 0 <= i < len(logits)]
    n = min(3, len(logits) - len(invalid))
    if n < 1:
        return (), torch.zeros_like(view.state)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[invalid] = True
    logits = logits.masked_fill(mask, -torch.inf)
    ids = tuple(logits.detach().topk(n).indices.tolist())
    return ids, unit((4 * logits).softmax(0) @ model.tokens.weight.float())


def challenge(model, view, search):
    """Ask which admitted claim to test next. The index supplies addresses,
    never the answer. Only packed records can subsequently contribute facts.
    """
    zero = torch.zeros_like(view.state)
    if "hypothesis" not in view.views:
        return zero
    cat = search.catalog
    choices = [i for i in search.admitted if i in cat.facts and i not in search.examined]
    # Prioritize a live dependency with multiple reports, even when the
    # resolved bridge first becomes available on the last pass. Use only
    # address metadata for rows that have never been admitted.
    focused = search.focused.get(search.focus, ())
    if focused:
        choices = list(dict.fromkeys([*focused[:4], *choices]))
    groups = search.groups
    competing = [i for i in choices if len(groups[cat.facts[i].subject, cat.facts[i].predicate]) > 1]
    choices = competing or choices
    if not choices:
        return zero
    # A claim includes its proposed value. The follow-up drops that value
    # so rival accounts of the same relation can be found.
    keys = torch.stack(
        [
            view.address(
                model,
                cat.facts[i].subject + cat.facts[i].predicate + (cat.facts[i].obj if i in search.admitted else ()),
            )
            for i in choices
        ]
    )
    scores = view.scores("hypothesis", keys)
    i = choices[int(scores.detach().argmax())]
    search.examined.add(i)
    f = cat.facts[i]
    search.claim = cat.book.pages[i].uid
    search.challenge_terms = f.subject + f.predicate
    # Do not use a conflicting value as a search hint. Retrieve the other
    # reports for the same address in a stable order, whether or not they agree.
    search.rivals = tuple(j for j in groups[f.subject, f.predicate] if j != i)[:4]
    if i not in search.admitted:
        search.rivals = (i,) + search.rivals[:3]
    return unit(scores.softmax(0) @ keys + view.address(model, search.challenge_terms))
