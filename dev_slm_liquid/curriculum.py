"""Fixed synthetic pilot. Each trial has a fresh scope and one demonstrated answer."""

from copy import copy
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.memory.library import Scope
from dev_slm.train.development import Pilot, digest
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule

from .architecture import DEFAULT
from .contexts import Bank
from .liquid import Calibration
from .model import scratch
from .scan import Cursor, Row, cue_key, scan
from .stream import Reading, observations

SCENES = ("noise", "reversal", "renewal")
LOOPS = 4


@dataclass(frozen=True)
class Trial:
    scope: Scope
    scene: str
    history: tuple[Reading, ...]
    panel: str
    device: str
    options: tuple[str, str]
    correct: str

    def context(self, reset=False):
        recent = "" if reset else "".join(r.text() for r in self.history[-6:])
        return f"{self.panel} panel.\n{recent}"

    def prompt(self, *, reset=False):
        return f"{self.context(reset)}{self.panel} panel. At the {self.device}, to light the indicator I press"


def trial(gate, index, split="train"):
    if gate not in (1, 2) or index < 0:
        raise ValueError("Expected a fixed curriculum trial")
    # Counterbalance the hidden answer within each family, independently of presentation order.
    family, flip = divmod(index, 2)
    scene = "visible" if gate == 1 else SCENES[family % 3]
    a, b, left, right, other, noun = observations(family, split)
    options = tuple(sorted((left, right)))
    first, second = (right, left) if flip else (left, right)
    history = [Reading(a, noun, left, not flip), Reading(a, noun, right, bool(flip))]
    panel, correct = a, first
    if scene == "noise":
        history += [Reading(a, noun, first, True)] * 8
        history.append(Reading(a, noun, second, False))
        history += [Reading(a, noun, first, lit) for lit in (False, True, True)]
    elif scene != "visible":
        # A separate, established valve rule induces a real split even when the noun
        # has the same mapping on A and B. Never derive the A answer from B's suffix.
        history += [Reading(a, "valve", other, True)] * 9
        count = 7 + (family // 3) % 4
        history += [Reading(b, "valve", other, False)] * 3
        history.append(Reading(b, "valve", left, True))
        working = second if scene == "reversal" else left
        for j in range(count - 4):
            button = (left, right)[j % 2]
            history.append(Reading(b, noun, button, button == working))
        if scene == "reversal":
            panel, correct = b, working
    scope = Scope(f"fixed/{split}/{gate}/{index}", split, session="fixed" if split == "development" else "")
    return Trial(scope, scene, tuple(history), panel, noun, options, correct)


def encode_trial(tok, example):
    if example.scope.split != "train":
        raise ValueError("Cannot train on development observations")
    stop = tok.token_to_id("\n")
    prompt = tok.encode(example.prompt())
    answer = tok.encode(f" {example.correct}\n")
    if tok.encode("\n") != [stop] or answer[-1] != stop:
        raise ValueError("Reader stop delimiter mismatch")
    # Place the thinking boundary exactly where LibraryReader inserts it.
    ids = torch.tensor([*prompt, *tok.reg_ids, *answer])
    labels = torch.full((4, len(ids)), -100)
    boundary = len(prompt) + len(tok.reg_ids) - 1
    for ahead in range(1, 5):
        labels[ahead - 1, : len(prompt) - ahead] = ids[ahead : len(prompt)]
        if boundary + ahead < len(ids):
            labels[ahead - 1, boundary:-ahead] = ids[boundary + ahead :]
    return ids, labels.T


def window_state(model, tok, example):
    """Scan only completed observations. Each has its own causal Prelude, as in Session._advance."""
    device = model.cell.P.weight.device
    chunks, events = [], []
    offset = 0
    for j, reading in enumerate(example.history):
        ids, event = reading.encode(tok, str(j), offset)
        chunks.append(torch.tensor(ids, device=device))
        events.append(event)
        offset += len(ids)
    # Right padding cannot affect any of the selected causal features.
    features = model.forward_prelude_hidden(pad_sequence(chunks, batch_first=True, padding_value=tok.pad_id))
    raw = torch.cat([row[: len(ids)] for row, ids in zip(features, chunks)])
    bank = Bank(example.scope, calibration=model.calibration)
    cursor = Cursor(Row(example.scope, tuple(events)), bank, model.cell.initial_state())
    _, (final,) = scan(model, raw[None], torch.cat(chunks)[None], [cursor])
    if model.arm == "BACA":
        cue = tuple(i for i in tok.encode(example.panel) if i >= 16)
        if not getattr(model.design, "subject_capacity", 0):
            return final.bank.read(cue_key(model, cue), soft=model.design.soft_read)[1]
        prompt = example.prompt()[len(example.context()):]
        return final.bank.read_prompt(cue_key(model, cue), cue, prompt, soft=model.design.soft_read)[1]
    return final.h


def state_view(model, tok, examples, x):
    # No later observation may affect the prediction of an earlier one. Expose
    # the completed journal only at the goal cue. A shallow copy owns this graph.
    view = copy(model)
    states = torch.stack([window_state(model, tok, e) for e in examples])
    starts = [len(tok.encode(e.context())) for e in examples]
    visible = torch.arange(x.size(1), device=x.device)[None] >= torch.tensor(starts, device=x.device)[:, None]
    view.frozen_h = states[:, None] * visible[..., None]
    return view


def loss(model, tok, examples):
    ids, labels = zip(*(encode_trial(tok, e) for e in examples))
    device = model.embedder.logit_gain.device
    x = pad_sequence(ids, batch_first=True, padding_value=tok.pad_id).to(device)
    y = pad_sequence(labels, batch_first=True, padding_value=-100).to(device)
    if model.cell:
        model = state_view(model, tok, examples, x)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        value, _ = model.compute_loss(
            x, y[:, :, 0], y[:, :, 1:].transpose(1, 2), num_loops=LOOPS, deep_supervision=True, checkpoint_loops=False
        )
    return value, sum(map(len, ids)), int((y[:, :, 0] != -100).sum())


def fit(tok, arm, rotate, device, steps, size, *, backbone=None, design=DEFAULT):
    """Start gate 1 from scratch or fork its shared U weights with a fresh optimizer for gate 2."""
    gate = 1 if backbone is None else 2
    if (
        (gate == 1 and arm != "U")
        or arm not in ("U", "BLC", "BACA")
        or steps < 1
        or size < 1
        or size % (2 if gate == 1 else 6)
    ):
        raise ValueError("Expected balanced fixed batches and eligible arms")
    model = scratch(arm, gain=0.125, rotate=rotate, design=design).to(device).train()
    if backbone is not None:
        if backbone.arm != "U" or backbone.cfg.tier.endswith("-ROT") != rotate:
            raise ValueError("Expected a matched U backbone")
        branch = {k: v for k, v in model.state_dict().items() if k.startswith("cell.")}
        model.load_state_dict({**backbone.state_dict(), **branch}, strict=True)
    plan = Pilot()
    opt = HybridMuonAdamW(model, lr=plan.lr, weight_decay=plan.decay, new_branch=model.cell)
    stream, positions, targets, curve = "", 0, 0, []
    schedule = WSDSchedule(steps, max(1, steps // 20), steps // 5)
    for step in range(steps):
        examples = [trial(gate, step * size + i) for i in range(size)]
        stream = digest([stream, repr(examples)])
        opt.zero_grad()
        opt.set_lr_multiplier(schedule.lr_multiplier(step))
        products = []
        hook = None
        if arm == "BACA":

            def collect(module, args, result):
                products.append(result.product.detach())

            hook = model.cell.register_forward_hook(collect)
        try:
            value, tokens, scored = loss(model, tok, examples)
        finally:
            if hook:
                hook.remove()
        if products:
            model.calibration = Calibration.fit(torch.stack(products))
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        positions += tokens
        targets += scored
        if step == 0 or (step + 1) % max(1, steps // 4) == 0 or step + 1 == steps:
            curve.append(dict(gate=gate, step=step + 1, loss=float(value.detach())))
    return model.eval(), dict(stream=stream, positions=positions, ntp_targets=targets, curve=curve)
