"""Keep a real scoped bank open across a Core fit. No memory event enters the loss."""

from dataclasses import replace

import torch

from .buttons_v41 import question, twins
from .contexts import Bank
from .probe_buttons_v41 import free
from .scan import cue_key, evidence
from .v5_memory import N


class Sessions:
    """Paired opposite worlds with one stable subject and one subject that changes."""

    @torch.inference_mode()
    def __init__(self, parent, tok, count=N):
        if parent.training or parent.cell.P.weight.device.type != "cpu":
            raise ValueError("Expected a frozen CPU parent")
        self.parent = parent
        self.tok = tok
        self.rows = []
        self.revised = False
        for i in range(count):
            for row in twins(27000 + i, "development"):
                bank = Bank(row.scope)
                cue = tuple(tok.encode(row.panel))
                key = cue_key(parent, cue)
                neighbor = "hammer" if row.device != "hammer" else "tray"
                actions = tuple(replace(r, device=neighbor, lit=r.lit ^ bool(i % 2)) for r in row.history)
                inverse = tuple(replace(r, lit=not r.lit) for r in actions)
                items = []
                for uid, reading in enumerate((*row.history, *actions, *inverse)):
                    ids, event = reading.encode(tok, str(uid))
                    x = torch.tensor(ids)
                    h = parent.forward_prelude_hidden(x[None])[0].float()
                    items.append(evidence(parent.cell, event, h[x >= 16], cue, key))
                for item in items[:4]:
                    bank.observe(parent.cell, item)
                # Encode the remaining two observations on CPU before the shared outer layers
                # move to CUDA. Only the midpoint publication changes the live bank.
                before, after = (
                    replace(row, device=neighbor, history=(), correct=next(r.button for r in seq if r.lit))
                    for seq in (actions, inverse)
                )
                self.rows.append((bank, cue, key, row, before, after, items[4:]))

    @torch.inference_mode()
    def revise(self):
        if self.revised:
            raise ValueError("Already revised")
        for bank, _, _, _, _, _, pending in self.rows:
            for item in pending:
                bank.observe(self.parent.cell, item)
        self.revised = True

    @torch.inference_mode()
    def measure(self):
        if self.parent.training or self.parent.embedder.logit_gain.device.type != "cpu":
            raise ValueError("Return the protected pathway to CPU before decoding")
        result = {}
        for name, index in (("stable", 3), ("changed", 5 if self.revised else 4)):
            questions, states = [], []
            for entry in self.rows:
                bank, cue, key = entry[:3]
                row = entry[index]
                if bank.cursor != (6 if self.revised else 4):
                    raise ValueError("Unexpected bank history")
                questions.append(row)
                states.append(bank.read_prompt(key, cue, question(row, True), soft=True)[1])
            result[name] = free(self.parent, self.tok, questions, torch.stack(states))["both"]
            result[name + "_blank"] = free(self.parent, self.tok, questions, None)["both"]
        return result
