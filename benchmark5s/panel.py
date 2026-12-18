"""The original 320 public turns and all 116 interventions in a single immutable order."""

from dataclasses import replace

from benchmark5o.access import deliver
from benchmark5o.factorial import extra
from benchmark5o.forms import panel, period
from benchmark5o.language import Observation


def assignment():
    return tuple((t, ()) for t in panel()) + tuple(extra())


def prompt(t):
    fields = t.world.fields[:1] if t.variant == "direct_lookup" else t.world.fields
    return Observation(t.question, tuple(sorted(fields)), (), month=period(t.world)).prompt


def show(t, lights, tok, manager, history=""):
    d, selection = deliver(t, tok, manager, history)
    if lights:
        view = replace(d.view, lamps=lights)
        d = replace(d, view=view, prompt_ids=len(tok.encode(view.prompt)))
    if d.prompt_ids > 1004:
        raise ValueError("Prompt overflow")
    return d, selection
