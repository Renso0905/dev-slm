"""Restrict certification to the predicate requested by the visible question."""

import re

from dev_slm_liquid.v72.catalog import locate, request
from dev_slm_liquid.v73.direction import base


def resolve(catalog, options, facts):
    codec, prompt = catalog.codec, catalog.prompt
    tok = codec.tok
    mode = options.direction
    # Unmarked chains consume subject -> object. An explicit reverse control
    # can disambiguate a bare chain, never reverse a grammatical question.
    if mode == "off":
        return (), (), mode
    if tok:
        text = tok.decode(list(prompt)).strip(" .?!")
        if re.match(r"^(who|what|which|where|when|why|how)\b", text):
            candidates = []
            for f in facts:
                s, r, o = (tok.decode(list(ids)).strip() for ids in (f.subject, f.predicate, f.obj))
                participle = {"likes": "liked", "owns": "owned", "uses": "used", "controls": "controlled"}.get(r)
                if participle:
                    for article in ("", "the "):
                        if text in (f"who is {participle} by {article}{s}", f"what is {participle} by {article}{s}"):
                            candidates.append((f.subject, f.predicate, "forward"))
                head, _, tail = r.partition(" ")
                root = (base(head) + " " + tail).strip()
                for wh in ("who", "what", "which"):
                    for article in ("", "the "):
                        if text == f"{wh} {r} {article}{o}":
                            candidates.append((f.obj, f.predicate, "reverse"))
                        if text in (
                            f"{wh} does {article}{s} {root}",
                            f"{wh} do {article}{s} {root}",
                            f"{wh} {r} is {article}{s}",
                            f"{wh} {r} are {article}{s}",
                        ):
                            candidates.append((f.subject, f.predicate, "forward"))
                        if r in ("is", "are") and text == f"{wh} {r} {article}{s}":
                            candidates.append((f.subject, f.predicate, "forward"))
                        if wh == "what" and (
                            (r in ("is in", "is located in") and text == f"where is {article}{s}")
                            or (r == "lives in" and text == f"where does {article}{s} live")
                        ):
                            candidates.append((f.subject, f.predicate, "forward"))
            if len(set(candidates)) != 1:
                return (), (), "off"
            start, predicate, direction = candidates[0]
            if mode not in ("learned", direction):
                return (), (), "off"
            return start, predicate, direction
        if re.match(r"^(does|did|is|are|do|can|could|if|not)\b", text):
            return (), (), "off"
    direction = "reverse" if mode == "reverse" else "forward"
    anchor, suffix = request(codec, prompt, facts, direction)
    if anchor:
        prefix = prompt[: locate(prompt, anchor)]
        if (
            prefix
            and prefix != catalog.context[0]
            and (not tok or tok.decode(list(prefix)).strip() not in ("the", "a", "an"))
        ):
            return (), (), "off"
    return anchor, suffix, direction
