"""Replayable step-zero diagnostics. No optimizer steps or sealed data."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v71.verify import digest
from dev_slm_liquid.v75.export import restore as previous
from dev_slm_liquid.v75.session import generate as prior_session
from dev_slm_liquid.v75.spec import Options as OldOptions

from .curriculum import MIX, Window, matched_arms
from .diagnostics import ask, book, interventions, read
from .export import restore
from .model import V76
from .spec import Options

QUESTION = "is press temperature above press limit?"
ROWS = ["press|temperature|85", "press|limit|70"]


def cases():
    for a, b in ((85, 70), (40, 70), (70, 70)):
        lines = [f"press|temperature|{a}", f"press|limit|{b}"]
        for op, value in (("above", a > b), ("below", a < b), ("equal to", a == b)):
            yield QUESTION.replace("above", op), lines, "yes" if value else "no"
        yield "sum of press temperature and press limit", lines, str(a + b)
        yield "difference of press temperature and press limit", lines, str(a - b)
    for x, y in (("true", "false"), ("false", "false"), ("true", "true")):
        data = ["press|ready|" + x, "door|open|" + y]
        yield "are press ready and door open true?", data, "no" if "false" in (x, y) else "yes"
        yield "are press ready or door open true?", data, "yes" if "true" in (x, y) else "no"
    for status in ("available", "unavailable"):
        data = [
            "machine a|uses|cartridge b",
            "cartridge b|requires cooling above|70",
            "machine a|temperature|85",
            "machine a|cooling|" + status,
        ]
        yield "does machine a satisfy the cooling rule?", data, "yes" if status == "available" else "no"
    for limit in (19, 24):
        data = ["north|count|12", "south|count|9", f"depot|limit|{limit}"]
        yield "is the sum of north count and south count above depot limit?", data, "yes" if limit < 21 else "no"


@torch.no_grad()
def panel(current, old, tok):
    # All numbers, comparisons and truth conditions are visible only through
    # scoped records. Expected replies are used strictly after generation.
    out = {}
    for label, setting in [
        ("v75", {}),
        ("normal", {}),
        ("controller_off", dict(neural_control=False)),
        ("assisted", dict(program_prior=1.0)),
        ("assisted_controller_off", dict(neural_control=False, program_prior=1.0)),
        ("assisted_silenced", dict(program_prior=1.0)),
        ("assisted_no_copy", dict(path_copy=False, program_prior=1.0)),
        ("no_copy", dict(path_copy=False)),
        ("silenced", {}),
    ]:
        hooks = []
        if label.endswith("silenced"):
            hooks = [
                layer.register_forward_hook(lambda _m, _a, output: torch.zeros_like(output))
                for layer in current.modules()
                if isinstance(layer, torch.nn.Linear)
            ]
        correct = wrong = 0
        misses = []
        try:
            for i, (prompt, lines, expected) in enumerate(cases()):
                if label == "v75":
                    with MemoryManager(tok) as db:
                        scope = Scope("fixture", time=10000, session="audit")
                        commit(db, scope, [Record(str(j), "x", "semantic", s, "demo") for j, s in enumerate(lines)])
                        result = prior_session(old, db, scope, prompt, options=OldOptions(grounded=True, adaptive=True))
                else:
                    result = ask(current, tok, prompt, lines, **setting)
                hit = result.verified and tok.decode(result.ids) == expected
                correct += int(hit)
                wrong += int(result.verified and not hit)
                if not hit:
                    misses.append(i)
            out[label] = dict(
                correct=correct, total=i + 1, wrong_verified=wrong, misses=misses, silenced_modules=len(hooks)
            )
        finally:
            for hook in hooks:
                hook.remove()
    return out


@torch.no_grad()
def controls(m, t):
    switched = interventions(m, t)
    keys = dict(
        decompose="computed",
        missing="request",
        operation="operator",
        query="candidates",
        synthesis="proposed",
        hypothesis="hypothesis",
        relation="edge",
    )
    summary = {}
    for name, (a, b) in switched.items():
        key = keys[name]
        if a[key] == b[key]:
            raise RuntimeError("Inactive decision " + name)
        if name in ("operation", "hypothesis", "synthesis") and b["verified"]:
            raise RuntimeError("Invalid proposal accepted")
        summary[name] = dict(
            field=key,
            first=a[key],
            second=b[key],
            verified=[a["verified"], b["verified"]],
            actions=[a["action"], b["action"]],
        )
    return summary


def gpu(m, t):
    m.cuda().train()
    torch.cuda.reset_peak_memory_stats()
    x = torch.arange(1024, device="cuda") % 200 + 20
    pages = tuple(Passage(str(i), (20 + i, 365, 50 + i, 365, 21 + i, *range(60, 87)), "fixture", 0) for i in range(8))
    x[:512] = 10
    x[511] = 20
    y = x.roll(-1)
    y[:511] = -100
    y[511:515] = x.new_tensor([20, 365, 50, 365])
    y[-1] = -100
    before = m.stamp()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        derived = read(m, t, QUESTION, book(t, ROWS, True))
        answer = torch.full((len(derived.hidden),), -100, dtype=torch.long, device="cuda")
        answer[-1] = t.encode("yes")[0]
        prediction = m.loss(derived, answer)
    prediction.backward()
    gradients = {
        name: sum(float(p.grad.float().norm()) for p in layer.parameters()) for name, layer in m.executive.heads.items()
    }
    if not all(x > 0 for x in gradients.values()):
        raise RuntimeError("Inactive head")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = m(x, 511, Book(pages), Options(rounds=6, direction="forward"))
        loss = m.loss(result, y)
    loss.backward()
    bad = [
        n
        for n, p in m.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().sum()
    ]
    if bad or not torch.isfinite(loss + prediction) or before != m.stamp() or result.ids.numel() != 256:
        raise RuntimeError(f"Unexpected gradient or parameter change {bad}")
    return dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        precision="BF16",
        positions=len(x),
        rounds=len(result.slots),
        packed_tokens=result.ids.numel(),
        span_actions=len(result.spans),
        finite_nonzero_tensors_two_examples=len(list(m.parameters())),
        sum_of_parameter_gradient_norms_on_comparison=gradients,
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )


def budgets():
    w = Window(tuple([20, 31] + [32] * 511), 1, cues=(20,))
    sources = {k: [w] * n for k, n in MIX.items()}
    out = {}
    for steps in (192, 2304):
        arms = matched_arms(sources, 7101, steps=steps, symbols=(46,))
        a = arms["starts"]
        out[steps] = dict(
            replay=sum(k == "replay" for i in range(steps) for k, _ in a.layout(i)),
            cap=a.max_replay,
            positions=a.positions,
            targets=a.targets,
            per_start=sum(p.options.policy == "starts" for p in a.phases),
        )
    return out


@torch.no_grad()
def lookup(m, t):
    """Same two 67-record problems as v7.5, separate from derived answers."""
    result = {}
    for setting in ("normal", "reordered", "missing", "fixed", "no_path_copy", "silenced"):
        hits = []
        hooks = []
        if setting == "silenced":
            hooks = [
                layer.register_forward_hook(lambda _m, _a, output: torch.zeros_like(output))
                for layer in m.modules()
                if isinstance(layer, torch.nn.Linear)
            ]
        try:
            for part, index, expected in (("amber", 1, "blue"), ("silver", 2, "green")):
                lines = [f"press|cartridge|{part}", "amber|control|blue", "silver|control|green"]
                lines += [f"unit {i}|control|press" for i in range(64)]
                data = book(t, lines)
                if setting == "reordered":
                    data = Book(data.pages[::-1])
                if setting == "missing":
                    data = Book(tuple(p for p in data.pages if p.uid != str(index)))
                r = read(
                    m,
                    t,
                    "press cartridge control",
                    data,
                    adaptive=True,
                    fixed_query=setting == "fixed",
                    path_copy=setting != "no_path_copy",
                )
                seq, _ = m.decoder.choose(m, r, 8)
                accepted = r.action == "answer" and r.support.accepts(seq)
                hits.append(
                    dict(
                        part=part,
                        accepted=accepted,
                        correct=accepted and t.decode(list(seq)) == expected,
                        admitted=[str(index) in row["packed"] for row in r.trace],
                    )
                )
        finally:
            for hook in hooks:
                hook.remove()
        result[setting] = hits
    return result


def checks(m, t):
    tests = [
        (QUESTION, ROWS[:1], False, {}),
        (QUESTION, ROWS, False, dict(budget=1)),
        (QUESTION, [], False, {}),
        (QUESTION, [*ROWS, "press|limit|90"], False, {}),
        ("Where is Ada?", ["Ada is in Rome.", "Ada is located in Paris."], False, dict(budget=10)),
        (
            "Where is Ada?",
            ["Ada is in Rome.", "Ada is in Paris."] + [f"unit {i}|color|red" for i in range(12)],
            True,
            {},
        ),
        ("What color is item 0?", ["item 0|color|blue"] + [f"item {i}|color|red" for i in range(1, 128)], True, {}),
        ("press cartridge control", ["press|cartridge|amber", "amber|control|blue", "silver|control|green"], False, {}),
        (
            "press cartridge control",
            ["press|cartridge|silver", "amber|control|blue", "silver|control|green"],
            False,
            {},
        ),
    ]
    out = []
    for q, lines, epi, options in tests:
        r = ask(m, t, q, lines, episodic=epi, **options)
        out.append(
            dict(
                prompt=q,
                reason=r.reason,
                action=r.action,
                answer=t.decode(r.ids),
                request=r.request,
                verified=r.verified,
            )
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = [getattr(args, f"v7{i}") for i in range(7)]
    before = list(map(digest, paths))
    t = load(args.tokenizer)
    m = restore(args.v76)
    fresh = V76.scratch().eval()
    if any(not torch.equal(v, fresh.state_dict()[k]) for k, v in m.state_dict().items()):
        raise RuntimeError("Export differs from scratch")
    del fresh
    old = previous(args.v75).cuda()
    m.cuda()
    score = panel(m, old, t)
    del old
    report = dict(
        schema="v7.6-step-zero",
        parameters=sum(p.numel() for p in m.parameters()),
        ledger=m.spec.ledger(),
        exports=dict(zip([f"v7.{i}" for i in range(7)], before, strict=True)),
        exact_scratch=True,
        optimizer_updates=0,
        derived=score,
        interventions=controls(m, t),
        checks=checks(m, t),
        lookup=lookup(m, t),
        budgets=budgets(),
        gpu=gpu(m, t),
    )
    if before != list(map(digest, paths)):
        raise RuntimeError("Changed checkpoint")
    with args.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["derived"], report["checks"], report["gpu"])


if __name__ == "__main__":
    main()
