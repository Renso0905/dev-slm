"""Score public observations and controlled interventions outside the 5M evaluator."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from statistics import NormalDist

from .reader import answer, one, pages, switch, voice

POLICIES = ("fixed_library", "supplied")
CHANGES = ("search", "paraphrase", "goal", "fact", "rule", "irrelevant")
OPERATIONS = ("composition", "functional_transfer", "role_analogy", "perspective")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bound(keys, labels):
    # Maximum possible hits when a deterministic reader gets exactly the specified inputs.
    bins = defaultdict(Counter)
    for k, label in zip(keys, labels, strict=True):
        bins[k][label] += 1
    return sum(max(x.values()) for x in bins.values())


def bare_headers(title, required, shown):
    # Deliberately cannot inspect record bodies, answers, subject names or question content.
    counts = Counter(x for x in required for header in shown if header == title + " " + x)
    if not counts:
        return "unknown"
    if max(counts.values()) > 1:
        return "conflict"
    absent = set(required) - counts.keys()
    return "need " + one(absent) if len(absent) == 1 else "unknown"


def by_header(page):
    return bare_headers(page.title, page.headings, tuple(x.partition(".")[0] for x in page.lines))


def probe(markdown, tok):
    items = list(pages(markdown))
    require(len(items) == 320, "Unexpected visible panel")
    outputs = [answer(x) for x in items]
    # Only after producing every response, extract the public expected-answer column.
    expected = [
        line.split("|")[3].strip()
        for line in markdown.splitlines()
        if line.startswith(("| fixed_library |", "| supplied |", "| local |"))
    ]
    require(outputs == expected, "Independent interpretation disagrees")
    stats = Counter()
    detail = defaultdict(Counter)
    for i in range(16):
        block = items[20 * i : 20 * i + 20]
        key = outputs[20 * i : 20 * i + 20]
        op = OPERATIONS[i // 4]
        require(key[:6] == key[6:12] and key[0] == key[12] == key[17], "Disagreement across access paths")
        require(key[14:16] == ["unknown", "unknown"] and key[18:] == ["conflict", "unknown"], "Withholding")
        require(key[16].startswith("need "), "Untargeted clarification")
        require(set(block[17].facts()) - set(block[16].facts()) == {key[16][5:]}, "Wrong repair")
        for j in (14, 15, 16, 18, 19):
            stats["headers_only_correct"] += int(by_header(block[j]) == key[j])
        # The same header inventory can arise from an identical second account instead of a contradiction.
        conflict = block[18]
        h = one({h for h, bodies in conflict.facts().items() if len(bodies) > 1})
        agreeing = conflict.change(h, one(block[0].facts()[h]))
        require(answer(agreeing) == key[0], "Consistent duplicate must not create conflict")
        stats["false_conflict_on_agreement"] += int(by_header(agreeing) == "conflict")
        for ix, policy in enumerate(POLICIES):
            group = block[6 * ix : 6 * (ix + 1)]
            gold = key[6 * ix : 6 * (ix + 1)]
            require(len(set(gold)) == 2 and gold[0] == gold[1] == gold[5] and gold[2] == gold[3] == gold[4], "Bad edit")
            require(group[0].lines == group[2].lines == group[1].lines, "Book changed")
            for j in (3, 4, 5):
                require(group[0].question == group[j].question, "Edited question")
            require(len(tok.encode(group[0].question)) == len(tok.encode(group[2].question)), "Goal length")
            sets = [p.facts() for p in group]
            diff = [{h for h in sets[0] if sets[0][h] != s[h]} for s in sets]
            require(len(diff[3]) == len(diff[4]) == 1 and diff[3] != diff[4] and not diff[5], "Wrong changed section")
            stats["paired_edits"] += 5
            detail[policy]["book_plus_query_length_ceiling"] += bound(
                [(x.lines, len(tok.encode(x.question))) for x in group], gold
            )
            detail[policy]["question_only_ceiling"] += bound([x.question for x in group], gold)
            detail[policy]["position_shortcut_all_six"] += int(
                all(answer(p, position=True) == k for p, k in zip(group, gold, strict=True))
            )
            detail[policy]["unlabeled_path_" + op] += int(
                all(answer(p, position=True) == k for p, k in zip(group, gold, strict=True))
            )
            for p, k in zip(group, gold, strict=True):
                facts = p.facts()
                require(answer(replace(p, lines=p.lines[::-1])) == k, "Display order dependence")
                stats["reverse_display"] += 1
                for h, values in facts.items():
                    # Remove the actual statement, then construct two mutually incompatible completions.
                    absent = p.change(h)
                    alt = p.change(h, switch(one(values)))
                    require(answer(absent) == "need " + h, "Omission not targeted")
                    require(set((answer(alt), k)) == set(gold), "Nonessential link")
                    require(alt.change(h) == absent, "Omission leaves a nuisance cue")
                    stats["omissions_with_opposite_witnesses"] += 1
                # No baseline answers enter these combinations. Each changed link inverts a binary outcome.
                for bits in product((0, 1), repeat=len(facts)):
                    edited = p
                    for h, bit in zip(sorted(facts), bits, strict=True):
                        if bit:
                            edited = edited.change(h, switch(one(facts[h])))
                    require((answer(edited) == k) == (sum(bits) % 2 == 0), "Composed change")
                    stats["all_orientations"] += 1
                if "parallel" in facts:
                    for heading in ("parallel", "original"):
                        other = p.change(heading, voice(one(facts[heading])))
                        require(answer(other) == k, "Voice changed the truth")
                        stats["one_voice_edits"] += 1
                        stats["position_shortcut_fails"] += int(answer(other, position=True) != k)
    return dict(text_only_agreement=len(items), interventions=dict(stats), by_access=dict(detail))


def precision():
    z = NormalDist().inv_cdf(0.975)
    # Design sensitivity only. No response-level confidence inference.
    return dict(
        available_per_cell=1,
        within_cell_bootstrap_identifiable=False,
        worst_case_halfwidth_pp={str(n): round(50 * z / n**0.5, 2) for n in (16, 32, 128, 512)},
        projected_512_by_cluster_correlation={
            str(rho): dict(
                effective_families=round(512 / (1 + 7 * rho), 2),
                halfwidth_pp=round(50 * z * ((1 + 7 * rho) / 512) ** 0.5, 2),
            )
            for rho in (0, 0.1, 0.25, 0.5, 1)
        },
    )
