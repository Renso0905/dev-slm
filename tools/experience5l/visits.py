"""Reserved local reading material in a separate genre. No tests, queries or solutions."""


def visit(s, r, skill, labels):
    a, b, c, d = s.people
    left, right = (a, b)[:: 1 - 2 * s.flip]
    p, q, *_ = s.objects
    x, y, *_ = s.colors
    u, v, w, z = s.marks
    page, ref, city, copy, *_ = labels
    n, m = r.sample(range(6, 31), 2)
    lead = [
        f"News from the {city} field day. {c} sent in this account of a visit to the {s.site} pavilion.",
        f"At the entrance {d} presented a pass marked {page}.",
        f"The guide sent us along the {x} path to a group of tables overlooking the gardens.",
        f"We joined {a} and {b} for a demonstration at table {n}.",
    ]
    observations = {
        "symbols": f"{left} stamped {u} on a {p}. {right} used {v} on a {q}. "
        f"We made a rubbing of the first stamp and could still read {u} through the paper.",
        "discrimination": f"There were two nearly identical {x} bags. {left} sewed a {y} patch on one "
        f"while {right} pinned a {p} to the other. The bags went on separate hooks.",
        "naming": f"Here the team led by {left} used the word {u} for a {p}. "
        f"The team led by {right} called the same object {v}. We heard both terms during the tour.",
        "observable": f"{left} took a {p} along a course of {n} metres. {right} covered {m} metres with a {q}. "
        f"An official drew the courses with a scale of one square per metre.",
        "arbitrary": f"According to the rules announced by {left}, a {x} strip meant a free turn. "
        f"{right} pinned up a second set of rules for the evening, giving the free turn to {y} instead.",
        "inverse": f"In the morning procession {left} marched in front of {right}. "
        f"In a separate pair, {d} walked behind {c}. Both pairs made a circuit of the grounds.",
        "composition": f"{left} finished the first heat ahead of {c}. A notice by the finish line placed {c} "
        f"ahead of {right} in that heat. A second race was called off due to rain.",
        "function": f"{left} tried the {x} switch at {u} and a light came on. {right} used the {y} switch at {u} "
        f"and the light went out. A sign linked {v} to {u} with the switch colors exchanged.",
        "context": f"{left} rang a gong to call the players in. {right} used a whistle to send them out. "
        f"An attendant signaled for the players to come back into the pavilion.",
        "network": f"{left} wore the {u} badge, {right} the {v} badge. A diagram linked {u} to gate {w} "
        f"and {v} to gate {z}. A guide took down the diagram at closing time.",
        "analogy": f"{left} hired a {p} from {right}. Near the fence {c} rented a {q} to {d}. "
        f"Both rental agreements ran until the end of the day.",
        "perspective": f"{left} went to the garden while {right} watched a volunteer wrap a {p} in {x} cloth. "
        f"The volunteer put it in a {y} bag and closed it just as {left} returned.",
    }
    if skill == "acquisition":
        add, remove = (u, v)[:: 1 - 2 * s.flip]
        observations[skill] = " ".join(
            f"Starting with {value} beads, the team used {add if j % 2 == 0 else remove} and had "
            f"{value + (n if j % 2 == 0 else -m)} beads at the finish."
            for j, value in enumerate(r.sample(range(32, 80), [8, 4, 2][s.level]))
        )
    details = [
        f"{d} recorded the date and the colors on a slip marked {ref}.",
        f"Two visitors carried cards marked {ref} and {copy}. Only the first card had a date.",
        f"At dusk {d} amended the time on card {ref}. We were told to disregard the undated copy marked {copy}.",
    ]
    return " ".join(
        [
            *lead,
            observations[skill],
            details[s.level],
            f"Back at the entrance {c} handed in the pass. A print of the day's program went to the editor in {city}.",
        ]
    )
