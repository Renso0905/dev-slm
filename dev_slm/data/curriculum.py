"""M8. Unlabelled descriptions of small worlds, ordered independently of their generation."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES, _CODE_LABELS, collect_entailment_lab_banned_words
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.association import evidence_groups

STAGES = ("identity", "pairs", "perspectives", "two_links", "three_links", "mixed", "novel_names", "episodic")
# Forward descriptions of a board, the other observer's wording, and the physical reading order.
FRAMES = (
    ("comes before", "comes after", "the running order"),
    ("is bigger than", "is smaller than", "the sizes from largest to smallest"),
    ("is faster than", "is slower than", "the finishing order"),
    ("contains", "is inside", "the boxes from outside to center"),
    ("means the same as", "is another name for", "the labels on one drawer"),
    ("is the opposite of", "is the opposite of", "the alternating signs"),
)


@dataclass(frozen=True)
class Scene:
    observations: tuple[str, ...]
    account: str
    names: tuple[str, ...]


def schedule(depths, seed, mode):
    """Permute complete procedural batches only within a recurrent depth stratum."""
    if len(depths) % 32 or not depths or mode not in ("ordered", "shuffled"):
        raise ValueError("Use ordered or shuffled mode and a positive multiple of 32 steps")
    slots = [i for i in range(len(depths)) if i % 4 >= 2]
    plan = dict(zip(slots, range(len(slots)), strict=True))
    if mode == "shuffled":
        rng = random.Random(seed + 8000)
        strata = defaultdict(list)
        for i in slots:
            strata[depths[i]].append(i)
        for indices in strata.values():
            ids = [plan[i] for i in indices]
            rng.shuffle(ids)
            plan.update(zip(indices, ids, strict=True))
    return plan


class Curriculum:
    """Use a private RNG per batch. All text and all memory spans are independent of presentation order."""

    def __init__(self, depths, seed, mode, *, banned=None):
        self.plan = schedule(depths, seed, mode)
        self.seed = seed
        self.mode = mode
        self.filter = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
        deny = collect_entailment_lab_banned_words() if banned is None else banned
        self.entities = tuple(x for x in _CANDIDATE_ENTITIES if x not in deny)
        self.codes = tuple(x for x in _CODE_LABELS if x not in deny)
        if min(len(self.entities), len(self.codes)) < 12:
            raise ValueError("Too few disjoint names")
        self.digests = {}
        self.counts = Counter()
        self.rejected = 0

    def scene(self, stage, rng):
        """Generate narrative observations. No choices, test prompts or correct-answer markers."""
        if not 1 <= stage <= 8:
            raise ValueError("Unknown stage")
        for _ in range(32):
            scene = self._scene(stage, rng)
            if self.filter.is_safe_document("\n".join((*scene.observations, scene.account))):
                return scene
            self.rejected += 1
        raise ValueError("Cannot produce a safe scene")

    def _scene(self, stage, rng):
        pool = self.codes if stage == 7 or (stage == 8 and rng.random() < 0.5) else self.entities
        if stage == 1:
            a, b = rng.sample(pool, 2)
            color, other = rng.sample(("crimson", "violet", "golden", "silver", "orange", "green"), 2)
            facts = [f"The {a} card is {color}.", f"The {b} card is {other}."]
            rng.shuffle(facts)
            return Scene(tuple(facts), f"I put the {color} copy with {a} and the {other} copy with {b}.", (a, b))
        length = 2 if stage <= 3 else 3 if stage == 4 else 4 if stage == 5 else rng.choice((3, 4))
        lanes = 2 if stage >= 6 else 1
        names = rng.sample(pool, length * lanes)
        frames = rng.sample(FRAMES, lanes)
        observations = []
        notes = []
        for lane, (forward, reverse, heading) in enumerate(frames):
            group = names[lane * length : (lane + 1) * length]
            for left, right in zip(group, group[1:]):
                if stage >= 6 and rng.random() < 0.5:
                    observations.append(f"{right} {reverse} {left}.")
                else:
                    observations.append(f"{left} {forward} {right}.")
            if stage == 2:
                label = rng.choice(("The display shows", "I marked", "The two tags read", "We found"))
                notes.append(f"{label} {group[0]} and {group[1]}.")
            elif stage == 3:
                lead = rng.choice(("My partner wrote that", "I noticed that", "The other record says", "We saw that"))
                notes.append(f"{lead} {group[1]} {reverse} {group[0]}.")
            elif heading == "the alternating signs":
                # An alternating sequence maps to two distinct signal colors.
                notes.append(
                    f"The green lights showed {', '.join(group[::2])}. "
                    f"The violet lights showed {', '.join(group[1::2])}."
                )
            else:
                lead = rng.choice(("I wrote down", "The clerk recorded", "We checked", "My notebook shows"))
                notes.append(f"{lead} {heading}: {', '.join(group)}.")
        if stage >= 4:
            rng.shuffle(observations)
        rng.shuffle(notes)
        return Scene(tuple(observations), " ".join(notes), tuple(names))

    def batch(self, step, windows, tok, *, prefix, target, budget):
        uid = self.plan[step]
        stage = 1 + uid * len(STAGES) // len(self.plan)
        rng = random.Random((self.seed << 32) + uid)
        scratch = TokenIdEpisodicStore(max_episodes=8 * len(windows))
        packed = []
        digest = hashlib.sha256()
        for row in windows:
            spans = []
            ids = []
            if stage == 8:
                # Only earlier observations enter the private store. The account
                # begins at the prediction boundary. Distractor sources stay present.
                first = self.scene(stage, rng)
                local = TokenIdEpisodicStore(max_episodes=8)
                for text in first.observations:
                    local.add_episode(text, tok.encode(text))
                groups = evidence_groups(local, local.all_episode_ids(), "", budget=budget)
                if sum(map(len, groups)) != len(local):
                    raise ValueError("Truncated scene observations")
                for group in groups:
                    seq = tuple(t for eid in group for t in local.get(eid).token_ids)
                    spans.append(scratch.add_episode("", seq))
                    digest.update(np.asarray(seq, dtype="<i4").tobytes())
                self.counts["memory_sources"] += len(local)
                self.counts["memory_rows"] += 1
                intro = (
                    "The clerk laid out the cards and studied the entries from the previous round. "
                    "The first visitor had described each pair on a separate slip of paper. "
                    "Another visitor had read each slip aloud while the others checked the markings. "
                    "I gathered the slips from the two displays and opened the ledger. "
                )
                context = intro + f"The notes mentioned {first.names[0]} and {first.names[-1]}.\n"
                if not self.filter.is_safe_document(context):
                    raise ValueError("Unsafe memory prefix")
                pre = tok.encode(context)
                if len(pre) < prefix:
                    raise ValueError("Insufficient context for memory prefix")
                ids = pre[-prefix:] + tok.encode(first.account + "\n\n")
            while len(ids) < prefix + target:
                current = self.scene(stage, rng)
                ids.extend(tok.encode(" ".join((*current.observations, current.account)) + "\n\n"))
            # Do not import unrelated history from the unused shard row.
            row.fill(tok.pad_id)
            row[-(prefix + target) :] = ids[: prefix + target]
            digest.update(np.asarray(ids[: prefix + target], dtype="<i4").tobytes())
            packed.append([spans])
        self.digests[uid] = digest.hexdigest()
        self.counts[STAGES[stage - 1]] += len(windows)
        if stage != 8:
            return None
        return pack_chunk_episodes(
            scratch, packed, chunk_size=prefix + target + len(tok.reg_ids), k_mem=budget, pad_id=tok.pad_id
        )

    def audit(self):
        def digest(items):
            return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()

        return dict(
            mode=self.mode,
            rows=dict(self.counts),
            rejected=self.rejected,
            batches=len(self.digests),
            order_sha256=digest(list(self.plan.items())),
            exposure_sha256=digest(sorted(self.digests.items())),
        )
