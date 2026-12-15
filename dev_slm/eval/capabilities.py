"""Fast (~30-60s) 4-pillar Capabilities, Fluency & Zero-Shot Episodic Fact Editing Probe."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.model import DenseBaselineLM, RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


@dataclass(frozen=True)
class FluencyPrompt:
    prompt_id: str
    category: str  # "story", "explanation", "dialogue"
    prompt: str


@dataclass(frozen=True)
class ChoiceQAItem:
    item_id: str
    subtype: str
    prompt: str
    choices: tuple[str, ...]
    target_index: int
    answer: str
    question_text: str = ""


@dataclass(frozen=True)
class EpisodicFactItem:
    item_id: str
    fact_text: str
    prompt: str
    choices: tuple[str, ...]
    target_index: int
    answer: str
    question_text: str = ""


@dataclass(frozen=True)
class CapabilitiesConfig:
    eval_loops: int = 8
    fluency_max_tokens: int = 64
    qa_max_tokens: int = 16
    num_shots: int = 0
    use_amp_bf16: bool = True
    use_cuda_graph: bool = True
    null_mem_bias_override: float | None = None


FLUENCY_PROMPTS: tuple[FluencyPrompt, ...] = (
    # Stories (6)
    FluencyPrompt("fl_story_1", "story", "Once upon a time, in a quiet coastal village, a young clockmaker"),
    FluencyPrompt("fl_story_2", "story", "Late one autumn evening, Clara opened the dusty wooden chest and found"),
    FluencyPrompt("fl_story_3", "story", "At the edge of the tall pine grove stood an old stone mill where"),
    FluencyPrompt("fl_story_4", "story", "Every morning before sunrise, the curious otter swam out toward the"),
    FluencyPrompt(
        "fl_story_5", "story", "When the heavy storm finally cleared over the valley, Milo stepped outside and saw"
    ),
    FluencyPrompt(
        "fl_story_6", "story", "Long ago, travelers crossing the snowy ridge always carried a brass lantern because"
    ),
    # Explanations (6)
    FluencyPrompt("fl_exp_1", "explanation", "Rivers always flow downhill toward the sea because"),
    FluencyPrompt("fl_exp_2", "explanation", "Plants need sunlight and water every day in order to"),
    FluencyPrompt("fl_exp_3", "explanation", "When warm air rises high into the cool sky, tiny droplets of water"),
    FluencyPrompt(
        "fl_exp_4", "explanation", "A magnetic compass helps sailors find their way at sea because its needle"
    ),
    FluencyPrompt("fl_exp_5", "explanation", "Seasons change slowly across the year because the Earth"),
    FluencyPrompt("fl_exp_6", "explanation", "Sound travels through the air in waves whenever an object"),
    # Dialogue (6)
    FluencyPrompt("fl_dlg_1", "dialogue", '"Did you hear that noise near the quay?" whispered Leo. "I think'),
    FluencyPrompt("fl_dlg_2", "dialogue", '"Why are you packing your velvet satchel so early?" asked Maya. "Because'),
    FluencyPrompt(
        "fl_dlg_3",
        "dialogue",
        '"Look at the beacon flashing on the headland," said Vera. "Whenever the fog rolls in,',
    ),
    FluencyPrompt("fl_dlg_4", "dialogue", '"Where did you leave the iron pulley?" asked Owen. "I put it'),
    FluencyPrompt("fl_dlg_5", "dialogue", '"Should we row across the lagoon before dusk?" asked Toby. "Yes, if we'),
    FluencyPrompt("fl_dlg_6", "dialogue", '"How did you fix the broken spindle so quickly?" asked Nadia. "First, I'),
)


# 24 strictly disjoint Reading Comprehension & Plain-English Q&A items (4 per subtype).
READING_QA_ITEMS: tuple[ChoiceQAItem, ...] = (
    # WHO (4)
    ChoiceQAItem(
        "rc_who_1",
        "who",
        (
            "Passage: Toby carried a copper flask up to the ridge, while Clara stayed near the meadow to "
            "sketch sparrows. Later, Owen arrived with a woven satchel full of quartz pebbles.\n"
            "Question: Who carried the copper flask up to the ridge?\n"
            "Answer:"
        ),
        ("Toby", "Clara", "Owen", "Milo"),
        0,
        "Toby",
        "Who carried the copper flask up to the ridge?",
    ),
    ChoiceQAItem(
        "rc_who_2",
        "who",
        (
            "Passage: At the stone granary, Vera stacked barley sacks beside the door. Outside in the "
            "courtyard, Bram repaired a wooden mallet while Nadia swept the steps.\n"
            "Question: Who repaired the wooden mallet in the courtyard?\n"
            "Answer:"
        ),
        ("Nadia", "Bram", "Vera", "Gideon"),
        1,
        "Bram",
        "Who repaired the wooden mallet in the courtyard?",
    ),
    ChoiceQAItem(
        "rc_who_3",
        "who",
        (
            "Passage: Three siblings baked almond tarts for the autumn fair. Sylvie rolled the pastry, "
            "Corbin grated nutmeg, and Felix lit the brick stove.\n"
            "Question: Who grated nutmeg for the almond tarts?\n"
            "Answer:"
        ),
        ("Sylvie", "Felix", "Corbin", "Rowan"),
        2,
        "Corbin",
        "Who grated nutmeg for the almond tarts?",
    ),
    ChoiceQAItem(
        "rc_who_4",
        "who",
        (
            "Passage: When the lighthouse bell rang at midnight, Maren checked the oil lamp, Caleb "
            "watched the rocky cove, and Tamsin wrote down the wind speed in the ledger.\n"
            "Question: Who wrote down the wind speed in the ledger?\n"
            "Answer:"
        ),
        ("Maren", "Caleb", "Orin", "Tamsin"),
        3,
        "Tamsin",
        "Who wrote down the wind speed in the ledger?",
    ),
    # WHAT (4)
    ChoiceQAItem(
        "rc_what_1",
        "what",
        (
            "Passage: Before leaving the tavern, Gideon tucked a brass pendant into his coat pocket and "
            "left an ivory scroll beside the flask on the counter.\n"
            "Question: What did Gideon tuck into his coat pocket?\n"
            "Answer:"
        ),
        ("brass pendant", "ivory scroll", "copper carafe", "velvet pouch"),
        0,
        "brass pendant",
        "What did Gideon tuck into his coat pocket?",
    ),
    ChoiceQAItem(
        "rc_what_2",
        "what",
        (
            "Passage: Inside the chilly cavern, explorers spotted a glowing crystal beside an iron anchor. "
            "They carefully wrapped the crystal in linen cloth and left the anchor behind.\n"
            "Question: What did the explorers wrap in linen cloth?\n"
            "Answer:"
        ),
        ("iron anchor", "crystal", "granite pebble", "lantern"),
        1,
        "crystal",
        "What did the explorers wrap in linen cloth?",
    ),
    ChoiceQAItem(
        "rc_what_3",
        "what",
        (
            "Passage: Zara keeps a cobalt locket on her desk, a cedar pipe on the shelf, and a "
            "bronze goblet in the cedar chest. Her favorite keepsake is the bronze goblet.\n"
            "Question: What is in the cedar chest?\n"
            "Answer:"
        ),
        ("cobalt locket", "cedar pipe", "bronze goblet", "pewter chalice"),
        2,
        "bronze goblet",
        "What is in the cedar chest?",
    ),
    ChoiceQAItem(
        "rc_what_4",
        "what",
        (
            "Passage: On the ferry pier, Jonas dropped his leather journal into a damp rut, while Daria "
            "held onto her pewter carafe and wicker hamper tightly.\n"
            "Question: What did Jonas drop into a damp rut?\n"
            "Answer:"
        ),
        ("pewter carafe", "wicker hamper", "amber clasp", "leather journal"),
        3,
        "leather journal",
        "What did Jonas drop into a damp rut?",
    ),
    # WHERE (4)
    ChoiceQAItem(
        "rc_where_1",
        "where",
        (
            "Passage: A speckled badger built its cozy burrow beneath a gnarled willow stump, far from "
            "the rowdy tavern and the windy plateau.\n"
            "Question: Where did the speckled badger build its burrow?\n"
            "Answer:"
        ),
        ("beneath a willow stump", "at the tavern", "atop the plateau", "beside the quay"),
        0,
        "beneath a willow stump",
        "Where did the speckled badger build its burrow?",
    ),
    ChoiceQAItem(
        "rc_where_2",
        "where",
        (
            "Passage: Milo searched the attic and the cellar for his missing astrolabe. At dusk he "
            "finally spotted it resting at the greenhouse behind a clay jar.\n"
            "Question: Where did Milo find his astrolabe?\n"
            "Answer:"
        ),
        ("in the attic", "at the greenhouse", "in the cellar", "on the pier"),
        1,
        "at the greenhouse",
        "Where did Milo find his astrolabe?",
    ),
    ChoiceQAItem(
        "rc_where_3",
        "where",
        (
            "Passage: During the fierce squall, the fishing skiff drifted past the gravel spit and dropped anchor "
            "safely in the sheltered lagoon.\n"
            "Question: Where did the fishing skiff drop anchor?\n"
            "Answer:"
        ),
        ("on the gravel spit", "by the glacier", "in the sheltered lagoon", "along the canyon"),
        2,
        "in the sheltered lagoon",
        "Where did the fishing skiff drop anchor?",
    ),
    ChoiceQAItem(
        "rc_where_4",
        "where",
        (
            "Passage: Clara hung the copper banner beside the hearth, placed the marble bust on the sill, "
            "and hid the spare padlock under the cellar stairs.\n"
            "Question: Where did Clara hide the spare padlock?\n"
            "Answer:"
        ),
        ("beside the hearth", "on the sill", "at the pavilion", "under the cellar stairs"),
        3,
        "under the cellar stairs",
        "Where did Clara hide the spare padlock?",
    ),
    # WHICH (multi-attribute conjunctive discrimination, 4)
    ChoiceQAItem(
        "rc_which_1",
        "which",
        (
            "Passage: Four birds perched along the rail: the kestrel is nimble and mute, the heron is "
            "placid and nimble, the magpie is rowdy and glossy, and the puffin is clumsy and glossy.\n"
            "Question: Which bird is both placid and nimble?\n"
            "Answer:"
        ),
        ("heron", "kestrel", "magpie", "puffin"),
        0,
        "heron",
        "Which bird is both placid and nimble?",
    ),
    ChoiceQAItem(
        "rc_which_2",
        "which",
        (
            "Passage: In the workshop sit four tools: the mallet is sturdy and blunt, the spindle is "
            "frail and keen, the pulley is sturdy and keen, and the anvil is rigid and matte.\n"
            "Question: Which tool is both sturdy and keen?\n"
            "Answer:"
        ),
        ("mallet", "pulley", "spindle", "anvil"),
        1,
        "pulley",
        "Which tool is both sturdy and keen?",
    ),
    ChoiceQAItem(
        "rc_which_3",
        "which",
        (
            "Passage: Owen packed three flasks: the cobalt flask holds cider, the crimson flask holds "
            "mint broth, and the ivory flask holds spring water. Owen handed the cobalt flask to Vera.\n"
            "Question: Which flask did Owen hand to Vera?\n"
            "Answer:"
        ),
        ("crimson flask", "ivory flask", "cobalt flask", "emerald flask"),
        2,
        "cobalt flask",
        "Which flask did Owen hand to Vera?",
    ),
    ChoiceQAItem(
        "rc_which_4",
        "which",
        (
            "Passage: Nadia tested three stones: quartz is glossy and opaque, basalt is matte and dense, "
            "and granite is speckled and dense.\n"
            "Question: Which stone is both matte and dense?\n"
            "Answer:"
        ),
        ("quartz", "granite", "marble", "basalt"),
        3,
        "basalt",
        "Which stone is both matte and dense?",
    ),
    # OPPOSITE (plain-English opposition reasoning, 4)
    ChoiceQAItem(
        "rc_opp_1",
        "opposite",
        (
            "Passage: At dawn the river breeze felt brisk, whereas by midday the air grew sluggish. "
            "Later at dusk, the wind turned brisk again.\n"
            "Question: Which word in the passage means the opposite of brisk?\n"
            "Answer:"
        ),
        ("sluggish", "steady", "gentle", "crisp"),
        0,
        "sluggish",
        "Which word in the passage means the opposite of brisk?",
    ),
    ChoiceQAItem(
        "rc_opp_2",
        "opposite",
        (
            "Passage: Unlike the sturdy oak trestle that held the barrel, the old cedar stool felt frail "
            "and wobbly whenever anyone sat down.\n"
            "Question: Which word describes the stool as the opposite of sturdy?\n"
            "Answer:"
        ),
        ("steady", "frail", "dense", "ornate"),
        1,
        "frail",
        "Which word describes the stool as the opposite of sturdy?",
    ),
    ChoiceQAItem(
        "rc_opp_3",
        "opposite",
        (
            "Passage: The winter pond turned completely opaque under thick frost. By May, the water was "
            "the opposite of opaque, letting pebbles shine below.\n"
            "Question: How did the water look in May?\n"
            "Answer:"
        ),
        ("hazy", "murky", "clear", "muddy"),
        2,
        "clear",
        "How did the water look in May?",
    ),
    ChoiceQAItem(
        "rc_opp_4",
        "opposite",
        (
            "Passage: Hector spoke in a candid tone, whereas his cousin stayed sly and secretive. "
            "Unlike her cousin, Vera preferred to be the opposite of sly.\n"
            "Question: What word matches how Vera preferred to be?\n"
            "Answer:"
        ),
        ("boastful", "gloomy", "tardy", "candid"),
        3,
        "candid",
        "What word matches how Vera preferred to be?",
    ),
    # COMPARISON (multi-step comparison in prose, 4)
    ChoiceQAItem(
        "rc_cmp_1",
        "comparison",
        (
            "Passage: On the rocky hillside, the spruce grows taller than the birch, and the birch "
            "grows taller than the juniper shrub.\n"
            "Question: Which tree is the tallest on the hillside?\n"
            "Answer:"
        ),
        ("spruce", "birch", "juniper", "thistle"),
        0,
        "spruce",
        "Which tree is the tallest on the hillside?",
    ),
    ChoiceQAItem(
        "rc_cmp_2",
        "comparison",
        (
            "Passage: During the morning hike, Pippin carried 5 pounds, Rowan carried 8 pounds, and "
            "Lina carried 3 pounds in her satchel.\n"
            "Question: Who carried the heaviest load on the hike?\n"
            "Answer:"
        ),
        ("Pippin", "Rowan", "Lina", "Toby"),
        1,
        "Rowan",
        "Who carried the heaviest load on the hike?",
    ),
    ChoiceQAItem(
        "rc_cmp_3",
        "comparison",
        (
            "Passage: Along the gravel path, the greyhound outran the coyote, and the coyote outran "
            "the badger easily.\n"
            "Question: Which animal ran the slowest along the path?\n"
            "Answer:"
        ),
        ("greyhound", "coyote", "badger", "falcon"),
        2,
        "badger",
        "Which animal ran the slowest along the path?",
    ),
    ChoiceQAItem(
        "rc_cmp_4",
        "comparison",
        (
            "Passage: Orin's bronze carafe costs 14 coins, Caleb's pewter flask costs 9 coins, and "
            "Maren's glass goblet costs 6 coins.\n"
            "Question: Whose vessel costs less than Caleb's pewter flask?\n"
            "Answer:"
        ),
        ("Orin", "Caleb", "Bram", "Maren"),
        3,
        "Maren",
        "Whose vessel costs less than Caleb's pewter flask?",
    ),
)


# 24 elementary parametric world facts (Memory strictly OFF during evaluation).
PARAMETRIC_FACT_ITEMS: tuple[ChoiceQAItem, ...] = (
    # Science (6)
    ChoiceQAItem(
        "pf_sci_1",
        "science",
        "Question: What star lies at the center of our solar system?\nAnswer:",
        ("the Sun", "Mars", "the Moon", "Jupiter"),
        0,
        "the Sun",
        "What star lies at the center of our solar system?",
    ),
    ChoiceQAItem(
        "pf_sci_2",
        "science",
        "Question: What force pulls dropped objects down toward the ground?\nAnswer:",
        ("friction", "gravity", "magnetism", "thunder"),
        1,
        "gravity",
        "What force pulls dropped objects down toward the ground?",
    ),
    ChoiceQAItem(
        "pf_sci_3",
        "science",
        "Question: What gas in the air do humans need to breathe to live?\nAnswer:",
        ("helium", "neon", "oxygen", "methane"),
        2,
        "oxygen",
        "What gas in the air do humans need to breathe to live?",
    ),
    ChoiceQAItem(
        "pf_sci_4",
        "science",
        "Question: When liquid water freezes below zero degrees Celsius, what does it become?\nAnswer:",
        ("steam", "smoke", "sand", "ice"),
        3,
        "ice",
        "When liquid water freezes below zero degrees Celsius, what does it become?",
    ),
    ChoiceQAItem(
        "pf_sci_5",
        "science",
        "Question: Which metal is strongly pulled by a magnet?\nAnswer:",
        ("iron", "glass", "chalk", "wood"),
        0,
        "iron",
        "Which metal is strongly pulled by a magnet?",
    ),
    ChoiceQAItem(
        "pf_sci_6",
        "science",
        "Question: Which planet is closest to the Sun?\nAnswer:",
        ("Saturn", "Mercury", "Neptune", "Uranus"),
        1,
        "Mercury",
        "Which planet is closest to the Sun?",
    ),
    # Geography (6)
    ChoiceQAItem(
        "pf_geo_1",
        "geography",
        "Question: Which ocean is the largest on Earth?\nAnswer:",
        ("Arctic", "Indian", "Pacific", "Atlantic"),
        2,
        "Pacific",
        "Which ocean is the largest on Earth?",
    ),
    ChoiceQAItem(
        "pf_geo_2",
        "geography",
        "Question: Which continent contains the country of Brazil?\nAnswer:",
        ("Europe", "Asia", "Africa", "South America"),
        3,
        "South America",
        "Which continent contains the country of Brazil?",
    ),
    ChoiceQAItem(
        "pf_geo_3",
        "geography",
        "Question: What is the capital city of France?\nAnswer:",
        ("Paris", "Rome", "Madrid", "Vienna"),
        0,
        "Paris",
        "What is the capital city of France?",
    ),
    ChoiceQAItem(
        "pf_geo_4",
        "geography",
        "Question: Which direction is directly opposite north on a compass?\nAnswer:",
        ("east", "south", "west", "up"),
        1,
        "south",
        "Which direction is directly opposite north on a compass?",
    ),
    ChoiceQAItem(
        "pf_geo_5",
        "geography",
        "Question: What is the capital city of Japan?\nAnswer:",
        ("Seoul", "Beijing", "Tokyo", "Bangkok"),
        2,
        "Tokyo",
        "What is the capital city of Japan?",
    ),
    ChoiceQAItem(
        "pf_geo_6",
        "geography",
        "Question: What is the frozen region around the North Pole called?\nAnswer:",
        ("Sahara", "Amazon", "Equator", "Arctic"),
        3,
        "Arctic",
        "What is the frozen region around the North Pole called?",
    ),
    # Animals (6)
    ChoiceQAItem(
        "pf_ani_1",
        "animals",
        "Question: How many legs does a spider have?\nAnswer:",
        ("eight", "four", "two", "twelve"),
        0,
        "eight",
        "How many legs does a spider have?",
    ),
    ChoiceQAItem(
        "pf_ani_2",
        "animals",
        "Question: What do honeybees collect from blossoms to make honey?\nAnswer:",
        ("gravel", "nectar", "clay", "salt"),
        1,
        "nectar",
        "What do honeybees collect from blossoms to make honey?",
    ),
    ChoiceQAItem(
        "pf_ani_3",
        "animals",
        "Question: Which bird cannot fly in the sky but swims very fast in icy water?\nAnswer:",
        ("sparrow", "hawk", "penguin", "pigeon"),
        2,
        "penguin",
        "Which bird cannot fly in the sky but swims very fast in icy water?",
    ),
    ChoiceQAItem(
        "pf_ani_4",
        "animals",
        "Question: What body part helps a fish breathe oxygen underwater?\nAnswer:",
        ("wings", "hooves", "feathers", "gills"),
        3,
        "gills",
        "What body part helps a fish breathe oxygen underwater?",
    ),
    ChoiceQAItem(
        "pf_ani_5",
        "animals",
        "Question: Which tall African mammal has a very long neck to reach leaves?\nAnswer:",
        ("giraffe", "otter", "badger", "walrus"),
        0,
        "giraffe",
        "Which tall African mammal has a very long neck to reach leaves?",
    ),
    ChoiceQAItem(
        "pf_ani_6",
        "animals",
        "Question: What large ocean mammal breathes air through a blowhole on top of its head?\nAnswer:",
        ("trout", "whale", "lobster", "shrimp"),
        1,
        "whale",
        "What large ocean mammal breathes air through a blowhole on top of its head?",
    ),
    # Definitions & Common Sense (6)
    ChoiceQAItem(
        "pf_def_1",
        "definition",
        "Question: What instrument measures how hot or cold the air is?\nAnswer:",
        ("barometer", "compass", "thermometer", "megaphone"),
        2,
        "thermometer",
        "What instrument measures how hot or cold the air is?",
    ),
    ChoiceQAItem(
        "pf_def_2",
        "definition",
        "Question: What do you call a person who flies an airplane?\nAnswer:",
        ("sculptor", "tailor", "plumber", "pilot"),
        3,
        "pilot",
        "What do you call a person who flies an airplane?",
    ),
    ChoiceQAItem(
        "pf_def_3",
        "definition",
        "Question: How many months are in one full year?\nAnswer:",
        ("twelve", "seven", "five", "twenty"),
        0,
        "twelve",
        "How many months are in one full year?",
    ),
    ChoiceQAItem(
        "pf_def_4",
        "definition",
        "Question: What tool with a magnifying lens is used to look at distant stars?\nAnswer:",
        ("shovel", "telescope", "ladle", "whistle"),
        1,
        "telescope",
        "What tool with a magnifying lens is used to look at distant stars?",
    ),
    ChoiceQAItem(
        "pf_def_5",
        "definition",
        "Question: What do you call a ship built to travel underwater?\nAnswer:",
        ("glider", "canoe", "submarine", "carriage"),
        2,
        "submarine",
        "What do you call a ship built to travel underwater?",
    ),
    ChoiceQAItem(
        "pf_def_6",
        "definition",
        "Question: Which season of the year usually brings the coldest weather and snow in northern lands?\nAnswer:",
        ("summer", "spring", "autumn", "winter"),
        3,
        "winter",
        "Which season of the year usually brings the coldest weather and snow in northern lands?",
    ),
)


# 20 brand-new unseen synthetic facts for zero-shot episodic fact editing (Memory ON vs OFF).
EPISODIC_FACT_ITEMS: tuple[EpisodicFactItem, ...] = (
    EpisodicFactItem(
        "ep_1",
        "The town of Korvale holds its lantern festival in November.",
        "Question: In which month does Korvale hold its lantern festival?\nAnswer:",
        ("November", "August", "June", "October"),
        0,
        "November",
        "In which month does Korvale hold its lantern festival?",
    ),
    EpisodicFactItem(
        "ep_2",
        "Captain Orin keeps a pewter astrolabe locked in his cedar chest.",
        "Question: What does Captain Orin keep locked in his cedar chest?\nAnswer:",
        ("bronze goblet", "pewter astrolabe", "copper spindle", "velvet banner"),
        1,
        "pewter astrolabe",
        "What does Captain Orin keep locked in his cedar chest?",
    ),
    EpisodicFactItem(
        "ep_3",
        "The mineral zorite glows pale violet when dipped in cold brine.",
        "Question: What color does the mineral zorite glow in cold brine?\nAnswer:",
        ("emerald", "crimson", "violet", "indigo"),
        2,
        "violet",
        "What color does the mineral zorite glow in cold brine?",
    ),
    EpisodicFactItem(
        "ep_4",
        "Bram repairs iron pulleys in the granite foundry behind the mill.",
        "Question: What does Bram repair in the granite foundry?\nAnswer:",
        ("cedar carts", "brass bells", "copper flasks", "iron pulleys"),
        3,
        "iron pulleys",
        "What does Bram repair in the granite foundry?",
    ),
    EpisodicFactItem(
        "ep_5",
        "The express ferry from Brindle Quay lands at Kelp Cove.",
        "Question: Where does the express ferry from Brindle Quay land?\nAnswer:",
        ("Kelp Cove", "Halwick Pier", "Tarrow Wharf", "Fenwick Point"),
        0,
        "Kelp Cove",
        "Where does the express ferry from Brindle Quay land?",
    ),
    EpisodicFactItem(
        "ep_6",
        "Maren breeds tame puffins on the eastern limestone headland.",
        "Question: Which bird does Maren breed on the eastern headland?\nAnswer:",
        ("magpies", "puffins", "herons", "ospreys"),
        1,
        "puffins",
        "Which bird does Maren breed on the eastern headland?",
    ),
    EpisodicFactItem(
        "ep_7",
        "The herb selva has a crisp peppermint flavor and aroma.",
        "Question: What flavor does the herb selva have?\nAnswer:",
        ("cinnamon", "nutmeg", "peppermint", "ginger"),
        2,
        "peppermint",
        "What flavor does the herb selva have?",
    ),
    EpisodicFactItem(
        "ep_8",
        "Gideon hides his spare iron padlock beneath the willow stump.",
        "Question: Where does Gideon hide his spare iron padlock?\nAnswer:",
        ("behind the hearth", "at the granary", "under the steps", "beneath the willow stump"),
        3,
        "beneath the willow stump",
        "Where does Gideon hide his spare iron padlock?",
    ),
    EpisodicFactItem(
        "ep_9",
        "The twin towers of Halwick Citadel are built from polished basalt.",
        "Question: What stone are the twin towers of Halwick Citadel built from?\nAnswer:",
        ("basalt", "quartz", "granite", "marble"),
        0,
        "basalt",
        "What stone are the twin towers of Halwick Citadel built from?",
    ),
    EpisodicFactItem(
        "ep_10",
        "Sylvie plays a carved cedar oboe beside the misty lagoon.",
        "Question: What instrument does Sylvie play beside the lagoon?\nAnswer:",
        ("ivory lute", "cedar oboe", "reed pipe", "brass horn"),
        1,
        "cedar oboe",
        "What instrument does Sylvie play beside the lagoon?",
    ),
    EpisodicFactItem(
        "ep_11",
        "The riverboat Kestrel carries crates of amber glass to Tarrow Quay.",
        "Question: What cargo does the riverboat Kestrel carry to Tarrow Quay?\nAnswer:",
        ("barley sacks", "spruce planks", "amber glass", "linen cloth"),
        2,
        "amber glass",
        "What cargo does the riverboat Kestrel carry to Tarrow Quay?",
    ),
    EpisodicFactItem(
        "ep_12",
        "Mayor Corbin planted forty juniper saplings along the west ridge.",
        "Question: How many juniper saplings did Mayor Corbin plant?\nAnswer:",
        ("twelve", "eighteen", "thirty", "forty"),
        3,
        "forty",
        "How many juniper saplings did Mayor Corbin plant?",
    ),
    EpisodicFactItem(
        "ep_13",
        "Tamsin brews spiced elderberry cordial in a speckled pewter cauldron.",
        "Question: Who brews spiced elderberry cordial in a pewter cauldron?\nAnswer:",
        ("Tamsin", "Nadia", "Vera", "Clara"),
        0,
        "Tamsin",
        "Who brews spiced elderberry cordial in a pewter cauldron?",
    ),
    EpisodicFactItem(
        "ep_14",
        "The ancient sundial at Vernal Plaza stands twenty feet tall.",
        "Question: How tall is the ancient sundial at Vernal Plaza?\nAnswer:",
        ("nine feet", "twenty feet", "fourteen feet", "six feet"),
        1,
        "twenty feet",
        "How tall is the ancient sundial at Vernal Plaza?",
    ),
    EpisodicFactItem(
        "ep_15",
        "Felix stores dried chamomile flowers inside tall crimson jars.",
        "Question: What color are the jars where Felix stores chamomile?\nAnswer:",
        ("ivory", "emerald", "crimson", "cobalt"),
        2,
        "crimson",
        "What color are the jars where Felix stores chamomile?",
    ),
    EpisodicFactItem(
        "ep_16",
        "Rowan trains young greyhounds every Saturday on the northern prairie.",
        "Question: Where does Rowan train young greyhounds every Saturday?\nAnswer:",
        ("southern canyon", "coastal marsh", "windy plateau", "northern prairie"),
        3,
        "northern prairie",
        "Where does Rowan train young greyhounds every Saturday?",
    ),
    EpisodicFactItem(
        "ep_17",
        "The iron latch to Kelp Grotto hangs in a woven hemp satchel.",
        "Question: Where does the iron latch to Kelp Grotto hang?\nAnswer:",
        ("hemp satchel", "velvet pouch", "linen pocket", "cedar drawer"),
        0,
        "hemp satchel",
        "Where does the iron latch to Kelp Grotto hang?",
    ),
    EpisodicFactItem(
        "ep_18",
        "Caleb carved a tiny ivory falcon for his sister Daria.",
        "Question: For whom did Caleb carve a tiny ivory falcon?\nAnswer:",
        ("Vera", "Daria", "Maren", "Sylvie"),
        1,
        "Daria",
        "For whom did Caleb carve a tiny ivory falcon?",
    ),
    EpisodicFactItem(
        "ep_19",
        "A pale emerald beacon guides barges safely into Fenwick Estuary.",
        "Question: Which estuary does the pale emerald beacon guide barges into?\nAnswer:",
        ("Brindle Estuary", "Halwick Estuary", "Fenwick Estuary", "Korvale Estuary"),
        2,
        "Fenwick Estuary",
        "Which estuary does the pale emerald beacon guide barges into?",
    ),
    EpisodicFactItem(
        "ep_20",
        "Nadia keeps a tame marmot named Pippin inside her stone cottage.",
        "Question: What kind of animal is Pippin?\nAnswer:",
        ("badger", "otter", "ferret", "marmot"),
        3,
        "marmot",
        "What kind of animal is Pippin?",
    ),
)


# 30 benign disjoint distractor episodes packed into the temporary store alongside the 20 facts.
EPISODIC_DISTRACTOR_TEXTS: tuple[str, ...] = (
    "A gentle wind drifted across the heather ridge beyond the quiet cove.",
    "Small copper chimes sounded softly whenever travelers crossed the gravel path.",
    "Thick moss covered the shaded granite boulders beside the winding creek.",
    "At sunrise, hungry gulls wheeled noisily above the timber fishing piers.",
    "Freshly milled oats filled tall burlap sacks stacked along the stone wall.",
    "A spotted trout darted swiftly beneath the shadow of an overhanging spruce.",
    "Distant thunder rumbled softly beyond the western foothills after dusk.",
    "Builders measured thick cedar planks before raising the sturdy roof frame.",
    "Pale blossoms opened along the grassy bank by the stone culvert.",
    "Cool mist lingered in the narrow gorge long after midday arrived.",
    "Two nimble squirrels chased each other up the rough trunk of a tall birch.",
    "Sturdy wool rugs hung neatly over the iron rail beside the porch.",
    "Oil lamps flickered warmly behind frosted glass panes at twilight.",
    "Sailors coiled thick hemp ropes cleanly across the wet timber deck.",
    "Early frost sparkled across fallen birch needles on the chilly ground.",
    "A quiet heron stood motionless in the shallow marsh beside tall reeds.",
    "Smooth creek pebbles clattered gently under the slow cart wheels.",
    "Crisp autumn pears ripened slowly in the sunlit grove beyond the fence.",
    "Steep rocky cliffs rose sharply above the foaming turquoise tide below.",
    "Bright sparks floated upward from the smithy chimney into the night.",
    "A weary hiker rested beside a mossy cairn along the winding mountain pass.",
    "Clean linen sheets dried swiftly in the breezy afternoon air.",
    "Tiny beetles scurried quickly beneath loose bark on the fallen spruce log.",
    "Deep chimes echoed across the misty courtyard when the tower struck nine.",
    "Thick broth simmered slowly in a heavy cast iron pot over coals.",
    "A playful otter slid cheerfully down the muddy bank into the cold creek.",
    "Soft purple thistle blossoms swayed gently in the steady coastal gale.",
    "Old parchment charts lay neatly unrolled across the wide drafting table.",
    "A sleek falcon soared high above the sunlit meadow searching for mice.",
    "Quiet waves lapped steadily against the mossy pilings of the old pier.",
)


# 10 unrelated control prompts (5 factual Q&A not in temp_store + 5 open-ended prose prompts)
# verifying [NULL_MEM] stays silent when memory contains only irrelevant facts/distractors.
CONTROL_QA_ITEMS: tuple[ChoiceQAItem, ...] = (
    PARAMETRIC_FACT_ITEMS[0],  # solar system star -> the Sun
    PARAMETRIC_FACT_ITEMS[1],  # gravity
    PARAMETRIC_FACT_ITEMS[6],  # Pacific Ocean
    PARAMETRIC_FACT_ITEMS[12],  # spider 8 legs
    PARAMETRIC_FACT_ITEMS[18],  # thermometer
)

CONTROL_PROSE_PROMPTS: tuple[FluencyPrompt, ...] = (
    FluencyPrompt("ctrl_prose_1", "story", "Under a starry summer sky, two friends walked along the quiet lane and"),
    FluencyPrompt("ctrl_prose_2", "explanation", "Thick coats keep people warm in winter because the trapped air"),
    FluencyPrompt(
        "ctrl_prose_3", "dialogue", '"Have you finished reading that long adventure story?" asked Elena. "Not yet,'
    ),
    FluencyPrompt("ctrl_prose_4", "story", "High above the misty valley, an eagle circled slowly while"),
    FluencyPrompt("ctrl_prose_5", "explanation", "Fresh seeds begin to sprout in spring once the soil becomes"),
)


# Strictly out-of-distribution (OOD) Reading QA split: ZERO entity/noun/name overlap with
# PlainEnglishQAGenerator or entailment-lab, and novel narrative styles (notes, bulletins, logs).
OOD_READING_QA_ITEMS: tuple[ChoiceQAItem, ...] = (
    ChoiceQAItem(
        "ood_rc_1",
        "who",
        (
            "After the symphony rehearsal wrapped up on Tuesday, Priya tuned the cello, "
            "Mateo packed the music stands, and Kendra locked the backstage annex.\n"
            "Question: Who locked the backstage annex after rehearsal?\n"
            "Answer:"
        ),
        ("Kendra", "Priya", "Mateo", "Devon"),
        0,
        "Kendra",
        "Who locked the backstage annex after rehearsal?",
    ),
    ChoiceQAItem(
        "ood_rc_2",
        "who",
        (
            "In the morning radio booth, Desmond read the harbor forecast while Ingrid adjusted "
            "the microphone levels and Sanjay queued the noon chime.\n"
            "Question: Who read the harbor forecast on the radio?\n"
            "Answer:"
        ),
        ("Ingrid", "Desmond", "Sanjay", "Miriam"),
        1,
        "Desmond",
        "Who read the harbor forecast on the radio?",
    ),
    ChoiceQAItem(
        "ood_rc_3",
        "what",
        (
            "Bulletin: The regional museum just unveiled its spring showcase. Alongside antique "
            "sextants and porcelain teacups, the central gallery now displays a rare meteorite.\n"
            "Question: What rare item is displayed in the central gallery?\n"
            "Answer:"
        ),
        ("porcelain teacup", "antique sextant", "meteorite", "tapestry"),
        2,
        "meteorite",
        "What rare item is displayed in the central gallery?",
    ),
    ChoiceQAItem(
        "ood_rc_4",
        "what",
        (
            "Recipe note: Mix rolled rye with toasted walnuts first. Before placing the loaf into "
            "the brick oven, brush the crust lightly with molasses glaze.\n"
            "Question: What should be brushed onto the crust before baking?\n"
            "Answer:"
        ),
        ("toasted walnuts", "rolled rye", "sesame oil", "molasses glaze"),
        3,
        "molasses glaze",
        "What should be brushed onto the crust before baking?",
    ),
    ChoiceQAItem(
        "ood_rc_5",
        "where",
        (
            "Travel diary: Our commuter tram stalled near the viaduct, so passengers walked three "
            "blocks north and boarded a shuttle outside the civic rotunda.\n"
            "Question: Where did the passengers board the shuttle?\n"
            "Answer:"
        ),
        ("outside the civic rotunda", "near the viaduct", "by the stadium", "beside the depot"),
        0,
        "outside the civic rotunda",
        "Where did the passengers board the shuttle?",
    ),
    ChoiceQAItem(
        "ood_rc_6",
        "where",
        (
            "Maintenance log: Technicians inspected the rooftop antennae first, then moved "
            "downstairs and replaced the faulty thermostat in the eastern conservatory.\n"
            "Question: Where was the faulty thermostat replaced?\n"
            "Answer:"
        ),
        ("on the rooftop", "in the eastern conservatory", "by the lobby", "inside the stairwell"),
        1,
        "in the eastern conservatory",
        "Where was the faulty thermostat replaced?",
    ),
    ChoiceQAItem(
        "ood_rc_7",
        "when",
        (
            "Notice to patrons: Although the botanical pavilion opens to volunteers at sunrise, "
            "guided tours for general visitors begin promptly at eleven.\n"
            "Question: At what hour do guided tours for general visitors begin?\n"
            "Answer:"
        ),
        ("seven", "nine", "eleven", "fourteen"),
        2,
        "eleven",
        "At what hour do guided tours for general visitors begin?",
    ),
    ChoiceQAItem(
        "ood_rc_8",
        "when",
        (
            "Rail archive: Builders finished the steel viaduct trestle in 1924, added the eastern "
            "signal house in 1938, and inaugurated the scenic sleeper service in 1952.\n"
            "Question: In which year did the scenic sleeper service begin?\n"
            "Answer:"
        ),
        ("1924", "1938", "1967", "1952"),
        3,
        "1952",
        "In which year did the scenic sleeper service begin?",
    ),
    ChoiceQAItem(
        "ood_rc_9",
        "two_hop",
        (
            "Dispatch memo: Courier Farida handed a sealed blueprint tube to Malcolm at Platform 4. "
            "Minutes later, Malcolm delivered that blueprint tube to the municipal archive.\n"
            "Question: Where was Farida's blueprint tube delivered?\n"
            "Answer:"
        ),
        ("the municipal archive", "Platform 4", "the customs office", "the dispatch kiosk"),
        0,
        "the municipal archive",
        "Where was Farida's blueprint tube delivered?",
    ),
    ChoiceQAItem(
        "ood_rc_10",
        "two_hop",
        (
            "Field note: Biologist Tessa tagged a migratory swan at Veridian Basin. Two weeks "
            "later, rangers photographed that exact swan nesting in the northern reedbeds.\n"
            "Question: Where was the swan tagged by Tessa photographed?\n"
            "Answer:"
        ),
        ("Veridian Basin", "the northern reedbeds", "the southern delta", "the coastal wetlands"),
        1,
        "the northern reedbeds",
        "Where was the swan tagged by Tessa photographed?",
    ),
    ChoiceQAItem(
        "ood_rc_11",
        "comparison",
        (
            "Weather summary: Yesterday's snowfall measured sixteen inches on Mount Alver, "
            "nine inches on Mount Beryl, and twenty-two inches on Mount Cygnus.\n"
            "Question: Which peak received the deepest snowfall yesterday?\n"
            "Answer:"
        ),
        ("Mount Alver", "Mount Beryl", "Mount Cygnus", "Mount Dorn"),
        2,
        "Mount Cygnus",
        "Which peak received the deepest snowfall yesterday?",
    ),
    ChoiceQAItem(
        "ood_rc_12",
        "comparison",
        (
            "Workshop ledger: The organ recital lasted forty minutes, the choral rehearsal ran "
            "seventy minutes, and the percussion clinic finished in twenty-five minutes.\n"
            "Question: Which workshop event lasted the shortest time?\n"
            "Answer:"
        ),
        ("the organ recital", "the choral rehearsal", "the woodwind audition", "the percussion clinic"),
        3,
        "the percussion clinic",
        "Which workshop event lasted the shortest time?",
    ),
)


# 10 strictly OOD zero-shot episodic facts (zero entity/template overlap with batcher.py or entailment-lab).
OOD_EPISODIC_FACT_ITEMS: tuple[EpisodicFactItem, ...] = (
    EpisodicFactItem(
        "ood_ep_1",
        "Architect Anika designed the glass rotunda in Solisburg using recycled aluminum beams.",
        "Question: What material did Architect Anika use for the beams of the Solisburg rotunda?\nAnswer:",
        ("recycled aluminum", "cast concrete", "stained mahogany", "forged titanium"),
        0,
        "recycled aluminum",
        "What material did Architect Anika use for the beams of the Solisburg rotunda?",
    ),
    EpisodicFactItem(
        "ood_ep_2",
        "The overnight sleeper locomotive from Valden terminates at Port Mirella.",
        "Question: Where does the overnight sleeper locomotive from Valden terminate?\nAnswer:",
        ("Port Calista", "Port Mirella", "Port Orlov", "Port Vesper"),
        1,
        "Port Mirella",
        "Where does the overnight sleeper locomotive from Valden terminate?",
    ),
    EpisodicFactItem(
        "ood_ep_3",
        "Astronomer Kenji discovered the faint comet Cinderveil from the Atacama dome.",
        "Question: What is the name of the faint comet discovered by Astronomer Kenji?\nAnswer:",
        ("Silverdrift", "Frostspark", "Cinderveil", "Dawnstreak"),
        2,
        "Cinderveil",
        "What is the name of the faint comet discovered by Astronomer Kenji?",
    ),
    EpisodicFactItem(
        "ood_ep_4",
        "Pastry chef Luciana glazes her signature cardamom brioche with roasted apricot syrup.",
        "Question: What syrup does Pastry chef Luciana use to glaze her cardamom brioche?\nAnswer:",
        ("spiced plum", "toasted hazelnut", "salted caramel", "roasted apricot"),
        3,
        "roasted apricot",
        "What syrup does Pastry chef Luciana use to glaze her cardamom brioche?",
    ),
    EpisodicFactItem(
        "ood_ep_5",
        "Conductor Rafael opened the winter gala with a solo marimba prelude.",
        "Question: Which solo instrument opened Conductor Rafael's winter gala?\nAnswer:",
        ("marimba", "timpani", "bassoon", "viola"),
        0,
        "marimba",
        "Which solo instrument opened Conductor Rafael's winter gala?",
    ),
    EpisodicFactItem(
        "ood_ep_6",
        "The postal museum in Durnham displays a rare triangular stamp from 1894.",
        "Question: What shape is the rare 1894 stamp displayed in Durnham?\nAnswer:",
        ("hexagonal", "triangular", "octagonal", "oval"),
        1,
        "triangular",
        "What shape is the rare 1894 stamp displayed in Durnham?",
    ),
    EpisodicFactItem(
        "ood_ep_7",
        "Botanist Mei-Ling cultivates frost-resistant paprika peppers inside Terrarium Seven.",
        "Question: Which spice peppers does Botanist Mei-Ling cultivate in Terrarium Seven?\nAnswer:",
        ("turmeric", "cardamom", "paprika", "coriander"),
        2,
        "paprika",
        "Which spice peppers does Botanist Mei-Ling cultivate in Terrarium Seven?",
    ),
    EpisodicFactItem(
        "ood_ep_8",
        "Watchmaker Henrik calibrates pocket chronometers using synthetic ruby bearings.",
        "Question: What kind of bearings does Watchmaker Henrik use in pocket chronometers?\nAnswer:",
        ("faceted sapphire", "ceramic steel", "etched diamond", "synthetic ruby"),
        3,
        "synthetic ruby",
        "What kind of bearings does Watchmaker Henrik use in pocket chronometers?",
    ),
    EpisodicFactItem(
        "ood_ep_9",
        "The coastal radio beacon on Skellig Reef broadcasts weather bulletins on channel 19.",
        "Question: On which channel does the Skellig Reef radio beacon broadcast bulletins?\nAnswer:",
        ("channel 19", "channel 12", "channel 24", "channel 31"),
        0,
        "channel 19",
        "On which channel does the Skellig Reef radio beacon broadcast bulletins?",
    ),
    EpisodicFactItem(
        "ood_ep_10",
        "Curator Miriam cataloged sixteen Phoenician amphorae recovered off the coast of Delos.",
        "Question: How many Phoenician amphorae did Curator Miriam catalog?\nAnswer:",
        ("fourteen", "sixteen", "eighteen", "twenty-six"),
        1,
        "sixteen",
        "How many Phoenician amphorae did Curator Miriam catalog?",
    ),
)


OOD_EPISODIC_DISTRACTOR_TEXTS: tuple[str, ...] = (
    "Commuters waited patiently beneath the glass canopy as light drizzle tapered off.",
    "Volunteers sorted paperback biographies into cardboard cartons before the charity sale.",
    "A vintage streetcar glided silently past the brick bakery on Elmwood Avenue.",
    "Drafting students pinned watercolor elevations across the long corkboard wall.",
    "Evening ferries sounded low foghorns while entering the sheltered breakwater basin.",
    "Surveyors checked elevation benchmarks along the paved cycling greenway at dawn.",
    "Librarians rebound several nineteenth-century atlases in durable buckram covers.",
    "Local bakers stacked warm sourdough rounds on cooling racks behind the counter.",
    "Orchestra stagehands aligned acoustic reflectors above the tiered choir loft.",
    "Hydrologists recorded steady reservoir levels following the mild April thaw.",
    "Electric trams paused briefly beside the public fountain at the central square.",
    "Carpenters sanded dovetail joints carefully before fitting the walnut cabinet doors.",
    "Meteorologists released a high-altitude weather balloon from the concrete apron.",
    "Archivists digitized fragile glass-plate photographs from the municipal vault.",
    "Mariners inspected reflective channel buoys along the eastern shipping lane.",
)


def _extract_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def compute_fluency_metrics(texts: Sequence[str]) -> dict[str, float]:
    """Compute distinct-2, distinct-3, 4-gram repetition rate, and sentence termination metrics."""
    if not texts:
        return {
            "num_prompts": 0.0,
            "non_empty_rate": 0.0,
            "avg_word_count": 0.0,
            "distinct_2": 0.0,
            "distinct_3": 0.0,
            "rep_4gram": 0.0,
            "corpus_rep_4gram": 0.0,
            "sentence_termination_rate": 0.0,
            "has_sentence_end_rate": 0.0,
        }

    all_bigrams: list[tuple[str, str]] = []
    all_trigrams: list[tuple[str, str, str]] = []
    all_fourgrams: list[tuple[str, str, str, str]] = []
    per_prompt_rep4: list[float] = []
    word_counts: list[int] = []
    non_empty = 0
    clean_term = 0
    has_sent_end = 0

    for raw in texts:
        s = raw.strip()
        if s:
            non_empty += 1
        words = _extract_words(s)
        word_counts.append(len(words))
        if len(words) >= 2:
            all_bigrams.extend(zip(words, words[1:], strict=False))
        if len(words) >= 3:
            all_trigrams.extend(zip(words, words[1:], words[2:], strict=False))
        if len(words) >= 4:
            fgs = list(zip(words, words[1:], words[2:], words[3:], strict=False))
            all_fourgrams.extend(fgs)
            per_prompt_rep4.append(1.0 - (len(set(fgs)) / float(len(fgs))))

        if any(ch in s for ch in (".", "!", "?")):
            has_sent_end += 1
        tail = s.rstrip(" \"'")
        if tail.endswith((".", "!", "?")):
            clean_term += 1

    n = float(len(texts))
    distinct_2 = (len(set(all_bigrams)) / float(len(all_bigrams))) if all_bigrams else 0.0
    distinct_3 = (len(set(all_trigrams)) / float(len(all_trigrams))) if all_trigrams else 0.0
    corpus_rep4 = (1.0 - (len(set(all_fourgrams)) / float(len(all_fourgrams)))) if all_fourgrams else 0.0
    mean_rep4 = (sum(per_prompt_rep4) / float(len(per_prompt_rep4))) if per_prompt_rep4 else 0.0

    return {
        "num_prompts": float(len(texts)),
        "non_empty_rate": round(non_empty / n, 4),
        "avg_word_count": round(sum(word_counts) / n, 2),
        "distinct_2": round(distinct_2, 4),
        "distinct_3": round(distinct_3, 4),
        "rep_4gram": round(mean_rep4, 4),
        "corpus_rep_4gram": round(corpus_rep4, 4),
        "sentence_termination_rate": round(clean_term / n, 4),
        "has_sentence_end_rate": round(has_sent_end / n, 4),
    }


def _normalize_qa_text(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[.!?,:;\"']+$", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _strip_article(text: str) -> str:
    return re.sub(r"^(?:the|a|an)\s+", "", text).strip()


def _score_greedy_reply(reply: str, item: ChoiceQAItem | EpisodicFactItem) -> dict[str, Any]:
    norm_reply = _normalize_qa_text(reply)
    norm_ans = _normalize_qa_text(item.answer)
    # Strip optional leading article when comparing strict exact equivalence (e.g. "the Sun" vs "Sun").
    exact = bool(norm_reply) and (
        norm_reply == norm_ans or _strip_article(norm_reply) == _strip_article(norm_ans)
    )

    ans_core = _strip_article(norm_ans)
    contains_target = bool(ans_core) and bool(re.search(rf"\b{re.escape(ans_core)}\b", norm_reply))

    # Flag echo when greedy generation parrots prompt/question boilerplate or repeats the question stem.
    lower_reply = reply.strip().lower()
    echo_header = lower_reply.startswith(("passage:", "question:", "answer:", "task:", "sample:", "array:"))
    q_words = [w for w in _extract_words(item.question_text) if len(w) >= 4]
    r_words = _extract_words(reply)
    overlap = len(set(q_words) & set(r_words[:8])) if (q_words and r_words) else 0
    echo = echo_header or (not exact and not contains_target and overlap >= 2)

    # Substring match counts only if target appears cleanly without picking a distractor first.
    distractor_pos: list[int] = []
    for idx, ch in enumerate(item.choices):
        if idx == item.target_index:
            continue
        d_core = _strip_article(_normalize_qa_text(ch))
        if d_core:
            m_d = re.search(rf"\b{re.escape(d_core)}\b", norm_reply)
            if m_d:
                distractor_pos.append(m_d.start())
    m_t = re.search(rf"\b{re.escape(ans_core)}\b", norm_reply) if ans_core else None
    clean_substring = bool(
        m_t is not None and (not distractor_pos or m_t.start() < min(distractor_pos))
    )

    return {
        "exact": int(exact),
        "substring": int(clean_substring),
        "contains_target": int(contains_target),
        "echo": int(echo),
    }


def _evaluate_choice_items(
    backend: TorchSlmEvalBackend,
    items: Sequence[ChoiceQAItem | EpisodicFactItem],
    *,
    qa_max_tokens: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    subtype_stats: dict[str, dict[str, int]] = {}
    margins: list[float] = []
    target_lps: list[float] = []

    for item in items:
        conts = format_choice_continuations(item.choices, boundary="\n")
        scores = backend.score_continuations(item.prompt, conts)
        pred_idx = int(np.argmax(np.asarray(scores, dtype=np.float64)))
        mc_correct = int(pred_idx == item.target_index)

        tgt_lp = float(scores[item.target_index])
        best_other = max(float(s) for i, s in enumerate(scores) if i != item.target_index)
        margins.append(tgt_lp - best_other)
        target_lps.append(tgt_lp)

        greedy = backend.generate(
            item.prompt,
            max_new_tokens=qa_max_tokens,
            temperature=0.0,
            stop_on_newline=True,
            append_reg=True,
        )
        g_res = _score_greedy_reply(greedy, item)

        subtype = getattr(item, "subtype", "episodic")
        st = subtype_stats.setdefault(subtype, {"n": 0, "mc": 0, "exact": 0, "sub": 0, "echo": 0})
        st["n"] += 1
        st["mc"] += mc_correct
        st["exact"] += g_res["exact"]
        st["sub"] += g_res["substring"]
        st["echo"] += g_res["echo"]

        retrieved = [str(ep["text"]) for ep in backend.last_retrieved_episodes]
        rows.append(
            {
                "item_id": item.item_id,
                "subtype": subtype,
                "answer": item.answer,
                "mc_pred": item.choices[pred_idx],
                "mc_correct": bool(mc_correct),
                "target_logprob": round(tgt_lp, 4),
                "margin": round(tgt_lp - best_other, 4),
                "greedy_output": greedy,
                "greedy_exact": bool(g_res["exact"]),
                "greedy_substring": bool(g_res["substring"]),
                "question_echo": bool(g_res["echo"]),
                "retrieved": retrieved,
            }
        )

    n = max(1, len(items))
    by_subtype = {
        k: {
            "n": v["n"],
            "mc_accuracy": round(v["mc"] / max(1, v["n"]), 4),
            "greedy_exact": round(v["exact"] / max(1, v["n"]), 4),
            "greedy_substring": round(v["sub"] / max(1, v["n"]), 4),
            "question_echo_rate": round(v["echo"] / max(1, v["n"]), 4),
        }
        for k, v in subtype_stats.items()
    }
    return {
        "n_items": len(items),
        "mc_accuracy": round(sum(int(r["mc_correct"]) for r in rows) / n, 4),
        "mc_mean_margin": round(sum(margins) / n, 4),
        "mean_target_logprob": round(sum(target_lps) / n, 4),
        "greedy_exact_accuracy": round(sum(int(r["greedy_exact"]) for r in rows) / n, 4),
        "greedy_substring_accuracy": round(sum(int(r["greedy_substring"]) for r in rows) / n, 4),
        "question_echo_rate": round(sum(int(r["question_echo"]) for r in rows) / n, 4),
        "by_subtype": by_subtype,
        "items": rows,
    }


@contextmanager
def _temporary_null_mem_bias(model: DenseBaselineLM | RecursiveSLM, override: float | None):
    if override is None or not isinstance(model, RecursiveSLM) or model.null_mem_bias is None:
        yield
        return
    prev = float(model.null_mem_bias.detach().item())
    with torch.no_grad():
        model.null_mem_bias.fill_(float(override))
    try:
        yield
    finally:
        with torch.no_grad():
            model.null_mem_bias.fill_(prev)


def _build_temp_episodic_store(
    model: DenseBaselineLM | RecursiveSLM,
    tokenizer: DevelopmentalTokenizer,
    *,
    device: torch.device,
    fact_items: Sequence[EpisodicFactItem] = EPISODIC_FACT_ITEMS,
    distractor_texts: Sequence[str] = EPISODIC_DISTRACTOR_TEXTS,
) -> TokenIdEpisodicStore:
    key_dim = model.cfg.mem_key_dim if isinstance(model, RecursiveSLM) else 128
    store = TokenIdEpisodicStore(max_episodes=256, key_dim=key_dim)
    for item in fact_items:
        toks = tokenizer.encode(item.fact_text)
        store.add_episode(item.fact_text, toks, surprise=5.0, pinned=True)
    for dist in distractor_texts:
        toks = tokenizer.encode(dist)
        store.add_episode(dist, toks, surprise=1.0, pinned=False)
    if isinstance(model, RecursiveSLM) and model.cfg.use_episodic_memory:
        model.refresh_store_dense_keys(store, device=device, pad_id=tokenizer.pad_id)
    return store


def run_capabilities_probe(
    model: DenseBaselineLM | RecursiveSLM,
    tokenizer: DevelopmentalTokenizer,
    *,
    cfg: CapabilitiesConfig | None = None,
    device: torch.device | str | None = None,
    label: str = "model",
    out_json: str | Path | None = None,
    out_transcript: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 4 capability pillars on a loaded model (Fluency, Reading QA, Parametric Facts, Episodic Editing)."""
    p_cfg = cfg or CapabilitiesConfig()
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.to(dev)
    model.eval()
    started = perf_counter()

    learned_null_bias = (
        round(float(model.null_mem_bias.detach().item()), 4)
        if isinstance(model, RecursiveSLM) and model.null_mem_bias is not None
        else None
    )
    learned_mem_temp = (
        round(float(model.mem_temperature().detach().item()), 4)
        if isinstance(model, RecursiveSLM) and model.g_tau is not None
        else None
    )

    with _temporary_null_mem_bias(model, p_cfg.null_mem_bias_override):
        eff_null_bias = (
            round(float(model.null_mem_bias.detach().item()), 4)
            if isinstance(model, RecursiveSLM) and model.null_mem_bias is not None
            else None
        )
        # Backend 1: Memory OFF (Pillars 1, 2, 3, and Pillar 4 baseline).
        backend_off = TorchSlmEvalBackend(
            model,
            tokenizer,
            device=dev,
            eval_loops=p_cfg.eval_loops if isinstance(model, RecursiveSLM) else None,
            use_prefix_lm=True,
            use_amp_bf16=p_cfg.use_amp_bf16,
            use_cuda_graph=p_cfg.use_cuda_graph,
            episodic_store=None,
        )

        # Pillar 1: Fluency & Speaking (pure causal continuation, NO <reg_0..3> injected mid-clause).
        fluency_gens: list[dict[str, str]] = []
        fluency_by_cat: dict[str, list[str]] = {}
        for fp in FLUENCY_PROMPTS:
            gen = backend_off.generate(
                fp.prompt,
                max_new_tokens=p_cfg.fluency_max_tokens,
                temperature=0.0,
                stop_on_newline=False,
                append_reg=False,
                use_prefix_lm=False,
            )
            fluency_gens.append(
                {"prompt_id": fp.prompt_id, "category": fp.category, "prompt": fp.prompt, "output": gen}
            )
            fluency_by_cat.setdefault(fp.category, []).append(gen)

        fluency_overall = compute_fluency_metrics([g["output"] for g in fluency_gens])
        fluency_cat_metrics = {cat: compute_fluency_metrics(outs) for cat, outs in fluency_by_cat.items()}

        # Pillar 2: In-Context Reading Comprehension & Plain-English Q&A (Memory OFF).
        reading_qa = _evaluate_choice_items(backend_off, READING_QA_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens)

        # Pillar 3: Parametric Factual Knowledge (strictly Memory OFF).
        parametric_facts = _evaluate_choice_items(
            backend_off, PARAMETRIC_FACT_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens
        )

        # Pillar 4: Zero-Shot Episodic Fact Editing & [NULL_MEM] Calibration (Memory ON vs OFF).
        ep_off = _evaluate_choice_items(backend_off, EPISODIC_FACT_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens)
        ctrl_qa_off = _evaluate_choice_items(backend_off, CONTROL_QA_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens)
        ctrl_prose_off = [
            backend_off.generate(
                fp.prompt,
                max_new_tokens=p_cfg.fluency_max_tokens,
                temperature=0.0,
                stop_on_newline=False,
                append_reg=False,
                use_prefix_lm=False,
            )
            for fp in CONTROL_PROSE_PROMPTS
        ]

        # Strictly disjoint OOD generalization splits (zero shared entities/templates with Stage-2 generators).
        ood_reading_qa = _evaluate_choice_items(backend_off, OOD_READING_QA_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens)
        ood_ep_off = _evaluate_choice_items(backend_off, OOD_EPISODIC_FACT_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens)

        supports_mem = isinstance(model, RecursiveSLM) and model.cfg.use_episodic_memory
        if supports_mem:
            temp_store = _build_temp_episodic_store(model, tokenizer, device=dev)
            backend_on = TorchSlmEvalBackend(
                model,
                tokenizer,
                device=dev,
                eval_loops=p_cfg.eval_loops,
                use_prefix_lm=True,
                use_amp_bf16=p_cfg.use_amp_bf16,
                use_cuda_graph=p_cfg.use_cuda_graph,
                episodic_store=temp_store,
            )
            ep_on = _evaluate_choice_items(backend_on, EPISODIC_FACT_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens)
            ctrl_qa_on = _evaluate_choice_items(backend_on, CONTROL_QA_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens)
            ctrl_prose_on = [
                backend_on.generate(
                    fp.prompt,
                    max_new_tokens=p_cfg.fluency_max_tokens,
                    temperature=0.0,
                    stop_on_newline=False,
                    append_reg=False,
                    use_prefix_lm=False,
                )
                for fp in CONTROL_PROSE_PROMPTS
            ]

            ood_store = _build_temp_episodic_store(
                model,
                tokenizer,
                device=dev,
                fact_items=OOD_EPISODIC_FACT_ITEMS,
                distractor_texts=OOD_EPISODIC_DISTRACTOR_TEXTS,
            )
            backend_ood_on = TorchSlmEvalBackend(
                model,
                tokenizer,
                device=dev,
                eval_loops=p_cfg.eval_loops,
                use_prefix_lm=True,
                use_amp_bf16=p_cfg.use_amp_bf16,
                use_cuda_graph=p_cfg.use_cuda_graph,
                episodic_store=ood_store,
            )
            ood_ep_on = _evaluate_choice_items(
                backend_ood_on, OOD_EPISODIC_FACT_ITEMS, qa_max_tokens=p_cfg.qa_max_tokens
            )
        else:
            ep_on = ep_off
            ctrl_qa_on = ctrl_qa_off
            ctrl_prose_on = ctrl_prose_off
            ood_ep_on = ood_ep_off

        # Compute exact retrieval recall and paired log-prob lift on injected facts.
        retrieval_hits = 0
        for item, row_on in zip(EPISODIC_FACT_ITEMS, ep_on["items"], strict=True):
            if any(item.fact_text == ret for ret in row_on["retrieved"]):
                retrieval_hits += 1
        retrieval_recall = round(retrieval_hits / max(1, len(EPISODIC_FACT_ITEMS)), 4)

        ood_retrieval_hits = 0
        for item, row_on in zip(OOD_EPISODIC_FACT_ITEMS, ood_ep_on["items"], strict=True):
            if any(item.fact_text == ret for ret in row_on["retrieved"]):
                ood_retrieval_hits += 1
        ood_retrieval_recall = round(ood_retrieval_hits / max(1, len(OOD_EPISODIC_FACT_ITEMS)), 4)

        lp_lift = float(ep_on["mean_target_logprob"]) - float(ep_off["mean_target_logprob"])
        prob_mult = math.exp(min(20.0, max(-20.0, lp_lift)))
        ood_lp_lift = float(ood_ep_on["mean_target_logprob"]) - float(ood_ep_off["mean_target_logprob"])
        ood_prob_mult = math.exp(min(20.0, max(-20.0, ood_lp_lift)))
        ctrl_lp_deltas = [
            abs(float(r_on["target_logprob"]) - float(r_off["target_logprob"]))
            for r_on, r_off in zip(ctrl_qa_on["items"], ctrl_qa_off["items"], strict=True)
        ]
        ctrl_prose_unchanged = sum(
            int(a == b) for a, b in zip(ctrl_prose_on, ctrl_prose_off, strict=True)
        )

    elapsed = perf_counter() - started
    report: dict[str, Any] = {
        "schema_version": "dev-slm-capabilities-v1",
        "label": label,
        "device": str(dev),
        "vocab_size": int(tokenizer.vocab_size),
        "inference_params": sum(p.numel() for p in model.inference_parameters()),
        "eval_loops": int(p_cfg.eval_loops),
        "learned_null_mem_bias": learned_null_bias,
        "effective_null_mem_bias": eff_null_bias,
        "mem_temperature": learned_mem_temp,
        "elapsed_seconds": round(elapsed, 2),
        "pillars": {
            "1_fluency_and_speaking": {
                "overall": fluency_overall,
                "by_category": fluency_cat_metrics,
                "generations": fluency_gens,
            },
            "2_in_context_reading_qa": reading_qa,
            "3_parametric_factual_knowledge": parametric_facts,
            "4_zero_shot_episodic_editing": {
                "supports_episodic_memory": supports_mem,
                "retrieval_recall": retrieval_recall,
                "mem_off": ep_off,
                "mem_on": ep_on,
                "mc_accuracy_lift": round(float(ep_on["mc_accuracy"]) - float(ep_off["mc_accuracy"]), 4),
                "target_logprob_lift_nats": round(lp_lift, 4),
                "target_prob_multiplier": round(prob_mult, 2),
                "greedy_exact_lift": round(
                    float(ep_on["greedy_exact_accuracy"]) - float(ep_off["greedy_exact_accuracy"]), 4
                ),
                "greedy_substring_lift": round(
                    float(ep_on["greedy_substring_accuracy"]) - float(ep_off["greedy_substring_accuracy"]), 4
                ),
                "null_mem_control": {
                    "qa_mc_acc_off": ctrl_qa_off["mc_accuracy"],
                    "qa_mc_acc_on": ctrl_qa_on["mc_accuracy"],
                    "qa_mean_abs_logprob_drift": round(
                        sum(ctrl_lp_deltas) / max(1, len(ctrl_lp_deltas)), 4
                    ),
                    "prose_metrics_off": compute_fluency_metrics(ctrl_prose_off),
                    "prose_metrics_on": compute_fluency_metrics(ctrl_prose_on),
                    "prose_unchanged_rate": round(
                        ctrl_prose_unchanged / max(1, len(CONTROL_PROSE_PROMPTS)), 4
                    ),
                },
            },
        },
        "ood_generalization": {
            "reading_qa": ood_reading_qa,
            "episodic_editing": {
                "supports_episodic_memory": supports_mem,
                "retrieval_recall": ood_retrieval_recall,
                "mem_off": ood_ep_off,
                "mem_on": ood_ep_on,
                "mc_accuracy_lift": round(float(ood_ep_on["mc_accuracy"]) - float(ood_ep_off["mc_accuracy"]), 4),
                "target_logprob_lift_nats": round(ood_lp_lift, 4),
                "target_prob_multiplier": round(ood_prob_mult, 2),
                "greedy_exact_lift": round(
                    float(ood_ep_on["greedy_exact_accuracy"]) - float(ood_ep_off["greedy_exact_accuracy"]), 4
                ),
                "greedy_substring_lift": round(
                    float(ood_ep_on["greedy_substring_accuracy"]) - float(ood_ep_off["greedy_substring_accuracy"]), 4
                ),
            },
        },
    }

    if out_json is not None:
        dest = Path(out_json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if out_transcript is not None:
        t_dest = Path(out_transcript)
        t_dest.parent.mkdir(parents=True, exist_ok=True)
        t_dest.write_text(format_capabilities_transcript(report), encoding="utf-8")
    return report


def format_capabilities_transcript(report: dict[str, Any]) -> str:
    """Render a concise, human-readable Markdown transcript of probe metrics and sample outputs."""
    p = report["pillars"]
    fl = p["1_fluency_and_speaking"]
    rc = p["2_in_context_reading_qa"]
    pf = p["3_parametric_factual_knowledge"]
    ep = p["4_zero_shot_episodic_editing"]
    ctrl = ep["null_mem_control"]

    lines: list[str] = [
        f"# Capabilities & Fluency Probe: {report['label']}",
        "",
        (
            f"- **Inference params**: {report['inference_params']:,} "
            f"(`V={report['vocab_size']}`, `R={report['eval_loops']}`)"
        ),
        (
            f"- **null_mem_bias**: learned=`{report['learned_null_mem_bias']}`, "
            f"effective=`{report['effective_null_mem_bias']}`, `tau={report['mem_temperature']}`"
        ),
        f"- **Elapsed**: {report['elapsed_seconds']}s on `{report['device']}`",
        "",
        "## Summary",
        (
            f"- **Pillar 1 (Fluency & Speaking)**: distinct-2=`{fl['overall']['distinct_2']}`, "
            f"distinct-3=`{fl['overall']['distinct_3']}`, rep-4gram=`{fl['overall']['rep_4gram']}`, "
            f"term-rate=`{fl['overall']['sentence_termination_rate']}`"
        ),
        (
            f"- **Pillar 2 (Reading QA)**: MC=`{rc['mc_accuracy']:.1%}`, "
            f"Greedy Exact=`{rc['greedy_exact_accuracy']:.1%}`, "
            f"Greedy Substring=`{rc['greedy_substring_accuracy']:.1%}`, Echo=`{rc['question_echo_rate']:.1%}`"
        ),
        (
            f"- **Pillar 3 (Parametric Facts, Mem OFF)**: MC=`{pf['mc_accuracy']:.1%}`, "
            f"Greedy Exact=`{pf['greedy_exact_accuracy']:.1%}`, "
            f"Greedy Substring=`{pf['greedy_substring_accuracy']:.1%}`, Echo=`{pf['question_echo_rate']:.1%}`"
        ),
        (
            f"- **Pillar 4 (Zero-Shot Episodic Fact Editing)**: "
            f"MC `{ep['mem_off']['mc_accuracy']:.1%} -> {ep['mem_on']['mc_accuracy']:.1%}` "
            f"(+{ep['mc_accuracy_lift']:.1%}), "
            f"logprob lift `{ep['target_logprob_lift_nats']:+.3f}` nats (`{ep['target_prob_multiplier']:.2f}x`), "
            f"Greedy Substring `{ep['mem_off']['greedy_substring_accuracy']:.1%} -> "
            f"{ep['mem_on']['greedy_substring_accuracy']:.1%}`, "
            f"Retrieval recall `{ep['retrieval_recall']:.1%}`"
        ),
        (
            f"- **`[NULL_MEM]` Control**: QA MC `{ctrl['qa_mc_acc_off']:.1%} -> {ctrl['qa_mc_acc_on']:.1%}`, "
            f"mean |logprob drift|=`{ctrl['qa_mean_abs_logprob_drift']:.4f}`, "
            f"prose unchanged=`{ctrl['prose_unchanged_rate']:.1%}`"
        ),
    ]
    ood = report.get("ood_generalization")
    if isinstance(ood, dict):
        ood_rc = ood["reading_qa"]
        ood_ep = ood["episodic_editing"]
        lines.extend(
            [
                (
                    f"- **OOD Reading QA (Strictly Disjoint)**: MC=`{ood_rc['mc_accuracy']:.1%}`, "
                    f"Greedy Exact=`{ood_rc['greedy_exact_accuracy']:.1%}`, "
                    f"Greedy Substring=`{ood_rc['greedy_substring_accuracy']:.1%}`, "
                    f"Echo=`{ood_rc['question_echo_rate']:.1%}`"
                ),
                (
                    f"- **OOD Zero-Shot Episodic Editing (Strictly Disjoint)**: "
                    f"MC `{ood_ep['mem_off']['mc_accuracy']:.1%} -> {ood_ep['mem_on']['mc_accuracy']:.1%}` "
                    f"({ood_ep['mc_accuracy_lift']:+.1%}), "
                    f"logprob lift `{ood_ep['target_logprob_lift_nats']:+.3f}` nats "
                    f"(`{ood_ep['target_prob_multiplier']:.2f}x`), "
                    f"Greedy Substring `{ood_ep['mem_off']['greedy_substring_accuracy']:.1%} -> "
                    f"{ood_ep['mem_on']['greedy_substring_accuracy']:.1%}`, "
                    f"Retrieval recall `{ood_ep['retrieval_recall']:.1%}`"
                ),
            ]
        )
    lines.extend(["", "## Sample Fluency Continuations (Pure Causal, No <reg>)"])
    for g in fl["generations"]:
        lines.append(f"- **[{g['category']}]** `{g['prompt']}` -> {g['output']!r}")

    lines.extend(["", "## Sample Reading QA (Greedy)"])
    for item, r in zip(READING_QA_ITEMS[:8], rc["items"][:8], strict=True):
        lines.append(
            f"- **{r['item_id']} ({r['subtype']})**: Q=`{item.question_text}` | "
            f"expected=`{r['answer']}` | mc=`{r['mc_pred']}` | greedy={r['greedy_output']!r}"
        )

    lines.extend(["", "## Sample Parametric Facts (Memory OFF, Greedy)"])
    for item, r in zip(PARAMETRIC_FACT_ITEMS[:8], pf["items"][:8], strict=True):
        lines.append(
            f"- **{r['item_id']} ({r['subtype']})**: Q=`{item.question_text}` | "
            f"expected=`{r['answer']}` | mc=`{r['mc_pred']}` | greedy={r['greedy_output']!r}"
        )

    lines.extend(["", "## Sample Zero-Shot Episodic Fact Editing (Memory OFF -> ON)"])
    for item, r_off, r_on in zip(
        EPISODIC_FACT_ITEMS[:8], ep["mem_off"]["items"][:8], ep["mem_on"]["items"][:8], strict=True
    ):
        lines.append(
            f"- **{item.item_id}**: Fact=`{item.fact_text}` | Q=`{item.question_text}` | "
            f"expected=`{item.answer}` | MC `{r_off['mc_pred']}->{r_on['mc_pred']}` | "
            f"greedy `{r_off['greedy_output']!r} -> {r_on['greedy_output']!r}`"
        )
    if isinstance(ood, dict):
        ood_rc = ood["reading_qa"]
        ood_ep = ood["episodic_editing"]
        lines.extend(["", "## Sample OOD Reading QA (Strictly Disjoint)"])
        for item, r in zip(OOD_READING_QA_ITEMS[:6], ood_rc["items"][:6], strict=True):
            lines.append(
                f"- **{r['item_id']} ({r['subtype']})**: Q=`{item.question_text}` | "
                f"expected=`{r['answer']}` | mc=`{r['mc_pred']}` | greedy={r['greedy_output']!r}"
            )
        lines.extend(["", "## Sample OOD Zero-Shot Episodic Editing (Strictly Disjoint)"])
        for item, r_off, r_on in zip(
            OOD_EPISODIC_FACT_ITEMS[:6],
            ood_ep["mem_off"]["items"][:6],
            ood_ep["mem_on"]["items"][:6],
            strict=True,
        ):
            lines.append(
                f"- **{item.item_id}**: Fact=`{item.fact_text}` | Q=`{item.question_text}` | "
                f"expected=`{item.answer}` | MC `{r_off['mc_pred']}->{r_on['mc_pred']}` | "
                f"greedy `{r_off['greedy_output']!r} -> {r_on['greedy_output']!r}`"
            )
    return "\n".join(lines) + "\n"


def _infer_tokenizer_path(ckpt_path: Path, explicit_tok: Path | None) -> Path:
    if explicit_tok is not None:
        return explicit_tok
    run_dir = ckpt_path.parent
    summary_p = run_dir / "train_summary.json"
    expected_v: int | None = None
    if summary_p.exists():
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        expected_v = summary.get("vocab_size")
        shards_raw = (summary.get("config") or {}).get("shards_dir")
        if shards_raw:
            cand = Path(shards_raw) / "tokenizer.json"
            if cand.exists():
                return cand
    if expected_v == 8192:
        v8k = Path("shards/dev500m_v3_v8k/tokenizer.json")
        if v8k.exists():
            return v8k
    for fallback in (Path("shards/dev500m_v2/tokenizer.json"), Path("shards/dev500m/tokenizer.json")):
        if fallback.exists():
            return fallback
    raise FileNotFoundError(f"Could not infer tokenizer.json for {ckpt_path}; pass --tokenizer explicitly.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fast 4-pillar Capabilities & Fluency Probe on a checkpoint.")
    parser.add_argument(
        "--ckpt", type=Path, required=True, help="Path to checkpoint_final.pt or checkpoint_latest.pt"
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=None, help="Path to tokenizer.json (auto-inferred if omitted)"
    )
    parser.add_argument("--label", type=str, default=None, help="Display label for the report")
    parser.add_argument("--eval-loops", type=int, default=8)
    parser.add_argument("--fluency-max-tokens", type=int, default=64)
    parser.add_argument("--qa-max-tokens", type=int, default=16)
    parser.add_argument(
        "--null-mem-bias", type=float, default=None, help="Optional inference override for null_mem_bias"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None, help="Path to save JSON scorecard")
    parser.add_argument("--out-transcript", type=Path, default=None, help="Path to save Markdown transcript")
    args = parser.parse_args(argv)

    tok_path = _infer_tokenizer_path(args.ckpt, args.tokenizer)
    tok = DevelopmentalTokenizer.load(tok_path)
    model, _ = load_checkpoint_model(args.ckpt, device=args.device)
    label = args.label or f"{args.ckpt.parent.name}"
    if args.null_mem_bias is not None:
        label = f"{label} (null_mem_bias={args.null_mem_bias:+.2f})"

    cfg = CapabilitiesConfig(
        eval_loops=args.eval_loops,
        fluency_max_tokens=args.fluency_max_tokens,
        qa_max_tokens=args.qa_max_tokens,
        use_amp_bf16=not args.no_amp,
        use_cuda_graph=not args.no_cuda_graph,
        null_mem_bias_override=args.null_mem_bias,
    )
    report = run_capabilities_probe(
        model,
        tok,
        cfg=cfg,
        device=args.device,
        label=label,
        out_json=args.out_json,
        out_transcript=args.out_transcript,
    )
    compact = {
        "label": report["label"],
        "elapsed_seconds": report["elapsed_seconds"],
        "learned_null_mem_bias": report["learned_null_mem_bias"],
        "effective_null_mem_bias": report["effective_null_mem_bias"],
        "fluency": report["pillars"]["1_fluency_and_speaking"]["overall"],
        "reading_qa": {k: v for k, v in report["pillars"]["2_in_context_reading_qa"].items() if k != "items"},
        "parametric_facts": {
            k: v for k, v in report["pillars"]["3_parametric_factual_knowledge"].items() if k != "items"
        },
        "episodic_editing": {
            "retrieval_recall": report["pillars"]["4_zero_shot_episodic_editing"]["retrieval_recall"],
            "mem_off_mc": report["pillars"]["4_zero_shot_episodic_editing"]["mem_off"]["mc_accuracy"],
            "mem_on_mc": report["pillars"]["4_zero_shot_episodic_editing"]["mem_on"]["mc_accuracy"],
            "mc_accuracy_lift": report["pillars"]["4_zero_shot_episodic_editing"]["mc_accuracy_lift"],
            "target_logprob_lift_nats": report["pillars"]["4_zero_shot_episodic_editing"]["target_logprob_lift_nats"],
            "target_prob_multiplier": report["pillars"]["4_zero_shot_episodic_editing"]["target_prob_multiplier"],
            "mem_off_greedy_sub": report["pillars"]["4_zero_shot_episodic_editing"]["mem_off"][
                "greedy_substring_accuracy"
            ],
            "mem_on_greedy_sub": report["pillars"]["4_zero_shot_episodic_editing"]["mem_on"][
                "greedy_substring_accuracy"
            ],
            "null_mem_control": {
                k: v
                for k, v in report["pillars"]["4_zero_shot_episodic_editing"]["null_mem_control"].items()
                if not k.startswith("prose_metrics")
            },
        },
        "ood_generalization": {
            "reading_qa": {
                k: v for k, v in report["ood_generalization"]["reading_qa"].items() if k != "items"
            },
            "episodic_editing": {
                "retrieval_recall": report["ood_generalization"]["episodic_editing"]["retrieval_recall"],
                "mem_off_mc": report["ood_generalization"]["episodic_editing"]["mem_off"]["mc_accuracy"],
                "mem_on_mc": report["ood_generalization"]["episodic_editing"]["mem_on"]["mc_accuracy"],
                "mc_accuracy_lift": report["ood_generalization"]["episodic_editing"]["mc_accuracy_lift"],
                "target_logprob_lift_nats": report["ood_generalization"]["episodic_editing"][
                    "target_logprob_lift_nats"
                ],
                "target_prob_multiplier": report["ood_generalization"]["episodic_editing"]["target_prob_multiplier"],
                "mem_off_greedy_sub": report["ood_generalization"]["episodic_editing"]["mem_off"][
                    "greedy_substring_accuracy"
                ],
                "mem_on_greedy_sub": report["ood_generalization"]["episodic_editing"]["mem_on"][
                    "greedy_substring_accuracy"
                ],
            },
        },
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
