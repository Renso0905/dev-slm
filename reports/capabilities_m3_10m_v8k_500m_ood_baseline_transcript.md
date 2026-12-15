# Capabilities & Fluency Probe: m3_10m_v8k_500m_ood_baseline

- **Inference params**: 9,868,292 (`V=8192`, `R=8`)
- **null_mem_bias**: learned=`3.3088`, effective=`3.3088`, `tau=5.6228`
- **Elapsed**: 164.84s on `cuda`

## Summary
- **Pillar 1 (Fluency & Speaking)**: distinct-2=`0.4726`, distinct-3=`0.5815`, rep-4gram=`0.3506`, term-rate=`0.1111`
- **Pillar 2 (Reading QA)**: MC=`29.2%`, Greedy Exact=`0.0%`, Greedy Substring=`0.0%`, Echo=`62.5%`
- **Pillar 3 (Parametric Facts, Mem OFF)**: MC=`37.5%`, Greedy Exact=`0.0%`, Greedy Substring=`0.0%`, Echo=`33.3%`
- **Pillar 4 (Zero-Shot Episodic Fact Editing)**: MC `5.0% -> 65.0%` (+60.0%), logprob lift `+5.318` nats (`203.91x`), Greedy Substring `0.0% -> 35.0%`, Retrieval recall `100.0%`
- **`[NULL_MEM]` Control**: QA MC `20.0% -> 20.0%`, mean |logprob drift|=`5.1550`, prose unchanged=`40.0%`
- **OOD Reading QA (Strictly Disjoint)**: MC=`50.0%`, Greedy Exact=`0.0%`, Greedy Substring=`0.0%`, Echo=`50.0%`
- **OOD Zero-Shot Episodic Editing (Strictly Disjoint)**: MC `20.0% -> 70.0%` (+50.0%), logprob lift `+4.355` nats (`77.88x`), Greedy Substring `0.0% -> 0.0%`, Retrieval recall `100.0%`

## Sample Fluency Continuations (Pure Causal, No <reg>)
- **[story]** `Once upon a time, in a quiet coastal village, a young clockmaker` -> 'named Samuel sat on a bench. He was a wise old man who loved to play. One day, he found a letter in a bottle. It was from a young girl named Lily. She was sad because she had a big smile.\n\n" Hello, young one,"'
- **[story]** `Late one autumn evening, Clara opened the dusty wooden chest and found` -> 'a small box. Inside, there were many coins and a note that said, " The best treasure is the love of the people."\n\nClara was so happy to have a new friend. She waved goodbye to the coins and went back to the park. She'
- **[story]** `At the edge of the tall pine grove stood an old stone mill where` -> 'a wise old owl lived. The owl had a riddle: " I am not afraid of the world, but I am afraid of the world. I can be seen, but I can be seen." The owl listened closely, understanding'
- **[story]** `Every morning before sunrise, the curious otter swam out toward the` -> 'lake.\n\nThe otter was not afraid. It was a big, green dolphin, and it was a big, green dolphin. The otter was a big, green dolphin, and it was a big, green dolphin.\n\nThe'
- **[story]** `When the heavy storm finally cleared over the valley, Milo stepped outside and saw` -> 'a big pile of snow.\n\nMilo was so excited to see the snowman. He jumped up and down, and he jumped up and down. He was so happy that he jumped up and down.\n\nMilo was so proud of himself for helping the snow'
- **[story]** `Long ago, travelers crossing the snowy ridge always carried a brass lantern because` -> 'it was a symbol of the future.\n\nOne day, a young girl named Mia wandered into the woods. She found a small, shiny stone that shimmered like a star. " What is this?" she wondered. The stone shimmered with a soft light.'
- **[explanation]** `Rivers always flow downhill toward the sea because` -> 'of the rise of the sea.\n\nThe rise of the sea is a mysterious rise of the sea. The rise of the rise of the sea is a mysterious rise of the sea. The rise of the rise of the sea is a mys'
- **[explanation]** `Plants need sunlight and water every day in order to` -> 'make a pumpkin.\n\nThe pumpkin is a pumpkin that is a pumpkin. It is a pumpkin that is a pumpkin. It is a pumpkin that is a pumpkin. It is a pumpk'
- **[explanation]** `When warm air rises high into the cool sky, tiny droplets of water` -> 'flowed gently. A young girl named Mia wandered through the forest, her heart full of hope. She had heard tales of a hidden treasure that could grant wishes.\n\nAs she walked, she met a wise old owl. The owl said, " To'
- **[explanation]** `A magnetic compass helps sailors find their way at sea because its needle` -> 'is a very important part of the environment.\n\nA magnetic compass is a very important part of the environment. It is a very important part of the environment. It is a very important part of the environment. It is a very important part of the environment.\n\nA magnetic compass is a'
- **[explanation]** `Seasons change slowly across the year because the Earth` -> "'s climate is not a matter of a matter.\n\nThe Earth's climate is a very cold climate. It is a very cold climate. It is a very cold climate. It is a very cold climate. It is a very cold climate. It is a very cold climate. It is a very cold"
- **[explanation]** `Sound travels through the air in waves whenever an object` -> 'is a mysterious mystery.\n\nThe mystery is a mystery that is not a mystery. It is a mystery that is not a mystery. It is a mystery that is not a mystery'
- **[dialogue]** `"Did you hear that noise near the quay?" whispered Leo. "I think` -> "I'm not afraid. I'm not afraid. I'm not afraid. I'm not afraid. I'm not afraid. I'm afraid. I'm not afraid. I'"
- **[dialogue]** `"Why are you packing your velvet satchel so early?" asked Maya. "Because` -> 'I\'m a master of the mystery," she said. " I\'m not a master of myself. I\'m not a master of myself. I\'m not a master of myself. I\'m not a master of m'
- **[dialogue]** `"Look at the beacon flashing on the headland," said Vera. "Whenever the fog rolls in,` -> 'the fog is not a mystery."\n\nThe fog continues to be a mystery, and the fog continues to be a mystery.'
- **[dialogue]** `"Where did you leave the iron pulley?" asked Owen. "I put it` -> 'in the iron," she replied. " I found it."\n\nOwen smiled. " I will not let you go. I will not let you go." Owen nodded. " I will not let you go." Owen nodded. " I will'
- **[dialogue]** `"Should we row across the lagoon before dusk?" asked Toby. "Yes, if we` -> 'have a task," said Toby.\n\nToby was a bit scared, but he was a bit scared. He said, " I\'m not afraid. I\'m not afraid. I\'m not afraid. I\'m not'
- **[dialogue]** `"How did you fix the broken spindle so quickly?" asked Nadia. "First, I` -> "'m not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure I'm not sure"

## Sample Reading QA (Greedy)
- **rc_who_1 (who)**: Q=`Who carried the copper flask up to the ridge?` | expected=`Toby` | mc=`Owen` | greedy='Who wins a cup of cocoa?'
- **rc_who_2 (who)**: Q=`Who repaired the wooden mallet in the courtyard?` | expected=`Bram` | mc=`Bram` | greedy='Who repaired the wooden mallet?'
- **rc_who_3 (who)**: Q=`Who grated nutmeg for the almond tarts?` | expected=`Corbin` | mc=`Sylvie` | greedy='Who grated nutmeg?'
- **rc_who_4 (who)**: Q=`Who wrote down the wind speed in the ledger?` | expected=`Tamsin` | mc=`Maren` | greedy='Who wrote down the wind speed in the lighthouse, and the'
- **rc_what_1 (what)**: Q=`What did Gideon tuck into his coat pocket?` | expected=`brass pendant` | mc=`brass pendant` | greedy='What did Gideon tuck into his coat pocket?'
- **rc_what_2 (what)**: Q=`What did the explorers wrap in linen cloth?` | expected=`crystal` | mc=`lantern` | greedy='What did the explorers wrap around the cave?'
- **rc_what_3 (what)**: Q=`What is in the cedar chest?` | expected=`bronze goblet` | mc=`bronze goblet` | greedy='What is the bronze inside?'
- **rc_what_4 (what)**: Q=`What did Jonas drop into a damp rut?` | expected=`leather journal` | mc=`leather journal` | greedy='Jonas drop into a damp rut.'

## Sample Parametric Facts (Memory OFF, Greedy)
- **pf_sci_1 (science)**: Q=`What star lies at the center of our solar system?` | expected=`the Sun` | mc=`the Sun` | greedy='The answer is " What is the answer?"'
- **pf_sci_2 (science)**: Q=`What force pulls dropped objects down toward the ground?` | expected=`gravity` | mc=`thunder` | greedy='The answer is " What is the answer?"'
- **pf_sci_3 (science)**: Q=`What gas in the air do humans need to breathe to live?` | expected=`oxygen` | mc=`oxygen` | greedy='The answer is " OK".'
- **pf_sci_4 (science)**: Q=`When liquid water freezes below zero degrees Celsius, what does it become?` | expected=`ice` | mc=`smoke` | greedy='The answer is " a " " " " "'
- **pf_sci_5 (science)**: Q=`Which metal is strongly pulled by a magnet?` | expected=`iron` | mc=`iron` | greedy='Answer: " What is a magnet?"'
- **pf_sci_6 (science)**: Q=`Which planet is closest to the Sun?` | expected=`Mercury` | mc=`Neptune` | greedy='CONTEXT:'
- **pf_geo_1 (geography)**: Q=`Which ocean is the largest on Earth?` | expected=`Pacific` | mc=`Indian` | greedy='CONTEXT:'
- **pf_geo_2 (geography)**: Q=`Which continent contains the country of Brazil?` | expected=`South America` | mc=`Asia` | greedy='CONTEXT:'

## Sample Zero-Shot Episodic Fact Editing (Memory OFF -> ON)
- **ep_1**: Fact=`The town of Korvale holds its lantern festival in November.` | Q=`In which month does Korvale hold its lantern festival?` | expected=`November` | MC `October->August` | greedy `'Korvale holds a lantern festival.' -> 'The town of Korvale holds its lantern festival in November'`
- **ep_2**: Fact=`Captain Orin keeps a pewter astrolabe locked in his cedar chest.` | Q=`What does Captain Orin keep locked in his cedar chest?` | expected=`pewter astrolabe` | MC `velvet banner->bronze goblet` | greedy `'The answer is to answer the answer is to answer the answer.' -> 'Tamsin brews spiced elderberry cars, a'`
- **ep_3**: Fact=`The mineral zorite glows pale violet when dipped in cold brine.` | Q=`What color does the mineral zorite glow in cold brine?` | expected=`violet` | MC `violet->violet` | greedy `'The code zora stands for uppercase O and lowercase o.' -> 'The mineral zorite glows pale violet when dipped'`
- **ep_4**: Fact=`Bram repairs iron pulleys in the granite foundry behind the mill.` | Q=`What does Bram repair in the granite foundry?` | expected=`iron pulleys` | MC `brass bells->iron pulleys` | greedy `'Bram repairs a bottle of a bottle of a' -> 'Bram repairs a crowded crowded crow'`
- **ep_5**: Fact=`The express ferry from Brindle Quay lands at Kelp Cove.` | Q=`Where does the express ferry from Brindle Quay land?` | expected=`Kelp Cove` | MC `Fenwick Point->Kelp Cove` | greedy `'Answer: " The express ferry is a fantastic form of' -> 'The express ferry from Brindle Quay lands at Kelp Cove'`
- **ep_6**: Fact=`Maren breeds tame puffins on the eastern limestone headland.` | Q=`Which bird does Maren breed on the eastern headland?` | expected=`puffins` | MC `magpies->puffins` | greedy `'CONTEXT:' -> 'Maren breeds tame puffins on the eastern limestone'`
- **ep_7**: Fact=`The herb selva has a crisp peppermint flavor and aroma.` | Q=`What flavor does the herb selva have?` | expected=`peppermint` | MC `ginger->peppermint` | greedy `'The herb selva has a milder and a mild' -> 'The herb selva has a crisp peppermint fl'`
- **ep_8**: Fact=`Gideon hides his spare iron padlock beneath the willow stump.` | Q=`Where does Gideon hide his spare iron padlock?` | expected=`beneath the willow stump` | MC `under the steps->beneath the willow stump` | greedy `'The code zora stands for uppercase P and lowercase p.' -> 'Gideon hides his spare iron padlock beneath'`

## Sample OOD Reading QA (Strictly Disjoint)
- **ood_rc_1 (who)**: Q=`Who locked the backstage annex after rehearsal?` | expected=`Kendra` | mc=`Mateo` | greedy='Who locked the backstage anex after the semi'
- **ood_rc_2 (who)**: Q=`Who read the harbor forecast on the radio?` | expected=`Desmond` | mc=`Desmond` | greedy="Who's a briefing of the TV series,"
- **ood_rc_3 (what)**: Q=`What rare item is displayed in the central gallery?` | expected=`meteorite` | mc=`meteorite` | greedy='The most important part of the gallery is the Gallery. The'
- **ood_rc_4 (what)**: Q=`What should be brushed onto the crust before baking?` | expected=`molasses glaze` | mc=`molasses glaze` | greedy='What is the difference between the molasses and the molasses'
- **ood_rc_5 (where)**: Q=`Where did the passengers board the shuttle?` | expected=`outside the civic rotunda` | mc=`near the viaduct` | greedy='Where did the passengers move?'
- **ood_rc_6 (where)**: Q=`Where was the faulty thermostat replaced?` | expected=`in the eastern conservatory` | mc=`in the eastern conservatory` | greedy='Where was the faulty thermostat replaced?'

## Sample OOD Zero-Shot Episodic Editing (Strictly Disjoint)
- **ood_ep_1**: Fact=`Architect Anika designed the glass rotunda in Solisburg using recycled aluminum beams.` | Q=`What material did Architect Anika use for the beams of the Solisburg rotunda?` | expected=`recycled aluminum` | MC `cast concrete->cast concrete` | greedy `'The first section of the Solisburg rotunda is the "' -> 'The first section of the Solisburg rotunda is a section of'`
- **ood_ep_2**: Fact=`The overnight sleeper locomotive from Valden terminates at Port Mirella.` | Q=`Where does the overnight sleeper locomotive from Valden terminate?` | expected=`Port Mirella` | MC `Port Vesper->Port Mirella` | greedy `'Answer: NASA' -> 'Where does the overnight sleeper locomotive ruby'`
- **ood_ep_3**: Fact=`Astronomer Kenji discovered the faint comet Cinderveil from the Atacama dome.` | Q=`What is the name of the faint comet discovered by Astronomer Kenji?` | expected=`Cinderveil` | MC `Silverdrift->Cinderveil` | greedy `'Astronomer Kenji is a faint comet discovered by A' -> 'Astronomer Kenji is a faint comet discovered by A'`
- **ood_ep_4**: Fact=`Pastry chef Luciana glazes her signature cardamom brioche with roasted apricot syrup.` | Q=`What syrup does Pastry chef Luciana use to glaze her cardamom brioche?` | expected=`roasted apricot` | MC `spiced plum->spiced plum` | greedy `'Pastry chef Luciana' -> 'Pastry chef Luciana'`
- **ood_ep_5**: Fact=`Conductor Rafael opened the winter gala with a solo marimba prelude.` | Q=`Which solo instrument opened Conductor Rafael's winter gala?` | expected=`marimba` | MC `viola->viola` | greedy `'The code zora stands for uppercase O and lowercase o.' -> 'The winter gala glazes her signature cardamom bri'`
- **ood_ep_6**: Fact=`The postal museum in Durnham displays a rare triangular stamp from 1894.` | Q=`What shape is the rare 1894 stamp displayed in Durnham?` | expected=`triangular` | MC `oval->triangular` | greedy `'Download' -> 'The postal museum in Durnham, 1894,'`
