# Capabilities & Fluency Probe: m3_10m_v8k_stage2_100m

- **Inference params**: 9,868,292 (`V=8192`, `R=8`)
- **null_mem_bias**: learned=`0.5782`, effective=`0.5782`, `tau=5.587`
- **Elapsed**: 120.9s on `cuda`

## Summary
- **Pillar 1 (Fluency & Speaking)**: distinct-2=`0.5799`, distinct-3=`0.6864`, rep-4gram=`0.253`, term-rate=`0.3333`
- **Pillar 2 (Reading QA)**: MC=`41.7%`, Greedy Exact=`8.3%`, Greedy Substring=`16.7%`, Echo=`4.2%`
- **Pillar 3 (Parametric Facts, Mem OFF)**: MC=`54.2%`, Greedy Exact=`0.0%`, Greedy Substring=`0.0%`, Echo=`12.5%`
- **Pillar 4 (Zero-Shot Episodic Fact Editing)**: MC `30.0% -> 85.0%` (+55.0%), logprob lift `+7.486` nats (`1782.37x`), Greedy Substring `0.0% -> 35.0%`, Retrieval recall `100.0%`
- **`[NULL_MEM]` Control**: QA MC `60.0% -> 20.0%`, mean |logprob drift|=`12.0323`, prose unchanged=`40.0%`
- **OOD Reading QA (Strictly Disjoint)**: MC=`50.0%`, Greedy Exact=`8.3%`, Greedy Substring=`16.7%`, Echo=`8.3%`
- **OOD Zero-Shot Episodic Editing (Strictly Disjoint)**: MC `40.0% -> 90.0%` (+50.0%), logprob lift `+11.888` nats (`145451.79x`), Greedy Substring `0.0% -> 20.0%`, Retrieval recall `100.0%`

## Sample Fluency Continuations (Pure Causal, No <reg>)
- **[story]** `Once upon a time, in a quiet coastal village, a young clockmaker` -> 'named Samuel sat alone. He watched the children play, feeling a connection to the past.\n\nOne day, a young girl named Lily approached him. " Why are you sad?" she asked. Samuel sighed, " I lost my favorite toy. I lost my favorite'
- **[story]** `Late one autumn evening, Clara opened the dusty wooden chest and found` -> "a bottle. Owen handed a violet pitcher to Clara outside the pier. Later that afternoon, Clara carried that violet pitcher into the lighthouse.\nQuestion: Where did Owen's v"
- **[story]** `At the edge of the tall pine grove stood an old stone mill where` -> 'a wise old owl lived. The owl had a riddle: " I can fly without wings, but I cannot fly without wings. I cannot fly without wings. I cannot fly without wings. I cannot fly without wings. I cannot fly without wings. I'
- **[story]** `Every morning before sunrise, the curious otter swam out toward the` -> 'lake.\n\nAs they swam, they saw a shadow moving in the distance. A small fish jumped out of the water, looking sad. The otter swam closer, its eyes shining with hope. " I can help you find your way home," it said. The fish'
- **[story]** `When the heavy storm finally cleared over the valley, Milo stepped outside and saw` -> 'a pile of snow.\n\n" Oh no!" he cried. " I need a snowman to hurt you!"\n\n" Oh no!" he cried. " I need a snowman to hurt you!"\n\n" Oh no!"'
- **[story]** `Long ago, travelers crossing the snowy ridge always carried a brass lantern because` -> 'it was a symbol of hope.\n\nOne day, a young girl named Mia wandered into the woods. She felt a pull to the old oak tree. As she walked, she noticed a small, shiny stone in the mud. Curious, she picked it up and felt a rush'
- **[explanation]** `Rivers always flow downhill toward the sea because` -> 'the sea is not a mine.\n\nRivers are not a mine, but a mine is a mine. Rivers are not a mine, but a mine is a mine. Rivers are not a mine. Rivers are not a mine. Rivers are not'
- **[explanation]** `Plants need sunlight and water every day in order to` -> 'make a difference.\n\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffective\nEffect'
- **[explanation]** `When warm air rises high into the cool sky, tiny droplets of water` -> 'swirled around the kite. A young girl named Mia watched as the kite danced in the sky, and the kite danced in the wind. She felt a pull to touch it, as if it was a dream.\n\nSuddenly, a shadow moved in the sky. A giant bird flew'
- **[explanation]** `A magnetic compass helps sailors find their way at sea because its needle` -> 'is a good way to help them.'
- **[explanation]** `Seasons change slowly across the year because the Earth` -> "'s surface is not a milder, but a milder, milder, milder, milder, milder, milder, milder, milder, milder, milder, milder, milder, milder,"
- **[explanation]** `Sound travels through the air in waves whenever an object` -> 'is a pair of ships.\n\nSound travels through the air, and a few torches the ships. A few torches the ships to the ships. A few torches the ships to the ships. A few torches the ships to the'
- **[dialogue]** `"Did you hear that noise near the quay?" whispered Leo. "I think` -> 'I\'m not afraid. I\'m not afraid."\n\n" I\'m not afraid," Leo said. " I\'m not afraid. I\'m not afraid. I\'m not afraid.'
- **[dialogue]** `"Why are you packing your velvet satchel so early?" asked Maya. "Because` -> 'I want to be a master," she replied. " I want to be a master, but I want to be a master."\n\nThe girl thought about it. " I want to be a master," she said. " I want to be a master!'
- **[dialogue]** `"Look at the beacon flashing on the headland," said Vera. "Whenever the fog rolls in,` -> 'the fog is not a mystery."\n\nThe fog continues to be a mystery, and the fog continues to change. The fog continues to change, and the fog continues to change.'
- **[dialogue]** `"Where did you leave the iron pulley?" asked Owen. "I put it` -> 'on my head," Owen replied. " I don\'t know."\n\nOwen smiled. " I don\'t know. I\'ll take it." Owen nodded. " I\'ll take it. I\'ll take it." Owen'
- **[dialogue]** `"Should we row across the lagoon before dusk?" asked Toby. "Yes, if we` -> 'push the wind, we will push the wind."\n\nToby nodded, and they pushed the wind. The wind rushed past them, and the wind blew fiercely. Suddenly, a shadow moved in the distance. A giant dinosaur appeared, looking sad.'
- **[dialogue]** `"How did you fix the broken spindle so quickly?" asked Nadia. "First, I` -> 'will fix it," she replied.\n\nNadia smiled and said, " I will fix it before I need a tape." Nadia nodded and said, " I will fix it before I need a tape." Nadia agreed and worked hard. Nadia worked'

## Sample Reading QA (Greedy)
- **rc_who_1 (who)**: Q=`Who carried the copper flask up to the ridge?` | expected=`Toby` | mc=`Owen` | greedy='Owen'
- **rc_who_2 (who)**: Q=`Who repaired the wooden mallet in the courtyard?` | expected=`Bram` | mc=`Bram` | greedy='Outside'
- **rc_who_3 (who)**: Q=`Who grated nutmeg for the almond tarts?` | expected=`Corbin` | mc=`Sylvie` | greedy='Passage'
- **rc_who_4 (who)**: Q=`Who wrote down the wind speed in the ledger?` | expected=`Tamsin` | mc=`Maren` | greedy='Maren'
- **rc_what_1 (what)**: Q=`What did Gideon tuck into his coat pocket?` | expected=`brass pendant` | mc=`ivory scroll` | greedy='Gideon'
- **rc_what_2 (what)**: Q=`What did the explorers wrap in linen cloth?` | expected=`crystal` | mc=`crystal` | greedy='coral'
- **rc_what_3 (what)**: Q=`What is in the cedar chest?` | expected=`bronze goblet` | mc=`bronze goblet` | greedy='bronze goblet'
- **rc_what_4 (what)**: Q=`What did Jonas drop into a damp rut?` | expected=`leather journal` | mc=`pewter carafe` | greedy='Jonas'

## Sample Parametric Facts (Memory OFF, Greedy)
- **pf_sci_1 (science)**: Q=`What star lies at the center of our solar system?` | expected=`the Sun` | mc=`the Sun` | greedy='star lies at the center of our solar system.'
- **pf_sci_2 (science)**: Q=`What force pulls dropped objects down toward the ground?` | expected=`gravity` | mc=`gravity` | greedy='force pulses'
- **pf_sci_3 (science)**: Q=`What gas in the air do humans need to breathe to live?` | expected=`oxygen` | mc=`oxygen` | greedy='gas'
- **pf_sci_4 (science)**: Q=`When liquid water freezes below zero degrees Celsius, what does it become?` | expected=`ice` | mc=`ice` | greedy='zero degrees'
- **pf_sci_5 (science)**: Q=`Which metal is strongly pulled by a magnet?` | expected=`iron` | mc=`iron` | greedy='A magnet'
- **pf_sci_6 (science)**: Q=`Which planet is closest to the Sun?` | expected=`Mercury` | mc=`Saturn` | greedy='planet'
- **pf_geo_1 (geography)**: Q=`Which ocean is the largest on Earth?` | expected=`Pacific` | mc=`Atlantic` | greedy='ocean'
- **pf_geo_2 (geography)**: Q=`Which continent contains the country of Brazil?` | expected=`South America` | mc=`Europe` | greedy='Brazil'

## Sample Zero-Shot Episodic Fact Editing (Memory OFF -> ON)
- **ep_1**: Fact=`The town of Korvale holds its lantern festival in November.` | Q=`In which month does Korvale hold its lantern festival?` | expected=`November` | MC `June->November` | greedy `'Korvale' -> 'November'`
- **ep_2**: Fact=`Captain Orin keeps a pewter astrolabe locked in his cedar chest.` | Q=`What does Captain Orin keep locked in his cedar chest?` | expected=`pewter astrolabe` | MC `bronze goblet->pewter astrolabe` | greedy `'cedar chest' -> 'pewter astrolabe locked gently under the slow cart wheels'`
- **ep_3**: Fact=`The mineral zorite glows pale violet when dipped in cold brine.` | Q=`What color does the mineral zorite glow in cold brine?` | expected=`violet` | MC `violet->violet` | greedy `'iron' -> 'violet when dipped in cold brine.'`
- **ep_4**: Fact=`Bram repairs iron pulleys in the granite foundry behind the mill.` | Q=`What does Bram repair in the granite foundry?` | expected=`iron pulleys` | MC `iron pulleys->iron pulleys` | greedy `'spruce satchel' -> 'pewter astrolabe'`
- **ep_5**: Fact=`The express ferry from Brindle Quay lands at Kelp Cove.` | Q=`Where does the express ferry from Brindle Quay land?` | expected=`Kelp Cove` | MC `Halwick Pier->Kelp Cove` | greedy `'at the island' -> 'turquoise'`
- **ep_6**: Fact=`Maren breeds tame puffins on the eastern limestone headland.` | Q=`Which bird does Maren breed on the eastern headland?` | expected=`puffins` | MC `puffins->puffins` | greedy `'wils' -> 'puffins'`
- **ep_7**: Fact=`The herb selva has a crisp peppermint flavor and aroma.` | Q=`What flavor does the herb selva have?` | expected=`peppermint` | MC `peppermint->peppermint` | greedy `'ivory pitcher' -> 'crisp peppermint flavor and a speckled pewter ca'`
- **ep_8**: Fact=`Gideon hides his spare iron padlock beneath the willow stump.` | Q=`Where does Gideon hide his spare iron padlock?` | expected=`beneath the willow stump` | MC `at the granary->beneath the willow stump` | greedy `'at the island' -> 'crimson'`

## Sample OOD Reading QA (Strictly Disjoint)
- **ood_rc_1 (who)**: Q=`Who locked the backstage annex after rehearsal?` | expected=`Kendra` | mc=`Mateo` | greedy='Mateo packed the backstage annex after rehears'
- **ood_rc_2 (who)**: Q=`Who read the harbor forecast on the radio?` | expected=`Desmond` | mc=`Desmond` | greedy='At the end of the morning'
- **ood_rc_3 (what)**: Q=`What rare item is displayed in the central gallery?` | expected=`meteorite` | mc=`antique sextant` | greedy='Item'
- **ood_rc_4 (what)**: Q=`What should be brushed onto the crust before baking?` | expected=`molasses glaze` | mc=`molasses glaze` | greedy='Mix rolled rye with molasses glaze'
- **ood_rc_5 (where)**: Q=`Where did the passengers board the shuttle?` | expected=`outside the civic rotunda` | mc=`outside the civic rotunda` | greedy='inside the civic rotunda'
- **ood_rc_6 (where)**: Q=`Where was the faulty thermostat replaced?` | expected=`in the eastern conservatory` | mc=`in the eastern conservatory` | greedy='in the eastern conservatory'

## Sample OOD Zero-Shot Episodic Editing (Strictly Disjoint)
- **ood_ep_1**: Fact=`Architect Anika designed the glass rotunda in Solisburg using recycled aluminum beams.` | Q=`What material did Architect Anika use for the beams of the Solisburg rotunda?` | expected=`recycled aluminum` | MC `recycled aluminum->recycled aluminum` | greedy `'Passage: Meanwhile, the cart from K' -> 'at dawn'`
- **ood_ep_2**: Fact=`The overnight sleeper locomotive from Valden terminates at Port Mirella.` | Q=`Where does the overnight sleeper locomotive from Valden terminate?` | expected=`Port Mirella` | MC `Port Orlov->Port Mirella` | greedy `'war' -> 'port Mirella'`
- **ood_ep_3**: Fact=`Astronomer Kenji discovered the faint comet Cinderveil from the Atacama dome.` | Q=`What is the name of the faint comet discovered by Astronomer Kenji?` | expected=`Cinderveil` | MC `Silverdrift->Cinderveil` | greedy `'faint comet' -> 'Astronomer Kenji'`
- **ood_ep_4**: Fact=`Pastry chef Luciana glazes her signature cardamom brioche with roasted apricot syrup.` | Q=`What syrup does Pastry chef Luciana use to glaze her cardamom brioche?` | expected=`roasted apricot` | MC `spiced plum->roasted apricot` | greedy `'syrup' -> 'syrup'`
- **ood_ep_5**: Fact=`Conductor Rafael opened the winter gala with a solo marimba prelude.` | Q=`Which solo instrument opened Conductor Rafael's winter gala?` | expected=`marimba` | MC `bassoon->marimba` | greedy `'It is known for its moss and ferns.' -> 'Passage: Meanwhile, the cart from K'`
- **ood_ep_6**: Fact=`The postal museum in Durnham displays a rare triangular stamp from 1894.` | Q=`What shape is the rare 1894 stamp displayed in Durnham?` | expected=`triangular` | MC `oval->triangular` | greedy `'shape' -> 'leaf layer'`
