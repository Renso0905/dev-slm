# Capabilities & Fluency Probe: m3_10m_500m

- **Inference params**: 9,616,900 (`V=4096`, `R=8`)
- **null_mem_bias**: learned=`2.6251`, effective=`2.6251`, `tau=6.1039`
- **Elapsed**: 113.37s on `cuda`

## Summary
- **Pillar 1 (Fluency & Speaking)**: distinct-2=`0.6947`, distinct-3=`0.8116`, rep-4gram=`0.1364`, term-rate=`0.3333`
- **Pillar 2 (Reading QA)**: MC=`29.2%`, Greedy Exact=`0.0%`, Greedy Substring=`4.2%`, Echo=`25.0%`
- **Pillar 3 (Parametric Facts, Mem OFF)**: MC=`41.7%`, Greedy Exact=`0.0%`, Greedy Substring=`0.0%`, Echo=`41.7%`
- **Pillar 4 (Zero-Shot Episodic Fact Editing)**: MC `10.0% -> 45.0%` (+35.0%), logprob lift `+5.158` nats (`173.85x`), Greedy Substring `0.0% -> 20.0%`, Retrieval recall `100.0%`
- **`[NULL_MEM]` Control**: QA MC `20.0% -> 20.0%`, mean |logprob drift|=`2.7758`, prose unchanged=`0.0%`

## Sample Fluency Continuations (Pure Causal, No <reg>)
- **[story]** `Once upon a time, in a quiet coastal village, a young clockmaker` -> 'sat on a bench, watching the clock. The clockmaker felt a pull in his heart. He had a secret that could change everything. He had a secret that could change everything. He had heard stories of a hidden treasure hidden in the town. The clockmaker had a secret: he could find'
- **[story]** `Late one autumn evening, Clara opened the dusty wooden chest and found` -> 'a letter from a girl named Alice. She wrote about a magical garden where flowers bloomed everywhere. Alice wrote about a magical garden where flowers bloomed everywhere. Each flower told a story of a magical garden. Alice wrote about a magical garden where flowers bloomed everywhere. Each flower told a story of a magical'
- **[story]** `At the edge of the tall pine grove stood an old stone mill where` -> 'a wise old man sat. He watched as the man spoke of a hidden treasure in the forest. The man felt a spark of hope. He decided to find the treasure. With a flashlight in hand, he set off on his journey. The trees whispered secrets, and the trees whispered secrets. He followed the'
- **[story]** `Every morning before sunrise, the curious otter swam out toward the` -> "shore. The otter was so excited to see the otter. He wanted to see the otter, but he was too scared to move. He tried to swim away, but he couldn't move. The otter was scared and he started to cry. Suddenly, he heard a voice. It was a friendly dolphin. The"
- **[story]** `When the heavy storm finally cleared over the valley, Milo stepped outside and saw` -> 'a small door. It was covered in vines and had a lock. Milo pushed the door open and stepped inside. Inside, there was a room filled with old toys and books. Milo felt a mix of excitement and fear. " What if I could find something amazing?" she thought.'
- **[story]** `Long ago, travelers crossing the snowy ridge always carried a brass lantern because` -> 'of the cold. The snowy hills were covered in snow, and the snow covered everything. The snow covered everything like a blanket, and the snow covered everything. The snow was cold, but the snow was warm. The snow was cold, but the snow was warm. The snow was cold, but the snow'
- **[explanation]** `Rivers always flow downhill toward the sea because` -> "it was a long way to get closer to the sea. The sea was a great adventure, and the sea was a symbol of the sea's wisdom."
- **[explanation]** `Plants need sunlight and water every day in order to` -> 'make a warm and warm and warm.'
- **[explanation]** `When warm air rises high into the cool sky, tiny droplets of water` -> 'flowed through the air. They danced in the air, their laughter echoing like music. The girl felt a warmth in her heart, knowing she had found a place where she belonged. The world around her was alive with colors and sounds. She realized that belonging was not just about'
- **[explanation]** `A magnetic compass helps sailors find their way at sea because its needle` -> 'is a magnetic compass.'
- **[explanation]** `Seasons change slowly across the year because the Earth` -> "'s Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth's Earth"
- **[explanation]** `Sound travels through the air in waves whenever an object` -> 'of the world. The world was a place of wonder, where dreams came true.'
- **[dialogue]** `"Did you hear that noise near the quay?" whispered Leo. "I think` -> 'it\'s a monster!" he replied. " I\'m not afraid!" he replied. " I\'m just a monster!" The monster laughed. " You are not scary! You are just a monster!" Leo felt a rush of relief. " I\'m'
- **[dialogue]** `"Why are you packing your velvet satchel so early?" asked Maya. "Because` -> 'you have a velvet," said Maya. " I\'m going to get a velvet." Maya smiled and said, " I\'m going to get a velvet velvet." Maya was so excited to see the'
- **[dialogue]** `"Look at the beacon flashing on the headland," said Vera. "Whenever the fog rolls in,` -> 'it\'s a little bit too heavy." Vera was so excited. She ran to the shore and started to roll. She rolled around and around until she was so tired. But then she noticed something else. A big, green frog hopped out of the water. It was a little frog! The frog hopped'
- **[dialogue]** `"Where did you leave the iron pulley?" asked Owen. "I put it` -> 'in the box," said her mom. " I found it in the box." " I found it," said her mom. " But I found it in the box." " I found it," said her mom. " But I found it in the box."'
- **[dialogue]** `"Should we row across the lagoon before dusk?" asked Toby. "Yes, if we` -> 'can see the moon," replied Toby. " But we must be careful." Toby nodded, feeling brave. " Let\'s go to the moon!" Toby agreed. They walked to the moon and saw the moon. Toby was so happy. He waved goodbye to the moon and ran back to his'
- **[dialogue]** `"How did you fix the broken spindle so quickly?" asked Nadia. "First, I` -> '\'ll help you fix it." Nadia was so happy and thanked Nadia for helping her. She thanked Nadia for helping her fix the broken spindle. Nadia was so happy that she had helped her friend. From then on, Nadia was always helping her when she'

## Sample Reading QA (Greedy)
- **rc_who_1 (who)**: Q=`Who carried the copper flask up to the ridge?` | expected=`Toby` | mc=`Clara` | greedy='Once upon a time, there was a little girl named Lily. She loved'
- **rc_who_2 (who)**: Q=`Who repaired the wooden mallet in the courtyard?` | expected=`Bram` | mc=`Nadia` | greedy='Answer: Answer: Answer: A'
- **rc_who_3 (who)**: Q=`Who grated nutmeg for the almond tarts?` | expected=`Corbin` | mc=`Felix` | greedy='Felix lit the brick stove.'
- **rc_who_4 (who)**: Q=`Who wrote down the wind speed in the ledger?` | expected=`Tamsin` | mc=`Caleb` | greedy='What is the wind speed??: What is the wind speed?'
- **rc_what_1 (what)**: Q=`What did Gideon tuck into his coat pocket?` | expected=`brass pendant` | mc=`brass pendant` | greedy='When leaving the tavern,lele, or a t'
- **rc_what_2 (what)**: Q=`What did the explorers wrap in linen cloth?` | expected=`crystal` | mc=`crystal` | greedy='Once upon a time, there was a little girl named Lily. She loved'
- **rc_what_3 (what)**: Q=`What is in the cedar chest?` | expected=`bronze goblet` | mc=`cedar pipe` | greedy='a bronze.'
- **rc_what_4 (what)**: Q=`What did Jonas drop into a damp rut?` | expected=`leather journal` | mc=`wicker hamper` | greedy='What did Jonas drop into a damp rut? Polly An'

## Sample Parametric Facts (Memory OFF, Greedy)
- **pf_sci_1 (science)**: Q=`What star lies at the center of our solar system?` | expected=`the Sun` | mc=`Mars` | greedy='The center of the center of the center of the'
- **pf_sci_2 (science)**: Q=`What force pulls dropped objects down toward the ground?` | expected=`gravity` | mc=`thunder` | greedy='Answer::::::::::::'
- **pf_sci_3 (science)**: Q=`What gas in the air do humans need to breathe to live?` | expected=`oxygen` | mc=`oxygen` | greedy='The Answer: Answer: Answer:'
- **pf_sci_4 (science)**: Q=`When liquid water freezes below zero degrees Celsius, what does it become?` | expected=`ice` | mc=`smoke` | greedy='Answer: Answer: Answer: A'
- **pf_sci_5 (science)**: Q=`Which metal is strongly pulled by a magnet?` | expected=`iron` | mc=`glass` | greedy='Once upon a time, there was a little girl named Lily. She loved'
- **pf_sci_6 (science)**: Q=`Which planet is closest to the Sun?` | expected=`Mercury` | mc=`Saturn` | greedy='The Sun is a majority of the Sun, and'
- **pf_geo_1 (geography)**: Q=`Which ocean is the largest on Earth?` | expected=`Pacific` | mc=`Pacific` | greedy='Once upon a time, there was a little girl named Lily. She loved'
- **pf_geo_2 (geography)**: Q=`Which continent contains the country of Brazil?` | expected=`South America` | mc=`Europe` | greedy='Answer: question.'

## Sample Zero-Shot Episodic Fact Editing (Memory OFF -> ON)
- **ep_1**: Fact=`The town of Korvale holds its lantern festival in November.` | Q=`In which month does Korvale hold its lantern festival?` | expected=`November` | MC `June->June` | greedy `'Once upon a time, there was a little girl named Lily. She loved' -> 'The lantern festival is a majority'`
- **ep_2**: Fact=`Captain Orin keeps a pewter astrolabe locked in his cedar chest.` | Q=`What does Captain Orin keep locked in his cedar chest?` | expected=`pewter astrolabe` | MC `copper spindle->pewter astrolabe` | greedy `'Captain Orin, Captain Orin, Cap' -> 'Captain Orin keeps a pewter cauldr'`
- **ep_3**: Fact=`The mineral zorite glows pale violet when dipped in cold brine.` | Q=`What color does the mineral zorite glow in cold brine?` | expected=`violet` | MC `emerald->violet` | greedy `'Once upon a time, there was a little girl named Lily. She loved' -> 'The mineral zorite glows pale violet when dipped'`
- **ep_4**: Fact=`Bram repairs iron pulleys in the granite foundry behind the mill.` | Q=`What does Bram repair in the granite foundry?` | expected=`iron pulleys` | MC `brass bells->brass bells` | greedy `'The granite foundry is a small, wooden wooden wooden' -> 'The herb selva has a crisp peppermint fl'`
- **ep_5**: Fact=`The express ferry from Brindle Quay lands at Kelp Cove.` | Q=`Where does the express ferry from Brindle Quay land?` | expected=`Kelp Cove` | MC `Kelp Cove->Kelp Cove` | greedy `'Answer::::::::::::' -> 'The riverboat Kestrel carries crates from Brindle'`
- **ep_6**: Fact=`Maren breeds tame puffins on the eastern limestone headland.` | Q=`Which bird does Maren breed on the eastern headland?` | expected=`puffins` | MC `herons->herons` | greedy `'Once upon a time, there was a little girl named Lily. She loved' -> 'Maren breeds tame puffins on the easter'`
- **ep_7**: Fact=`The herb selva has a crisp peppermint flavor and aroma.` | Q=`What flavor does the herb selva have?` | expected=`peppermint` | MC `ginger->ginger` | greedy `'The herb selva is a majority of the her' -> 'The herb selva has a crisp peppermint fl'`
- **ep_8**: Fact=`Gideon hides his spare iron padlock beneath the willow stump.` | Q=`Where does Gideon hide his spare iron padlock?` | expected=`beneath the willow stump` | MC `under the steps->under the steps` | greedy `'Answer::::::::::::' -> 'The iron padlock beneath the willow stump.'`
