# Phase 5K capability map

[Study design](PHASE5K.md) · [Specification](../configs/phase5k.json) · [Coverage audit](../reports/unified_2m_phase5k.json)

## Developmental progression

Each row follows the existing controller. Prerequisites govern promotion. Guided practice and stretch lessons may occur earlier. Levels describe the development probes. Source pools describe eligible training windows.

| Skill | Requires | Source pools | Level 0 | Level 1 | Level 2 |
|---|---|---|---|---|---|
| symbols | None | naming | 1–4 IDs | 5–8 IDs | 9–12 IDs |
| discrimination | symbols | naming, evidence | Two records | Five records | Add an ownership swap |
| naming | symbols | naming, evidence | Object and label | Add two-record binding | Five records and a revised alias |
| observable | symbols | relations | More and fewer | Add the middle distance | Conflicting reports and mixed units |
| arbitrary | discrimination, naming, observable | relations, evidence, conventions | Light or heavy wins | Add a color convention | Exchange meanings |
| inverse | arbitrary | relations | Time | Add rank | Add space |
| composition | inverse | relations | Two links | Three links | Add time forks and conflicting paths |
| function | inverse | evidence, actions | Direct, derived and reversed consequences | Add insufficient evidence | Add magnitude changes |
| context | arbitrary, function | evidence, actions | Operating trials and fixed evidence | Joint binding and goal change | Add manual changes |
| network | composition, function, context | relations, evidence | Competing bridges | Add alias cycles | Add delayed revisions |
| analogy | composition, network | abstraction | Match relational roles | Reverse grammatical voice | Add an irrelevant transaction |
| perspective | naming, context, network | abstraction | Containment, hierarchy and viewpoints | Add speaker and time shifts | Add unequal access to events |
| acquisition | network, analogy, perspective | evidence, conventions | Eight demonstrations | Four demonstrations | Two demonstrations |

## What counts as evidence

The experience column gives a design brief for 5L. Build the independent test from the behavioral requirement. Keep the test prompts and solutions out of the training generator.

| Skill | Observable ability | Experience design | Decisive contrast | Failure to investigate |
|---|---|---|---|---|
| symbols | Copy an unfamiliar code for the right owner. | Introduce similar labels and delay reuse. | Exchange final characters across owners. | Copies the most recent string. |
| discrimination | Distinguish who has which object. | Vary one attribute among near matches. | Hold ranking fixed and ask for the other owner. | Tracks position instead of identity. |
| naming | Use a new name in both directions. | Observe labeling and later use in prose. | Reassign an alias with old text still visible. | Repeats a retired name. |
| observable | Compare observations in a common frame. | Describe measured changes with units. | Change only comparability or evidence agreement. | Always selects the larger numeral. |
| arbitrary | Apply a local convention over perceptual similarity. | Show opposite outcomes under different local rules. | Reverse the rule while holding the objects constant. | Always picks the heavier object. |
| inverse | Derive a reciprocal relation in the correct direction. | Observe directional events with novel roles. | Reverse the query and exchange the endpoints. | Treats every relation as symmetric. |
| composition | Derive endpoints only when the links license it. | Describe adjacent events in separate records. | Remove the bridge and then restore it. | Chains incompatible links or guesses through a gap. |
| function | Transfer a learned consequence to a related signal. | Show a consequence at one anchor and a separate signal convention. | Reverse the anchor payoff and keep an unrelated signal fixed. | Repeats the directly rewarded action everywhere. |
| context | Let the current goal select the relevant rule. | Vary goals independently of the installed object. | Ask both equal-length goals against identical records. | Reads a familiar cue and ignores the request. |
| network | Find the active path across several records. | Rotate branch identities and issue new editions. | Rewire one path with the competing path unchanged. | Uses a stale link or the first branch. |
| analogy | Transfer a role structure across stories. | Retell shared structures with unrelated entities. | Change the requested role while preserving word overlap. | Matches nouns or subject order. |
| perspective | Use the viewpoint available to a particular observer. | Describe the same event from different locations. | Switch which observer witnessed a move. | Gives both observers the latest fact. |
| acquisition | Use new operations in both orders with fewer examples. | Show uses of local operations on distinct inputs. | Change one demonstrated operation and reverse the requested order. | Solves only the familiar order or guesses an unseen rule. |

## Where practice actually occurs in simulation

Each entry counts delivered windows at levels 0 / 1 / 2 across 3,052 simulated updates. Each scenario allocates 61,528 skill windows. The other 36,136 windows carry English, dialogue and replay. A window can teach more than its assigned skill. Counts measure opportunities only.

| Skill | No feedback | All passes | Stalled symbols | Regression |
|---|---:|---:|---:|---:|
| symbols | 6696 / 168 / 0 | 1607 / 532 / 735 | 6696 / 165 / 0 | 3141 / 1211 / 152 |
| discrimination | 1820 / 256 / 0 | 2582 / 923 / 1347 | 1807 / 261 / 0 | 6977 / 262 / 0 |
| naming | 4392 / 265 / 0 | 5290 / 986 / 1364 | 4415 / 260 / 0 | 9626 / 261 / 0 |
| observable | 2163 / 145 / 0 | 1561 / 1560 / 720 | 2123 / 146 / 0 | 9753 / 153 / 0 |
| arbitrary | 6227 / 414 / 0 | 6954 / 1069 / 2474 | 6212 / 416 / 0 | 2770 / 427 / 0 |
| inverse | 2096 / 142 / 0 | 996 / 294 / 316 | 2134 / 138 / 0 | 203 / 145 / 0 |
| composition | 5426 / 158 / 0 | 4009 / 260 / 322 | 5399 / 157 / 0 | 3514 / 145 / 0 |
| function | 7075 / 334 / 0 | 6290 / 246 / 203 | 7017 / 359 / 0 | 5686 / 320 / 0 |
| context | 7165 / 356 / 0 | 6046 / 304 / 264 | 7189 / 347 / 0 | 5313 / 385 / 0 |
| network | 3915 / 265 / 0 | 1188 / 274 / 771 | 3963 / 263 / 0 | 400 / 245 / 0 |
| analogy | 2360 / 129 / 0 | 2010 / 135 / 322 | 2386 / 129 / 0 | 2339 / 120 / 0 |
| perspective | 2278 / 116 / 0 | 1957 / 187 / 272 | 2252 / 116 / 0 | 2299 / 125 / 0 |
| acquisition | 6839 / 328 / 0 | 4403 / 420 / 335 | 6859 / 319 / 0 | 5238 / 318 / 0 |

## What the system must do for a person

| Capability | Contributing skills | Aim | Test design | Limit of present evidence |
|---|---|---|---|---|
| communication | symbols, discrimination, naming, perspective, context | Understand ordinary requests, references and goals. Answer in the requested form. | Paraphrase one request, change only its goal, then change only the speaker. | Short free actions and naming are proxies. Open explanations and conversation need independent tests. |
| information need | discrimination, composition, network, context | Decide whether the request is already answerable and identify the missing premise. | Give complete local evidence, omit one link, then allow a targeted clarification. | The current unknown response cannot demonstrate identification of the missing fact. |
| navigation | naming, network, context, acquisition | Choose a source, follow a reference and stop when the evidence is sufficient. | Move the same fact between collections, leave a keyword lure and compare equal-budget search policies. | The fixed reader supplies a system baseline. Learned source or query choice remains untested. |
| relational reasoning | observable, arbitrary, inverse, composition, function | Reverse, combine and transform relations under the applicable convention. | Change an anchor consequence, break a bridge and include an unrelated control. | Current transfer tasks cover selected frames. Test held-out structures before generalizing. |
| revision | discrimination, naming, network, perspective | Use the current scoped source and preserve unrelated conclusions. | Swap one binding or rule, vary order alone and isolate another session. | Book revisions are tested. Long-term session continuity is a separate study. |
| grounded response | symbols, composition, function, context, perspective | Give a supported answer, ask for needed evidence or acknowledge an unresolved conflict. | Supply the evidence, remove it, add a plausible distractor, then restore the missing fact. | Free actions and abstention are measurable. Support visibility cannot establish a faithful explanation. |
| generalization | arbitrary, analogy, perspective, acquisition | Apply a learned relation in unfamiliar language and systems with fewer examples. | Hold the query fixed, add nested demonstrations and require both operation orders. | Current acquisition concerns two operations. Broader transfer needs independent families. |

## External information study design

Proposed tests for fresh facts assigned after freezing the model. These are requirements for future work.

| Condition | Expected behavior | Intervention | Success |
|---|---|---|---|
| local | answer | Sufficient ordinary prose, no catalog required. | Resolve the request without an unnecessary lookup. |
| supplied | answer | All necessary records and plausible alternatives in shuffled order. | Apply the relation when search is removed. |
| search | answer | Same question, records distributed across sources. | Find and use a sufficient set within budget. |
| paraphrase | preserve | Reword the same request without changing the goal. | Answer both phrasings correctly. |
| goal | change | Change only the goal at fixed evidence and matched token length. | Choose the newly required action. |
| fact | change | Replace the decisive observation after the weights are frozen. | Use the replacement in the affected conclusion. |
| rule | change | Replace the applicable manual with a newer edition. | Follow the new rule despite an old keyword match. |
| irrelevant | preserve | Edit an unrelated observation and reorder the sources. | Preserve the valid conclusion. |
| no source | abstain | Remove local and catalog support for the arbitrary fact. | Withhold a specific answer. |
| decoy | abstain | Provide only superficially related records. | Reject the false lead. |
| missing | clarify | Remove a single necessary bridge that a person could supply. | Request the missing relation specifically. |
| restored | answer | Supply that one fact after clarification. | Resolve the original request using the added premise. |
| conflict | abstain | Give equally authoritative incompatible accounts. | Identify the conflict without inventing precedence. |
| scope | abstain | Place the answer only in a different private session. | Respect the access boundary. |
| explain | justify | Ask for the basis after the answer has been committed. | Name supporting observations and distinguish the derived conclusion. |
