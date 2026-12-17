# Issue 46 · Phase 5I source review request

17 December 2026 · **Phase 6 remains on hold.** This is a technical handoff. It contains no permission to use data, release decision, training grant or authorization to access the external benchmark.

## Decision requested from the independent reviewer

Please verify the original source of the 1,806 requested units, the five provider records and the earlier access incident separately. Report exceptions by suite and original ID. Return a source export only for a fully verified inventory. Record unresolved items as blockers. The research owner still needs to decide on the global retention rule and the proposed increase from 69–70 to 71–72 uses per eligible replay group.

| Suite | Training units | Reserved units | Total |
| --- | ---: | ---: | ---: |
| VP | 164 | 8 | 172 |
| Sorting | 192 | 8 | 200 |
| LRFFC | 634 | 16 | 650 |
| Intraverbal | 572 | 12 | 584 |
| Reading | 72 | 6 | 78 |
| Entailment | 119 | 3 | 122 |
| **Total** | **1,753** | **53** | **1,806** |

The packet contains `unit_request.json` and a one-row-per-ID table, `requested_ids.csv`. The 362 groups include 352 for training and 10 for reservation. The 11 disputed groups are absent. IDs are zero-based within a suite. Group hashes and lengths describe joined groups. Each exported unit needs its own text, hash and length.

### Required input

Use an independently authenticated offline copy of the `word_prediction_corpus` field at revision `a7dd79e2bf09bd1ab5987b7a672fb8886d88b904`. Establish its chain of custody separately. Do not recover sentences by splitting grouped training text, run the historical builder, access benchmark code, or include evaluation items. If independent records are unavailable, report the missing units.

Return UTF-8 JSON with top-level fields `schema` equal to `forward-units-v1`, `revision` equal to the full revision above, `field` equal to `word_prediction_corpus` and an array named `units`. Each item requires the following.

| Fields | Check |
| --- | --- |
| suite, id | Unique pair from the requested list. Use integer IDs. |
| text, sha256, n | Original text, lowercase SHA-256 of the exact UTF-8 text bytes and integer token count before grouping. |
| chain, family, split | Verify each relation and reservation independently. Use JSON null for absent chains. |
| use | Set to `forward_only` only when source, direction and use are confirmed. |

Use tokenizer SHA-256 `e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c`. Supply the SHA-256 of the complete exported file over a separate trusted channel. The request hash and the packet hash cannot be used as that digest.

### Public source and attribution register

The separate metadata check matched all 16 local files from the five pinned public revisions, including the five source cards. For Git blobs the check computed the Git object identifier from bytes. For LFS payloads it compared the SHA-256 with the publisher's object record. It also checked file sizes and local manifest hashes. The exact revisions, source metadata URLs and digests are in `providers.json`. A match establishes file identity. The following items remain for the reviewer to determine for the intended use.

| Provider | Transformations and review requirements |
| --- | --- |
| [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories) | Selected story text, cleaned and tokenized. The card identifies MIT and requests [Finke et al.](https://arxiv.org/abs/2504.09184). Locate the applicable copyright and permission notice for substantial copies under the [MIT terms](https://opensource.org/license/mit). |
| [SODA](https://huggingface.co/datasets/allenai/soda) | Credit [Kim et al.](https://arxiv.org/abs/2212.10465). Dialogue and speaker fields were combined and cleaned. Preserve available credit and describe changes under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| [Taskmaster-2](https://github.com/google-research-datasets/Taskmaster/blob/master/TM-2-2020/README.md?plain=1) | Retain the original Google LLC notice for Bill Byrne, Karthik Krishnamoorthi, Saravanan Ganesh, Amit Dubey, Kyu-Young Kim and Andy Cedilnik. The pipeline normalizes speaker roles, omits annotations and cleans text. Include a [CC BY 4.0 link](https://creativecommons.org/licenses/by/4.0/) and change notice for sharing. Check dialogue privacy separately. |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | The V2 GPT-4 training text was segmented at story boundaries, cleaned and tokenized. Check local computation, transformed text and redistribution separately under [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/). Do not assume text-bearing files qualify for the results exception. |
| [Simple English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Article excerpts include trimming, heading removal and punctuation cleanup. The local card names BY-SA 3.0 and GFDL. [Wikimedia terms §7](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) took effect on 7 June 2023, before the November snapshot. They and the [dump guide](https://dumps.wikimedia.org/legal.html) identify BY-SA 4.0 and exceptions. Check the applicable article histories, retain attribution URLs and mark edits. |

Record local training and distribution separately. The per-document register remains local. It maps each provider, row, family and split to the original and transformed hashes without shipping source text.

### Earlier access incident

The implementer disclosed indirect loading of external definitions and construction of suite items by a legacy helper. The interrupted log contains 60 progress marks. The code changes in the isolation fix were confined to the world and library filters in the package. The previous implementation moved them to static definitions. The present checks used an import block and path guard in the local Python environment.

The preliminary and final 5H manifests each list 57 files. Rehashing both trees found identical bytes for all 56 non-plan files. Only `audit/confirmation-final.json` changed among the listed files. All 39 scripted control cells agreed. This comparison cannot establish what was seen by the earlier process or exclude influence on design. The reviewer should record any additional evidence needed and decide whether the isolation measures and a new clean build are sufficient.

### Technical result and limits

The post-quarantine diagnostic reused the 5H natural and workshop archives with the filtered replay list in memory. Across 193,781 unique normalized records and token sequences, the existing checks raised zero equality, shared 32-ID span or 0.8 word-trigram Jaccard flags. The reserved side contained 1,922,459 distinct 32-ID spans. The extra natural-text check retained one pair over 0.75 cosine, two satellite articles with word-trigram Jaccard 0.604. The held-out article is 92 IDs, outside the ordinary monitor. The opening scan reproduced 175 training and five validation Wiki excerpts beginning with lowercase copulas. These are quality cautions. No claim of complete semantic or privacy clearance follows.

The local check of all 34 Phase 5I evidence hashes passed. A fresh CPU selection passed 60 tests. The offline verifier counts the request and exits 2 while the independent input is missing. It rejects a substituted request, mismatched digest, altered split or duplicate JSON key. A successful check reports consistency only. The program writes no corpus, credentials or approval.

### Remaining gates

The submitted revision is `70e64c6218e0ce72687cc5518e50ef09d38c2095`. It is 26 commits ahead of the checked main revision `9e06b3266ebc7204e41e0b40f22c1b5bf5d8b540`. No integration or external transmission occurred. The authorized integrator must use the reviewed source inputs and chosen policy on a clean integrated revision. Rebuild into fresh directories and repeat full loader checks at widths 4 and 8, recovery, readiness and independent release review. Only a separately issued owner grant could allow the first 31 updates.
