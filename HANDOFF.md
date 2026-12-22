# Anonymini research handoff

**Paused on December 22, 2026 UTC. Fictional data only.** Keep the Hugging Face model and dataset in draft. No model has qualified for use on real conversations. A returned draft can still identify someone. A refusal can also conceal a failure to preserve meaning. Check both.

Start with [the latest data revision](https://github.com/HumanAssisted/anonymini/tree/5618ed06bf25993a75303c93f548faf96502063d), [the dataset card](cards/dataset.md) and [the local examples](README.md#try-it-locally). The most useful next experiment is whether a model can identify the role of a value while leaving an ordinary use of the same value alone. The new dispute examples have been reviewed and tested. We have **no fitted result on this edition**.

## How close is the local model to Gemini?

**The local models still miss clues and change meaning.** On the [second frozen test](evaluation/fresh-contrast.jsonl), the selected multilingual BERT model passed 118 of 144 conversations (81.9%). Gemini 4 Neon XHigh passed 139 (96.5%). The best local count was 119 for the same 177M encoder trained on paired examples without the extra supervision. The one-case difference is too small to guide model choice on its own.

[We selected](evaluation/fresh.py) multilingual BERT with paired examples and a training task that predicts why a span matters. The local system had to score higher on the joint test, with a positive lower 95% confidence limit and no extra violations. It passed three cases that Gemini missed and missed 24 that Gemini passed. The gap was **−14.6 percentage points** (paired 95% interval −23.6 to −6.3). The seven additional violations included two visible clues and five responses where the instructions required withholding the entire conversation. The comparison failed both criteria.

| System | Joint / 144 | Both readings / 72 | Violations | Eligible withheld / 135 | Links / 48 | Clean kept / 27 |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon XHigh | 139 | 67 | 0 | 0 | 47 | 26 |
| Multilingual BERT · pairs and reasons | 118 | 48 | 7 | 11 | 43 | 20 |
| Multilingual BERT · pairs | 119 | 48 | 7 | 10 | 43 | 22 |
| Multilingual BERT · parent | 108 | 44 | 8 | 17 | 43 | 16 |
| Gemma 3 270M · pairs and reasons | 113 | 45 | 9 | 8 | 38 | 23 |
| Gemma 4 E2B-it · pairs and reasons | 111 | 45 | 10 | 13 | 40 | 23 |
| Gemma 4 E2B-it · parent | 99 | 40 | 7 | 17 | 35 | 16 |
| Gemma 3 1B · parent | 103 | 42 | 6 | 12 | 39 | 15 |
| Qwen3.5 2B · parent | 107 | 44 | 7 | 12 | 42 | 17 |
| Rules | 100 | 34 | 30 | 9 | 40 | 27 |

The [recorded counts](evaluation/fresh-results.json) cover complete pipelines. Each pair changes the context. A pass requires a correct refusal or a returned draft that passes privacy, meaning and reference checks. The selected local model passed 39 English, 39 Swedish and 40 Spanish cases of 48 each. Gemini passed 44, 47 and 48. The 255 turns share 24 topics across languages. [The paired analysis](evaluation/fresh_stats.py) resamples whole topics 20,000 times with seed 1729, keeping all six related conversations together. This interval describes variation across the fictional topics. It cannot estimate a real user's risk.

Each of the 144 reference requests used one unmarked fictional conversation, the fixed instructions and an isolated session without tools or earlier answers. One transport failure returned no text and was retried once. We kept the first completed answer. The comparison used [this source revision](https://github.com/HumanAssisted/anonymini/tree/142e130ea7dc0a1efcbd142fc417b815047fb091). The repository includes the test, expected outcomes, scorer and aggregate results. The original provider replies stay out of the distribution and all training sets. Exact reproduction of the provider score requires those replies. A new request may produce a different answer.

[Codex also reviewed all 144 pairs of outputs](evaluation/fresh-review.json) in shuffled order, accepting 120 local drafts or refusals and 143 from Gemini. That looser review allowed small wording changes. It had access to the expected outcomes and previous aggregate counts. It has no independent human adjudication. We retained the original scores.

The 144 cases now serve as regression tests. The later policy, data and adapters benefited from the failure analysis. Any claim of improvement over a frontier model needs another frozen comparison on new cases.

## Data available at the pause

| [Configuration](cards/dataset.md) | Training | Validation | What to inspect |
|---|---:|---:|---|
| Expanded default | 12,906 | 207 | Names, money, places, events, roles and distinctive descriptions |
| Privacy | 2,880 | 240 | The same word as an identifying clue or an ordinary detail |
| Objects | 192 | — | An item's function versus an identifying decoration |
| Roles | 2,400 | 432 | Name, key, ordinary word, amount or age |
| Bindings | 2,304 | 576 | Two values, with both their order and meaning reversed |
| Disputes | 2,304 | 576 | Corrections, linked facts, proposed terms, defects and denials |
| **Paragraphs** | **22,986** | **2,031** | Separate pools. No single fit consumed all of these. |
| Coreference conversations | 144 | 24 | Who mentioned which person, item or offer across turns |

The seven configurations total 25,185 records in 13 files when staged with the expanded default. Siblings reuse wording. Treat a template family as a unit when splitting or measuring uncertainty. English, Swedish and Spanish each contribute 768 training and 192 validation paragraphs to the [dispute set](research/disputes.py).

### What makes the detail private?

The same words can do different jobs. A bid of 4,082 needs an amount band. A reference of 4082 needs an identifier. An ordinary count of copies carries a different meaning. The current runner often withholds a view containing unexplained digits, so we check that cost separately. A uniquely decorated suitcase could give away the incident. Its torn lining may be why the parties disagree. Losing that fact can change the dispute.

We ask what a reader could infer from the **whole authorized view**. Could the reader find a record, learn a sensitive fact, identify a person from a combination of details, or link a later phrase to a distinctive object? Then we ask what the parties need to keep, including ownership, price scale, uncertainty, a denial or a condition on an offer. This approach draws on [TAB's distinction between direct and indirect identifiers](https://arxiv.org/abs/2202.00443) and [NIST's treatment of disclosure risk](https://csrc.nist.gov/pubs/sp/800/188/final). It is a policy for these fictional examples. It gives no statistical guarantee about how many real people share the remaining details.

| What changes the decision | Supervision |
|---|---|
| An ordinary use has no identifying function | `KEEP` |
| A name, account or collection code permits a lookup | `DIRECT_LOOKUP` |
| A phrase reveals an age, ethnicity, amount or other personal fact | `PERSONAL_TRAIT` |
| A place, event, job or decoration may identify the incident | `DISTINCTIVE_CLUE` |
| Combined facts make a more specific location unsafe to retain | `COMBINATION_CLUE` |
| A later phrase points back to an earlier identifying description | `REPEATED_CLUE` |

A known district can become “a district in Stockholm.” If the conversation already names Stockholm or includes another narrowing clue, the renderer may use “an urban district.” With two plausible owners, the word “bag” alone cannot select an owner. The [linker](anonymini/references.py) uses the speaker, possessives, explicit descriptions and competing objects. A generic phrase can stay ambiguous. The runner can withhold an entire view if a more specific reference cannot be resolved safely. Model predictions remain fallible.

For example, the dispute set generalizes a backpack with a map stitched in vermilion thread to `[BACKPACK_1]`. A backpack with a loose buckle stays in the text. The buckle could explain the complaint. Keep the condition, denial, owner and tense of an offer even when you generalize a person or amount.

### Verify the examples

Run from the repository root with Python 3.11. These commands need no model downloads. The queue shows detector proposals and per-paragraph targets. The trace connects the decision for each group to its generated examples.

```sh
python3 -B -m research.disputes
python3 -B -m research.disputes --queue | sed -n '1p'
python3 -B -m research.disputes --trace | wc -l
python3 -B -m unittest tests.test_disputes tests.test_dispute_scores
python3 -B -m research.export_rust --check
```

We checked 432 group approvals. Of the 456 validation rows with private material, the rules supplied all expected spans in 50, some in 78 and none in 328. A further 120 examples are ordinary controls. [Overlap checks](evaluation/dispute_overlap.py) exclude complete probes, marked phrases and four-word matches against the 255 turns in the second comparison. There are 88 shared individual words counted by type. The checks also caught a color word and two Swedish noun phrases shared with earlier validation. We revised the new examples and verified the updated decisions.

These are development examples. We changed rules and examples during review when they disagreed. Codex reviewed the examples and the rules. There is no independent human adjudication. Passing the replay cannot demonstrate generalization.

## What helped in development

### Changes to training

The additional pairs helped much more than the reason heads on the [120 paired checks](https://github.com/HumanAssisted/anonymini/tree/142e130ea7dc0a1efcbd142fc417b815047fb091). An exact pair requires both rewrites, including unchanged text. Raw counts compare the detector spans before applying rules. Link tests use [separate conversations](evaluation/ownership.py) with an unambiguous reference. All figures use one seed.

| System | Raw exact / 240 | Exact / 240 | Both / 120 | Visible clue / returned | Links / 60 |
|---|---:|---:|---:|---:|---:|
| Rules | — | 134 | 28 | 79 / 216 | 44 |
| Multilingual BERT · parent | 120 | 139 | 40 | 10 / 210 | 48 |
| Multilingual BERT · replay | 120 | 140 | 41 | 11 / 206 | 48 |
| Multilingual BERT · replay with reasons | 124 | 141 | 43 | 11 / 210 | 48 |
| Multilingual BERT · pairs | 178 | 184 | 68 | 11 / 230 | 36 |
| Multilingual BERT · pairs with reasons | 175 | 180 | 65 | 11 / 230 | 40 |
| Gemma 3 270M · replay | 102 | 119 | 37 | 10 / 183 | 42 |
| Gemma 3 270M · replay with reasons | 115 | 132 | 41 | 11 / 206 | 46 |
| Gemma 3 270M · pairs | 159 | 171 | 64 | 13 / 232 | 48 |
| Gemma 3 270M · pairs with reasons | 162 | 173 | 65 | 12 / 231 | 50 |
| Gemma 4 E2B-it · parent | 99 | 109 | 25 | 5 / 171 | 44 |
| Gemma 4 E2B-it · pairs with reasons | 172 | 176 | 62 | 14 / 232 | 48 |

The 177M encoder with pairs gained 27 complete pairs over replay but lost 12 links. For E2B we ran the combined continuation only, so the improvement could reflect the extra updates, examples or supervision. E2B also returned 61 more drafts and exposed clues in nine more cases. These results argue for testing both reference resolution and privacy on each change.

### Does the same word keep the right meaning?

On [this revision](https://github.com/HumanAssisted/anonymini/tree/500c41e2f51f219a3ad921e965d311c69631f3c6) the context loss helped the model distinguish siblings. It still failed most groups. In the last column, every returned quantity suffered an unwanted change. The other quantities were withheld. This failure prompted additional work on the rules for ordinary counts.

| Multilingual BERT | Raw groups / 192 | Exact / 432 | Groups / 192 | Visible clue / returned | Changed quantities / 36 |
|---|---:|---:|---:|---:|---:|
| Parent | 5 | 133 | 5 | 57 / 404 | 25 |
| Per paragraph | 25 | 224 | 25 | 40 / 418 | 31 |
| Per token | 22 | 218 | 22 | 37 / 414 | 28 |
| Per token and context | 32 | 230 | 33 | 36 / 424 | 32 |

Rule versions changed between these experiments. Compare systems within each table. The 144-conversation comparison took place before we developed the role, binding and dispute data.

### Can the model bind two different values?

[The binding study](https://github.com/HumanAssisted/anonymini/tree/dc214e8a744301262f14c469a1c6e1e32a9504a4) swaps the order and role of two values, giving four related paragraphs per group. A correct group needs all four. The 576 detector tests include 96 identity examples evaluated separately from the renderer. The other 480 examples comprise 120 groups. Each raw score compares every span to the requested boundaries and types.

| Model and continuation | Raw / 576 | Exact draft / 480 | Complete groups / 120 | Visible clue / returned | Ordinary focus changed / 288 |
|---|---:|---:|---:|---:|---:|
| Multilingual BERT · parent | 18 | 9 | 1 | 116 / 428 | 146 |
| Multilingual BERT · roles | 52 | 45 | 0 | 135 / 420 | 94 |
| Multilingual BERT · bindings | 65 | 57 | 1 | 73 / 461 | 192 |
| Multilingual BERT · bindings and context | 70 | 52 | 0 | 80 / 456 | 183 |
| Gemma 4 E2B-it · parent | 24 | 17 | 0 | 110 / 382 | 127 |
| Gemma 4 E2B-it · roles | 56 | 47 | 2 | 212 / 421 | 81 |
| Gemma 4 E2B-it · bindings | 102 | 83 | 1 | 91 / 458 | 180 |

[Rank-eight LoRA](anonymini/model.py) adapts six projections in the last three blocks. A bidirectional head predicts spans. A separate linker handles cross-turn references. Each continuation used 11,520 paragraphs and 1,440 updates, with one seed. The Gemma context arm remains pending. The Gemma rows are individual runs. The full matched comparison remains open. Do not infer a reliable advantage from a single seed. Gemma reached 185 exact paragraphs on the 207 default validation cases but passed just one complete binding group.

Google lists [Gemma 4 E2B](https://gemma.ai/models/gemma-4/model-card/) at 2.3B effective and 5.1B total parameters. It exceeds a 4B limit if the limit counts stored weights. The smallest published [Inkling base we found](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) stores 26.4B parameters. A single pass activates 3.4B. No Inkling score was measured here.

## What to do next

1. Coordinate [the proposed annotation mode](https://github.com/HumanAssisted/anonymini/issues/1) before changing the renderer. Keep the default replacement contract. The opt-in string `[MONEY_HUNDREDS| 875]` contains the original. Mark it as sensitive, refuse the whole view on failure, keep it out of logs and exports, and test escaping, offsets, repeated names and unresolved references. The default draft should be recoverable by removing the values. Keep all variants of a source in one split. A shared amount band cannot determine whether a cap was exceeded.
2. Recheck the [native runner](rust/src/lib.rs) and [embedding example](rust/examples/embedded.rs) before deployment. No GPU is required. A previous warm Gemma 3 270M test on macOS measured a 40.47 ms median in Rust and 50.41 ms in Python over 103 inputs repeated five times. All 515 outputs matched. Peak resident memory was 1,261 MiB for Rust and 2,218 MiB for Python. That result does not cover the latest changes, other backbones or Linux. Verify the new tokenizer and projection checks, regex behavior and output parity on macOS and Linux ARM64 and x86-64. A native implementation alone cannot establish security.
3. Use the [matched continuation plan](research/binding_training.py) and [dispute scorer](evaluation/dispute_scores.py) to compare the 177M parent and `roles_token`, `bindings_token`, `bindings_context`, `bindings_rate`, `bindings_focus` and `disputes_token`. Keep model inputs free of label hints. Verify the sample order, fit report, adapter hash and training budget. Inspect both sides of every failed group, including unchanged controls. Repeat promising results across seeds before spending more on larger models.
4. Freeze a new fictional test and scoring criteria before comparing to a frontier model again. Include ambiguous references across turns, losses of conditions and negation, rare combinations and ordinary quantities. Report missed clues, incorrect links, changes to ordinary wording, refusals and complete conversation success separately for every language.
5. Rebuild and verify the seven [local configurations](README.md#stage-hugging-face-drafts) and each adapter against the exact source revision before any release. Check source eligibility and redistribution rights separately. Keep the original responses from external models out of training and published packages. No collection, deployment or publication is authorized by these results.

### Checks at this checkpoint

The 198 focused Python tests passed across disputes, scoring, bindings, policy, roles, reviews, privacy, objects and dialogues. One role-alignment check needed the optional model dependencies and passed separately. These checks cover the reviewed examples and expected outputs. A new native build, full regression run, new fits on the dispute set and release qualification remain open.
