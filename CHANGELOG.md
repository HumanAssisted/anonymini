# Changelog

## 2026-12-22

- Record the [research handoff](HANDOFF.md) with a second comparison against Gemini 4 Neon XHigh, matched training experiments, remaining errors and next steps.
- Expand the reviewed fictional examples to 22,986 training and 2,031 validation paragraphs plus 168 conversations. Add dispute pairs, link each review to its examples and check for overlap with earlier validation and evaluation inputs.
- Add a CPU library and command line for Rust, including a [host example](rust/examples/embedded.rs). Support Gemma 3 270M and experimental multilingual BERT and Gemma 4 E2B-it adapters. Extend policy and reference checks across English, Swedish and Spanish.
- Keep the seven Hugging Face configurations and adapters in draft.
- Add Python `--output-mode annotate` and `draft(..., output_mode="annotate")` ([issue #1](https://github.com/HumanAssisted/anonymini/issues/1)) for local inspection of fictional originals alongside their labels. The `annotated` response flags sensitive text even on unedited turns. `decode_annotated_text` recovers each original turn and its checked replacement. The default `replace` mode and whole-view refusal rules stay unchanged.

## 2026-12-20

- Adopt Apache 2.0 for the original source and fictional training data. Preserve separate terms for upstream models, evaluation material and older releases.


### 0.2.0 research preview

- Retain amount and percentage bands, distinguish competing offers and resolve short references to people and everyday objects. Suppress brand names and recognizable physical details.
- Add 264 reviewed paragraphs and per-span replacement targets. Refit the Gemma 3 270M adapter on 6,426 training paragraphs with 207 for validation.
- Add a separate coreference configuration with 144 training and 24 validation conversations. The 42 ambiguous mentions keep multiple possible referents.
- Check 72 known utility examples and 36 fresh conversations. On first use the combined pipeline matched 34 of the 36 fresh targets, including the correct label sequence in 17 of 18 reference cases. A prior suite still flags a word shared by a firm name and an ordinary description.
- After reviewing the first results, add distinct city and district labels for competing places and improve links across ownership changes, exterior markings and movement verbs. On the intermediate replay, both adapters passed 61/72 eligible cases on the older transfer suite. The current adapter matched all 36 known checks after the rule changes. The first scores remain in [the frozen report](https://github.com/HumanAssisted/anonymini/blob/0b3434f6988ece894015e7d6032273024eafde87/evaluation/results.json).
- Keep ordinary complaints and damage visible, add categories for products, property, materials and roles, and withhold descriptions with no defensible category. The renderer no longer returns generic numbered detail or money labels. With these final rules the new adapter passed 61/72 eligible transfer cases, compared with 58/72 for the previous adapter. The new system reproduced 197/207 validation targets.

## 2026-12-19

### 0.1.0 research preview

- Added a local Gemma 3 270M adapter recipe, a deterministic span scanner and a JSON command for fictional adult conversations. The renderer gives each conversation fresh speaker labels, generalizes combinations of identifying details and can withhold an entire view.
- Added 6,162 training paragraphs and 207 validation paragraphs in English, Swedish and Spanish. The generator provides deterministic first passes, paragraph review records, 120 pairs of ambiguous words and checks for overlap.
- Added 342 fictional conversations across development and five independent tests. The reports compare masking, rules, Gemma and a recorded reference on privacy, wording, actor consistency, abstention and cohort risks.
- Preserved the [first transfer results](https://github.com/HumanAssisted/anonymini/blob/828b38eb71070031173af1f65ce614b76cc48073/evaluation/results.json). The 6,162-paragraph fit passed 60 of 72 eligible cases, up from 44 with the prior fit. Two returned drafts retained clues and four disclosure requests passed the screen.
- Revised deterministic checks for disclosure, future ages, birth records, incomplete descriptions, named streets and trades. Separated account numbers from balances and deadlines. The [same-weight replay](https://github.com/HumanAssisted/anonymini/blob/41ace906a599202c4c9044f71209431163c7659a/evaluation/results.json) passed 62 of 72 eligible cases and withheld 18 of 18 known privacy overrides. Other suites still show privacy and meaning failures.
- Added separate local Hugging Face packages, checksums, cards and verification of staged data and weights. Independent human review and release approval remain pending. No model weights, live route or automatic publication are included in Git.
