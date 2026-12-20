# Changelog

## 2026-12-19

### 0.1.0 research preview

- Added a local Gemma 3 270M adapter recipe, a deterministic span scanner and a JSON command for fictional adult conversations. The renderer gives each conversation fresh speaker labels, generalizes combinations of identifying details and can withhold an entire view.
- Added 6,162 training paragraphs and 207 validation paragraphs in English, Swedish and Spanish. The generator provides deterministic first passes, paragraph review records, 120 pairs of ambiguous words and checks for overlap.
- Added 342 fictional conversations across development and five independent tests. The reports compare masking, rules, Gemma and a recorded reference on privacy, wording, actor consistency, abstention and cohort risks.
- Preserved the [first transfer results](https://github.com/HumanAssisted/anonymini/blob/828b38eb71070031173af1f65ce614b76cc48073/evaluation/results.json). The 6,162-paragraph fit passed 60 of 72 eligible cases, up from 44 with the prior fit. Two returned drafts retained clues and four disclosure requests passed the screen.
- Revised deterministic checks for disclosure, future ages, birth records, incomplete descriptions, named streets and trades. Separated account numbers from balances and deadlines. The [same-weight replay](evaluation/results.json) passed 62 of 72 eligible cases and withheld 18 of 18 known privacy overrides. Other suites still show privacy and meaning failures.
- Added separate local Hugging Face packages, checksums, cards and verification of staged data and weights. Independent human review and release approval remain pending. No model weights, live route or automatic publication are included in Git.
