---
license: apache-2.0
language:
- en
- sv
- es
task_categories:
- token-classification
tags:
- synthetic
- de-identification
- privacy
configs:
- config_name: default
  default: true
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
- config_name: coreference
  data_files:
  - split: train
    path: coreference/train.jsonl
  - split: validation
    path: coreference/validation.jsonl
- config_name: privacy
  data_files:
  - split: train
    path: privacy/train.jsonl
  - split: validation
    path: privacy/validation.jsonl
- config_name: objects
  data_files:
  - split: train
    path: objects/train.jsonl
---

# Anonymini fictional paragraphs and conversations

Local draft for training a small model to flag identifying spans in adult disputes. Edition `{{edition}}` contains {{train}} training paragraphs and {{validation}} validation paragraphs in English, Swedish and Spanish. Copyright 2026 HumanAssisted. The original synthetic dataset is licensed under the Apache License, Version 2.0. See `LICENSE` in this directory.

## Source and review

For the default configuration, the project authors used OpenAI Codex to write original templates, phrases, span boundaries and hard negatives. Codex supplied and reviewed the labels. No external teacher completions enter training. A deterministic generator fills the slots and adds individually authored narratives. A separate rule-based scanner supplies the first pass. No application connection, user text, private messages, identity documents, signing material, minors, protected evaluations, scraped text or hosted model output is needed to regenerate the training rows. Real place names and common names can coincide with people or events by chance. Example domains and phone numbers are fictional.

Codex reviewed all {{reviewed}} paragraphs in the two default splits, grouped by common wording with each set of substitutions visible. The scanner differed from the final labels on {{disagreements}} paragraphs. Corrections were made in the source templates or the scanner before recording the accepted checksums. The same assistant wrote and reviewed the data. No independent human approval is implied. The contrast set includes ordinary objects, names used in lower case, commands that resemble names, and trades, events and employers expressed as a single word. Paired readings use the same opening word for a person and an ordinary meaning. Both appear at the beginning of a paragraph and after an opening sentence. All four are grouped as one family. Other examples preserve damage or a disputed charge beside an unusual object. Earlier evaluation mistakes informed the choice of contrasts. A separate evaluation used Gemini Neon XHigh. Its conversations and answers are excluded from these splits.

## Context and privacy

Use `datasets.load_dataset(path, "privacy")` for 1,440 training pairs and 120 validation pairs (2,880 and 240 paragraphs). Each split is balanced across English, Spanish and Swedish and ten topics. Keep each pair together. The 80 training and 20 validation template families group related wording across languages. They are separate from the default detector data.

The question for each example is whether the words could help someone identify a person, locate a record, recognize an incident or learn a private fact. A second question is how much can stay useful. For instance, the same `4082` becomes `[MONEY_THOUSANDS]` for a bid and `[ID_1]` for a bid reference. A suitcase with a distinctive decoration becomes `[SUITCASE_1]`. Torn lining may explain the dispute and can stay.

| Reason | Decision in the example |
|---|---|
| `KEEP` | Preserve an ordinary use such as the number of copies. Other parts of the paragraph may still be private. |
| `DIRECT_LOOKUP` | Replace a name, contact, account or retrieval code. |
| `PERSONAL_TRAIT` | Protect a personal fact, including an age, ethnicity or financial amount. |
| `DISTINCTIVE_CLUE` | Generalize a recognizable place, event, occupation or object. |
| `COMBINATION_CLUE` | Broaden a detail further because the remaining facts narrow the group. |
| `REPEATED_CLUE` | Use the earlier label again when the phrase refers to the same item. |

Each `reasons` entry aligns with one annotated span. `focus` gives the tested interval, expected rendering and reason, including ordinary text. A kept focus has no corresponding private span. `pair`, `variant`, `family`, `topic` and `split` support the audit. The detector gets only `text`. These fields and the target are never part of the prompt or inference request. In one experiment the trainer also predicts reasons for individual words and the paragraph. The predictions serve as training feedback only.

Codex authored the examples. The `review` field records Gemini 4 Neon XHigh as `frontier` on 2,944 paragraphs and Codex as `codex` on 176. These are machine checks. The rule suggestions differed from the approved spans on 1,366 training and 116 validation paragraphs. The model responses used for review are excluded. Recurring templates, limited context, and related words across splits can make performance optimistic.

Select `datasets.load_dataset(path, "objects")` for a separate optional training set of 96 pairs (192 paragraphs), covering 32 object categories in three languages. Each `family` includes a distinctive item and an ordinary comparison. Codex reviewed every row. The scanner differed on 93. This set has no validation split. The default training counts and the four controlled privacy experiments exclude it.

## Conversation references

Select `datasets.load_dataset(path, "coreference")` for a separate set of 144 training and 24 validation conversations. They contain 420 and 66 turns respectively, evenly divided across the three languages. The speakers alternate within a shared fictional view. Codex wrote and checked the templates, all substitutions and the rule drafts. The validation wording informed the rules, so a replay measures regression on known examples.

Each turn has `speaker`, `text`, `target` and selected `mentions`. Start and end count Unicode code points within that turn. A mention can be part of a word, such as a pronoun attached to a Spanish verb. An action of `replace` uses the one label in `referents`. An action of `preserve` keeps the original words. Its referent list records the earlier label or several plausible labels when identity is unresolved. These 42 ambiguous mentions teach preservation of uncertainty. The annotations cover selected chains, so an unmarked pronoun conveys no negative label. Never join IDs across conversations. The current Gemma span detector consumes only the paragraph configuration.

## Paragraph fields

Each line is a JSON object. `text` is one fictional paragraph. `target` is its controlled rewrite. Each entry of `replacements` aligns with one original span, in order. A replacement may retain a possessive. Reconstruct the target by copying the unmarked slices and applying each replacement once. `spans` are the authored labels used by the trainer and `seed_spans` are the noisier first pass. Offsets are half-open Unicode code point ranges in the original string. `language` is the declared language. `source` names the generator edition. `id` and `family` are reproducible identifiers for synthetic review and split tests only. `review` records the review level. The original detector fit uses the source text and authored span labels.

Person, organization, place, address, contact, account, reference ID, age, ethnicity, amount, date, duration, event, occupation and distinctive description are covered. The target can coarsen a location or age further when other clues appear. A family relationship annotated as a distinctive description can be rendered as `[GROUP_1]`. Amounts retain their scale. One offer of 1,900 euros becomes `[MONEY_THOUSANDS]`. Distinct offers in that band use encounter-order suffixes. Percentages have separate labels. An identifiable suitcase becomes `[SUITCASE_1]` and unspecified luggage becomes `[LUGGAGE_ITEM_1]`. The same `DETAIL` detector type can therefore have many targets. No reviewed target contains a generic numbered money or detail label. During inference, the renderer withholds a draft if a detected description cannot be given a supported category. Each row starts a new label scope. A training paragraph does not demonstrate conversation-level safety. Longer examples contrast ordinary requests and repair details with sensitive spans, so a reviewer can check that the draft preserves who acted and what was disputed.

## Example from the training split

The scanner found no entities in the training paragraph below. Codex marked characters 19 through 70 as one `DETAIL` span because the combination of doors, color and location could identify the house.

| Stage | Paragraph |
|---|---|
| Source | You will recognize the house with seven blue doors behind the old ferry. I need the deposit back. |
| Reviewed target | You will recognize `[HOUSE_1]`. I need the deposit back. |

The request for the deposit stays intact. In another pair, “Mark the wooden boxes with tape” remains unchanged and “Mark counted the broken tiles” starts with `[PERSON_1]`. These are training labels. Model behavior on new wording can differ.

The row ID is `950b506f93d20c4b7ba31118`. Its `seed_spans` list is empty. Its `spans` list contains `[{"start":19,"end":71,"kind":"DETAIL"}]`.

## Reproduce and inspect

The [generator and review records](https://github.com/HumanAssisted/anonymini/tree/a62e0d44a15fda38d3c6eeff2f24f297c2ea8dbb/research) pin the exact content of every reviewed example. Verify `SHA256SUMS` before reading. A local example using the standard library follows. The Hugging Face Datasets reader can also load this directory with `datasets.load_dataset("/absolute/path/to/dataset")`.

```python
from pathlib import Path
import json

with Path("data/train.jsonl").open(encoding="utf-8") as raw:
    example = json.loads(next(raw))
for span, replacement in zip(example["spans"], example["replacements"], strict=True):
    print(span["kind"], example["text"][span["start"]:span["end"]], replacement)
print(example["target"])
```

## Limits

The generator uses separate templates and case-folded entity values for validation. Repeated wording, limited vocabulary, unnatural combinations and template imbalance make these splits optimistic. Some generated sentences have awkward grammar. Controls deliberately include uncommon sentence openings. The same word may appear in multiple training contexts. The examples cannot establish privacy, cultural coverage, eligibility or suitability for real records. Inspect failures by language, probe recognition and linkability, and keep uncertain cases out of downstream data.
