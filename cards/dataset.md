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
---

# Anonymini fictional paragraphs and conversations

Local draft for training a small model to flag identifying spans in adult disputes. Edition `{{edition}}` contains {{train}} training paragraphs and {{validation}} validation paragraphs in English, Swedish and Spanish. Copyright 2026 HumanAssisted. The original synthetic dataset is licensed under the Apache License, Version 2.0. See `LICENSE` in this directory.

## Source and review

The project authors used OpenAI Codex to write original templates, phrases, span boundaries and hard negatives. Codex supplied and reviewed the labels. No external teacher completions enter training. A deterministic generator fills the slots and adds individually authored narratives. A separate rule-based scanner supplies the first pass. No application connection, user text, private messages, identity documents, signing material, minors, protected evaluations, scraped text or hosted model output is needed to regenerate the training rows. Real place names and common names can coincide with people or events by chance. Example domains and phone numbers are fictional.

Codex reviewed all {{reviewed}} paragraphs in the two splits, grouped by common wording with each set of substitutions visible. The scanner differed from the final labels on {{disagreements}} paragraphs. Corrections were made in the source templates or the scanner before recording the accepted checksums. The same assistant wrote and reviewed the data. No independent human approval is implied. The contrast set includes ordinary objects, names used in lower case, commands that resemble names, and trades, events and employers expressed as a single word. Paired readings use the same opening word for a person and an ordinary meaning. Both appear at the beginning of a paragraph and after an opening sentence. All four are grouped as one family. Other examples preserve damage or a disputed charge beside an unusual object. Earlier evaluation mistakes informed the choice of contrasts. A separate evaluation used Gemini Neon XHigh. Its conversations and answers are excluded from these splits.

## Conversation references

Select `datasets.load_dataset(path, "coreference")` for a separate set of 144 training and 24 validation conversations. They contain 420 and 66 turns respectively, evenly divided across the three languages. The speakers alternate within a shared fictional view. Codex wrote and checked the templates, all substitutions and the rule drafts. The validation wording informed the rules, so a replay measures regression on known examples.

Each turn has `speaker`, `text`, `target` and selected `mentions`. Start and end count Unicode code points within that turn. A mention can be part of a word, such as a pronoun attached to a Spanish verb. An action of `replace` uses the one label in `referents`. An action of `preserve` keeps the original words. Its referent list records the earlier label or several plausible labels when identity is unresolved. These 42 ambiguous mentions teach preservation of uncertainty. The annotations cover selected chains, so an unmarked pronoun conveys no negative label. Never join IDs across conversations. The current Gemma span detector consumes only the paragraph configuration.

## Paragraph fields

Each line is a JSON object. `text` is one fictional paragraph. `target` is its controlled rewrite. Each entry of `replacements` aligns with one original span, in order. A replacement may retain a possessive. Reconstruct the target by copying the unmarked slices and applying each replacement once. `spans` are the authored labels used by the trainer and `seed_spans` are the noisier first pass. Offsets are half-open Unicode code point ranges in the original string. `language` is the declared language. `source` names the generator edition. `id` and `family` are reproducible identifiers for synthetic review and split tests only. `review` records the review level. Training consumes just the source text and the authored span labels.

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
