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
- config_name: roles
  data_files:
  - split: train
    path: roles/train.jsonl
  - split: validation
    path: roles/validation.jsonl
- config_name: bindings
  data_files:
  - split: train
    path: bindings/train.jsonl
  - split: validation
    path: bindings/validation.jsonl
- config_name: disputes
  data_files:
  - split: train
    path: disputes/train.jsonl
  - split: validation
    path: disputes/validation.jsonl
---

# Anonymini fictional paragraphs and conversations

**Release on hold.** Further testing, review of provider terms and redistribution rights, and explicit release approval are pending. Keep this draft local.

Local draft for training a small model to flag identifying spans in adult disputes. In edition `{{edition}}`, the default configuration contains {{train}} training paragraphs and {{validation}} validation paragraphs in English, Swedish and Spanish. Copyright 2026 HumanAssisted. The original synthetic dataset is licensed under the Apache License, Version 2.0. See `LICENSE` in this directory.

## Source and review

For the default configuration, the project authors used OpenAI Codex to write original templates, phrases, span boundaries and hard negatives. Codex supplied and reviewed the labels. No external teacher completions enter training. A deterministic generator fills the slots and adds individually authored narratives. A separate rule-based scanner supplies the first pass. No application connection, user text, private messages, identity documents, signing material, minors, protected evaluations, scraped text or hosted model output is needed to regenerate the training rows. Real place names and common names can coincide with people or events by chance. Example domains and phone numbers are fictional.

Codex reviewed all {{reviewed}} paragraphs in the two default splits, grouped by common wording with each set of substitutions visible. The recorded seed proposals differed from the final labels on {{disagreements}} paragraphs. Corrections were made in the source templates or the scanner before recording the accepted checksums. The same assistant wrote and reviewed the data. [Revised place proposals](https://github.com/HumanAssisted/anonymini/blob/{{code}}/research/sweden-rechecks.jsonl) preserve the original approvals alongside 78 verified revisions, including 14 location targets for Zaragoza. The verifier also checks later revisions for Granada and six Spanish exhibition descriptions. A separate [ledger for people and events](https://github.com/HumanAssisted/anonymini/blob/{{code}}/research/actor-rechecks.jsonl) preserves the original and later suggestions for 295 paragraphs, including 12 Spanish event titles, 66 names in requests or denials, 42 people in reports or receipts, 62 people in action-verb clauses and 54 lowercase person names. In 38 cases a supplier still needs the `ORG` label. These changes leave the fitted detector labels intact. A current scanner run can differ from a historic seed. No independent human approval is implied. The contrast set includes ordinary objects, names used in lower case, commands that resemble names, and trades, events and employers expressed as a single word. Paired readings use the same opening word for a person and an ordinary meaning. Both appear at the beginning of a paragraph and after an opening sentence. All four are grouped as one family. Other examples preserve damage or a disputed charge beside an unusual object. Earlier evaluation mistakes informed the choice of contrasts. A separate evaluation used Gemini 4 Neon XHigh. Its conversations and answers are excluded from these splits.

In the `fiction-v10` base split, 18 Spanish training paragraphs differ from the previous edition. An authored “el” after “a” or “de” now forms “al” or “del” outside the noun span. The validation text is unchanged.

The original split has a median of 16 whitespace-separated words per training paragraph. The expanded split has a median of 14 whitespace-separated words per paragraph, a 95th percentile of 26 and a maximum of 39. Additional variations reuse a smaller set of sentence families more often. These examples give limited evidence about long, richly identifying narratives.

Some editions include `fiction-supplement-v1`. Its 6,480 additional training paragraphs use 240 families in English, Swedish and Spanish. There are 720 ordinary controls and 11,616 marked spans. They include adult ages from 18 to 81, dates covering 2021 to 2024, durations in hours, days, weeks and months, fractional and whole percentages, and prices from units through millions. Of 288 distinct price pairs, 216 require separate numbers within a band and 72 differ in magnitude. The values test coverage. Some prices and combinations are deliberately uncommon. For these additional rows the generator verifies the expected replacements, unmarked wording and full policy result when given the correct spans. These are checks on the targets. A trained model must still find the correct spans. The validation split is held constant across editions. The seven external test corpora are excluded from this package.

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

Codex authored the examples. The `review` field records Gemini 4 Neon XHigh as `frontier` on 2,928 paragraphs and Codex as `codex` on 192. These are machine checks. The rule suggestions differed from the approved spans on 1,366 training and 116 validation paragraphs. The model responses used for review are excluded. Recurring templates, limited context, and related words across splits can make performance optimistic.

Select `datasets.load_dataset(path, "objects")` for a separate optional training set of 96 pairs (192 paragraphs), covering 32 object categories in three languages. Each `family` includes a distinctive item and an ordinary comparison. Codex reviewed every row. The scanner differed on 93. This set has no validation split. The default training counts and the four controlled privacy experiments exclude it.

## Same words in different contexts

Select `datasets.load_dataset(path, "roles")` for 2,400 training paragraphs in 1,056 groups and 432 validation paragraphs in 192 groups. Each group changes how one phrase is used. For example, “Brook took the shift when my colleague was sick.” calls for `[PERSON_1]`. “Brook is the sequence of letters for my parcel locker.” calls for `[ID_1]`. “Brook starts the second line of the poem.” keeps Brook. Other groups distinguish a pickup key from a sample word, a written age from a count, or a price from a lookup number.

Use `group` for all readings of the same phrase and `family` for related frames across languages. The 88 training families and 16 validation families use different focus phrases. `role` and `focus` are answer keys. Feed only `text` to the detector. The training set contains 768 ordinary uses, 768 lookup keys and 288 each of people, ages and prices. The validation set contains 144 ordinary uses, 144 lookup keys and 48 of each remaining role. All examples target gaps in the initial rule suggestions. Empty `seed_spans` therefore occur even in the 1,632 training and 288 validation rows that need a change.

Codex wrote and reviewed these examples. Each `frame_receipt` identifies the entry in `research/role-review.jsonl` covering four substitutions and their individual readings. The release check replays all 312 receipts and all 2,832 paragraph targets. Every lowercase lookup pair shares its preceding word, and at least three quarters per language and split have the same prefix. The [overlap checks](https://github.com/HumanAssisted/anonymini/blob/{{code}}/evaluation/role_overlap.py) compare the earlier sources with the reserved conversation inputs. The 12,906 training paragraphs share 26 distinct labeled phrases and 13 four-word fragments with those inputs. All five earlier sources are free of five-word matches with that set. This set is deliberately balanced around hard cases. It cannot estimate how often private information appears in real conversations. The separate `roles` configuration leaves earlier model fits and the default splits unchanged.

## Two values in one paragraph

Select `datasets.load_dataset(path, "bindings")` for 2,304 training and 576 validation paragraphs. The example “I wrote twenty-six for my age and twenty-four for the number of copies.” needs an age band for the first number and keeps the second. In another reading, the roles swap. Changing the order of the numbers gives two more readings. A complete `group` has all four. Keep them together when scoring. Copy counts, tree species, document languages and ordinary colors can be important controls.

The six topics distinguish age from quantity, a price from a reference number, a person's name from a pickup code, a surname from a tree, a pickup word from an ordinary word and a declared ethnicity from a language. The two `focuses` give original offsets, reason, type or `KEEP`, and the expected text at that position. `order` and `pair` track which roles moved. These annotations are only for training and checking scores. Model inputs contain just the paragraph. The 432 frame receipts bind all substitutions and readings. The [overlap checks](https://github.com/HumanAssisted/anonymini/blob/{{code}}/evaluation/binding_overlap.py) compare them with earlier inputs. Codex authored and checked the examples. They have no independent human review.

Of these rows, 1,920 training and 480 validation cases have `scope=pipeline`. The remaining 384 training and 96 validation cases have `scope=detector_only`. For that group, `target` describes the supervised detector labels. A label for ethnicity here does not authorize the runner to declare an ethnicity from a model guess. The policy can generalize to an origin or withhold the view. With perfect span proposals, 106 training and 32 validation rows return an origin. The other 278 training and 64 validation rows are withheld. The two `identity_outcomes` digests in `review.json` cover every row ID with its exact approved output or a refusal. These checks supplement the original detector labels. Report these cases separately. The examples were selected to have no initial rule matches, so this is a deliberately difficult test of context. It cannot estimate a population error rate. A later rule identifies the pickup word in eight English training paragraphs. The [review code](https://github.com/HumanAssisted/anonymini/blob/{{code}}/research/review.py) pins both suggestions to the original texts and targets. Use `ticket(row, live=True)` to see current suggestions. The validation set did not gain any rule matches.

## Context in disputes

Select `datasets.load_dataset(path, "disputes")` for 2,304 training paragraphs in 1,152 pairs and 576 validation paragraphs in 288 pairs. Each pair tests a decision in context. A past and corrected age both describe a person. A corrected order of chairs describes inventory. A concert piano technician's age and unusual job can identify the worker together. A training manual can mention that same trade without pointing to an individual. A suitcase decorated with a cascade of indigo shells becomes `[SUITCASE_1]`. A sticking suitcase wheel stays in the text because the damage explains the claim.

The eight topics cover ages and quantities, handovers, pickup words, amounts and identifiers, word senses, object features, linked clues and corrections. Group both `variant` values by `pair`. For uncertainty estimates group substitutions and all three languages by `family` (96 training families and 48 validation families). Each paragraph has one or two entries in `focuses`, including ordinary phrases marked `KEEP`. Feed only `text` to a detector. Compare the rendered draft with `target` and report failures separately for private and ordinary uses. All rows use `scope=pipeline`.

Codex authored the targets before consulting the rules, then checked both readings of each substitution. No independent human has reviewed the examples. The [432 receipts](https://github.com/HumanAssisted/anonymini/blob/{{code}}/research/dispute-review.jsonl) bind the rule suggestions, selected labels and exact rewrites. Run `python -m research.disputes --trace` to map each receipt to its language, topic, index, split and paragraph IDs. Use the language, topic and index to compare [edition 1](https://github.com/HumanAssisted/anonymini/blob/a47ccb14ace625fafcc01ca24f96b59ce30877b1/research/dispute-frames.jsonl), [edition 2](https://github.com/HumanAssisted/anonymini/blob/ac39c1a0354f8e5ae08ce2823a0a51867fb32b8a/research/dispute-frames.jsonl) and [edition 3](https://github.com/HumanAssisted/anonymini/blob/{{code}}/research/dispute-frames.jsonl). Edition 3 revises 123 of the 432 source frames, including all 54 combinations of age and occupation.

Edition `fiction-disputes-v3` covers all four adult age bands per language in both splits. Each of the 180 object pairs matches the determiner, head noun, connecting word and word count. Descriptions of ordinary damage and distinctive objects can both contain relative clauses. Each language includes possessives in validation. A private job and a general reference to it now share the same question or statement form and clue order. The same value can be an age and a quantity. In Spanish, “veintiún años” gives an age and “veintiún taburetes” counts stools.

The development set deliberately excludes conflicting rule proposals. Every suggested span must match an intended span exactly and the renderer must produce the intended text when given all correct spans. That excludes every false positive on an ordinary example. We revised wording or corrected the rules when these checks failed. A previous draft flagged 115 rows involving durations, damage descriptions and job boundaries. The intermediate rows were not retained as a separate evaluation set. These choices can make pipeline scores optimistic.

| Initial rule coverage | Train | Validation |
| --- | ---: | ---: |
| All intended spans | 287 | 50 |
| Some intended spans | 266 | 78 |
| No intended spans found | 1,295 | 328 |
| Ordinary paragraph left intact | 456 | 120 |

The [scorer](https://github.com/HumanAssisted/anonymini/blob/{{code}}/evaluation/dispute_scores.py) separates unassisted detector results, returned drafts, refusals, exposed clues and changed ordinary facts. Compare the 328 private validation paragraphs with no initial matches separately. Paired differences are counts. Each bootstrap draw resamples whole families within topic and ordinary count, so the number without rule matches can vary. The smallest stratum has just two families. Report independent tests separately.

The [overlap checks](https://github.com/HumanAssisted/anonymini/blob/{{code}}/evaluation/dispute_overlap.py) cover 6,295 reference turns including 538 from the earlier frontier comparison, 2,227 clues, and 255 additional turns from the reserved contrast test. No complete contrast probe, labeled phrase or four-word sequence from those 255 turns occurs in these paragraphs. The checks pin 88 shared single words counted by label, including ordinary function words. The public reference checks allow 9 common words in training and 4 in validation. Earlier training sets and this training split share 72 focused terms and 89 four-word sequences.

## Conversation references

Select `datasets.load_dataset(path, "coreference")` for a separate set of 144 training and 24 validation conversations. They contain 420 and 66 turns respectively, evenly divided across the three languages. The speakers alternate within a shared fictional view. Codex wrote and checked the templates, all substitutions and the rule drafts. The validation wording informed the rules, so a replay measures regression on known examples.

Each turn has `speaker`, `text`, `target` and selected `mentions`. Start and end count Unicode code points within that turn. A mention can be part of a word, such as a pronoun attached to a Spanish verb. An action of `replace` uses the one label in `referents`. An action of `preserve` keeps the original words. Its referent list records the earlier label or several plausible labels when identity is unresolved. These 42 ambiguous mentions teach preservation of uncertainty. The annotations cover selected chains, so an unmarked pronoun conveys no negative label. Never join IDs across conversations. The default span detectors train on individual paragraphs. The conversation configuration measures behavior across turns.

## Paragraph fields

Each line is a JSON object. `text` is one fictional paragraph. `target` is its controlled rewrite. In the default configuration, `spans` are the fitted detector labels and `render_spans` are the reviewed actions. Each `replacements` entry aligns with one `render_spans` entry in source order. Six examples add an exhibition to the marked object so the identifying event also disappears. The other paragraph configurations use `spans` for both purposes. A replacement may retain a possessive. Reconstruct the target by copying the unmarked slices and applying each replacement once. In each paragraph configuration, `seed_spans` show the first pass before review. Offsets are half-open Unicode code point ranges in the original string. `language` is the declared language. `source` names the generator edition. `id` and `family` are reproducible identifiers for synthetic review and split tests only. `review` records the review level. The trainer receives the source paragraph and span labels only.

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

The [generator and review records](https://github.com/HumanAssisted/anonymini/tree/{{code}}/research) pin the exact content of every reviewed example. Verify `SHA256SUMS` before reading. The inventory includes `review.json` with the hashes of the original decisions and subsequent changes. A paired model draft includes `dataset.json` to identify that inventory, the review record and the default training and validation rows. Additional configurations are separate experiments. With the expanded draft, run `python -m research.verify --dataset /path/to/dataset` using Python 3.11 from the exact packaging commit. The verifier regenerates all seven configurations and compares their bytes. A clean Git checkout supplies the revision for source links. In a source archive, pass `--code-revision` with the trusted 40-character commit ID. Check it independently against `code_revision` in the companion model's `evaluation.json`. With `--adapter`, `--size` and `--expected-sha256`, the verifier also checks the model’s `dataset.json` and the loaded manifest’s training and validation digests, both original review digests and the supplemental training review and source files. Use local copies of both directories with ordinary files. Symbolic links in a Hub cache snapshot fail verification. The check uses files from the specified revision and does not fetch any code. A local example using the standard library follows. For a local Hugging Face Datasets read, use a fresh temporary cache for every revision and compare each row to the verified JSONL. A reused cache can supply earlier rows with identical counts. The [offline example](https://github.com/HumanAssisted/anonymini/tree/{{code}}#stage-hugging-face-drafts) reads all thirteen data files.

```python
from pathlib import Path
import json

with Path("data/train.jsonl").open(encoding="utf-8") as raw:
    example = json.loads(next(raw))
for span, replacement in zip(example["render_spans"], example["replacements"], strict=True):
    print(span["kind"], example["text"][span["start"]:span["end"]], replacement)
print(example["target"])
```

## Limits

The generator uses separate templates and case-folded entity values for validation. Repeated wording, limited vocabulary, unnatural combinations and template imbalance make these splits optimistic. Some generated sentences have awkward grammar. Controls deliberately include uncommon sentence openings. The same word may appear in multiple training contexts. The examples cannot establish privacy, cultural coverage, eligibility or suitability for real records. Inspect failures by language, probe recognition and linkability, and keep uncertain cases out of downstream data.
