# anonymini

Anonymini combines a fine-tuned span detector with local rules to find identifying details. The Rust CPU library runs the 177M multilingual BERT encoder, Gemma 3 270M and the text component of Gemma 4 E2B-it on Linux and macOS. Our [Python experiments](HANDOFF.md#what-helped-in-development) also compare Gemma 3 1B and Qwen3.5-2B-Base. The renderer keeps the ordinary noun, coarsens the amount and carries a reference across turns when the text supports it. The program copies unmarked text verbatim. By default it returns a draft for review or withholds the entire conversation.

**For fictional conversations only.** On the [144-conversation comparison](HANDOFF.md#how-close-is-the-local-model-to-gemini), the selected multilingual BERT system passed 118 and Gemini 4 Neon XHigh passed 139. The local system exposed two listed clues and returned five views that required refusal. Keep drafts under the same access controls as the originals. No result authorizes training or release.

| Fictional input | Draft excerpt |
|---|---|
| [Mira Lind proposed a meeting in Stockholm.](examples/city.json) | `[PERSON_1]` proposed a meeting in **a larger city in Sweden**. |
| [I could meet in Södermalm if we keep the rent unchanged.](examples/district.json) | I could meet in **a district in Stockholm** if we keep the rent unchanged. |
| [I can return the blue suitcase with a brass telescope in its handle if you pay for shipping.](examples/description.json) | I can return `[SUITCASE_1]` if you pay for shipping. |
| [I am 38 and Kurdish. I could pay £1,200 if the invoice is corrected.](examples/billing.json) | I am `[ADULT]` and `[ETHNICITY_1]`. I could pay `[MONEY_THOUSANDS]` if the invoice is corrected. |

[Three turns](examples/reference.json) show how the same item and offer can reappear under different wording.

| Speaker | Original | Draft |
|---|---|---|
| A | I left my green suitcase with a brass compass in its handle. I could pay £1,250 for repairs, not £1,850. | I left my `[SUITCASE_1]`. I could pay `[MONEY_THOUSANDS_1]` for repairs, not `[MONEY_THOUSANDS_2]`. |
| B | Your bag is here. I can accept 1250 if you collect it. | Your `[SUITCASE_1]` is here. I can accept `[MONEY_THOUSANDS_1]` if you collect it. |
| A | I will collect the one with the compass. I haven't agreed to the work. | I will collect `[SUITCASE_1]`. I haven't agreed to the work. |

In the [ambiguous version](examples/ambiguity.json), both suitcases are plausible. “I saw the suitcase” stays unchanged. The later reference “the red one” matches only `[SUITCASE_2]`. Compare [Swedish](examples/reference-sv.json) and [Spanish](examples/reference-es.json).

In the [combined example](examples/compound.json), an age, an unusual job, a city and a neighborhood occur together. The renderer uses **a city** and **an urban district** to keep Stockholm out of both turns.

[Research handoff](HANDOFF.md) · [Current sample counts](HANDOFF.md#data-available-at-the-pause) · [Original results](#amounts-and-references) · [Earlier independent tests](#independent-comparison-on-new-wording) · [Training data](#generate-and-review-training-data) · [Local Hugging Face packages](#stage-hugging-face-drafts)

## Try it locally

From the checkout with Python 3.11, try the rules without installing dependencies. They offer an incomplete first pass for review.

```sh
python3 -m anonymini --rules < examples/city.json
python3 -m anonymini --rules < examples/district.json
python3 -m anonymini --rules < examples/compound.json
python3 -m anonymini --rules < examples/billing.json
python3 -m anonymini --rules < examples/reference.json
python3 -m anonymini --rules < examples/ambiguity.json
```

### Install and fit the learned detector

```sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install --torch-backend cpu -e '.[model]'
```

The base is [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m) at revision `9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1`. Obtain access under [Google’s terms](https://gemma.ai/resources/terms/). If the snapshot isn't cached, sign in to Hugging Face and fetch it once.

```sh
hf download google/gemma-3-270m --revision 9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1 \
  model.safetensors config.json tokenizer.json tokenizer_config.json \
  tokenizer.model added_tokens.json special_tokens_map.json generation_config.json
```

Use `ANONYMINI_BASE` for another local path to the same snapshot. The loader checks file hashes, loading diagnostics, versions, label order and tensors. It uses local safetensors and disables remote code. Missing or incompatible weights stop inference. No weights are in Git.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 19 python -m research.train --epochs 4 --threads 1 --require-all \
  --decisions research/train-review.jsonl --output artifacts/experiment-1
python -m anonymini --adapter artifacts/experiment-1 < examples/city.json
python -m anonymini --adapter artifacts/experiment-1 < examples/description.json
python -m anonymini --adapter artifacts/experiment-1 < examples/reference.json
```

The recorded fit used one low-priority CPU thread, took 363 seconds and reported a 2,214 MiB peak resident set. Training uses no GPU. Each fit needs a new directory. The trainer checks for at least 12 GiB free space and at most 4 GiB peak memory. Either limit can be crossed between checks.

The recipe uses seed 1729, batches of eight, AdamW, initial learning rates of 0.0003 for LoRA and 0.002 for the classifier, cosine decay and gradient clipping at norm 1. Ordinary tokens have weight 0.45, other labels 1. CPU and library builds can affect numerical results.

<details>
<summary>Reuse a verified detector across separate fictional views</summary>

Use a trusted, independently obtained digest with `--expected-sha256` or `load`. This example uses the staged copy of the recorded adapter. A new fit can have a different digest. A rejected view or mismatched digest raises `Reject`. Never retry a rejected view through a weaker method.

```python
from pathlib import Path
from anonymini.model import load
from anonymini.pipeline import draft
from anonymini.schema import parse, strict_json

model = load(
    "artifacts/huggingface-v2/model",
    expected_sha256="43dd5361639c5868c1d90a938cb4b9421a2c21836e045944738d41c07660d2e9",
)
for name in ("city", "district", "description"):
    source = Path(f"examples/{name}.json").read_bytes()
    result = draft(parse(strict_json(source)), model)
    print(result["turns"][0]["text"])
```

</details>

## Input and output

Send one UTF-8 JSON object on standard input. The caller must supply a single authorized view, one paragraph per turn, in original order.

```json
{"language":"en","view":"shared","turns":[{"speaker":"A","text":"I could pay $875, but not $975."},{"speaker":"B","text":"I accept $875 if you wait."}]}
```

A successful response gets fresh speaker labels for each call.

```json
{"status":"review","turns":[{"speaker":"Speaker 45a0cf72a528f6cf8aed2172","text":"I could pay [MONEY_HUNDREDS_1], but not [MONEY_HUNDREDS_2]."},{"speaker":"Speaker 9b01a782100f3ad2967cb6fd","text":"I accept [MONEY_HUNDREDS_1] if you wait."}]}
```

- **Scope.** One or two speakers labeled A or B. Private views have one speaker. Never combine private views. English (`en`), Swedish (`sv`) and Spanish (`es`) are caller-declared and experimental.
- **Limits.** Up to 32 KiB, 32 turns and 1,600 code points per turn. The learned detector also limits each turn to 256 model tokens and 256 word or punctuation units. No silent truncation.
- **Review.** By default, exit 0 returns only the draft and new speaker labels. Local placeholders follow encounter order. Names can still be confused, especially shared surnames and Swedish possessives.
- **Abstention.** Exit 2 gives a reason such as `{"status":"abstain","reason":"ambiguous"}` without a partial draft or identity map. Checks cover malformed input, metadata, hidden controls, unsupported scripts, spelled-out contacts, privacy overrides, suspected minors, explicit birth dates, secrets and identity documents. Independent eligibility checks are still necessary.
- **Generalization.** Age bands are 18–29, 30–49, 50–69 and 70+. Combined attributes can reduce the age to `[ADULT]`. Multiple unambiguous dates are ranked chronologically with `[DATE_ORDER_1]` and so on. A single date can retain a broad time period. Ambiguous dates can lose ordering. Durations retain their unit. Unmapped places may receive a generic numbered label.

### Inspect inline originals locally (Python only)

**Annotation contains original sensitive text.** Use only fictional adult examples in an authorized local environment. Keep stdout, decoded originals and annotations out of logs, anonymized exports, external requests and the HAI typed channel.

```sh
printf '%s\n' '{"language":"en","view":"private","turns":[{"speaker":"A","text":"I paid 875."}]}' |
  python3 -m anonymini --rules --output-mode annotate
```

```json
{"status":"annotated","output_mode":"annotate","contains_original_text":true,"turns":[{"speaker":"Speaker 45a0cf72a528f6cf8aed2172","text":"I paid [MONEY_HUNDREDS| 875]."}]}
```

The default `--output-mode replace` returns `I paid [MONEY_HUNDREDS].` in the usual `review` envelope. Both modes work with `--rules` or `--adapter` and accept JSON or single-speaker `--text` input. Both exit 0 on success. A missing or unknown mode value, a repeated `--output-mode` flag or a withheld view exits 2 with only an abstention. The Python API raises `Reject` on refusal. The Rust runner continues to produce replacement drafts only.

Check the full envelope before using any turn. An annotation always has `status="annotated"` and `contains_original_text=true`, even when no edits were needed. An unmarked turn alone carries no indication of its origin.

```python
from anonymini.annotation import decode_annotated_text
from anonymini.pipeline import draft
from anonymini.schema import parse

payload = {
    "language": "en",
    "view": "shared",
    "turns": [
        {"speaker": "A", "text": "Mira Lind called Elena Roman."},
        {"speaker": "B", "text": "Elena called Mira back."},
    ],
}
view = parse(payload)
result = draft(view, output_mode="annotate")
first, second = [turn["text"] for turn in result["turns"]]
assert first == "[PERSON_1| Mira Lind] called [PERSON_2| Elena Roman]."
assert second == "[PERSON_2| Elena] called [PERSON_1| Mira] back."
original, replacement = decode_annotated_text(second)
assert original == "Elena called Mira back."
assert replacement == "[PERSON_2] called [PERSON_1] back."
```

The detector and reference resolver run once. After the **whole** replacement draft passes its checks, each final edit becomes `[SYMBOL| original]` with one separator space. An edit that produces prose or multiple tokens uses `[=replacement| original]`, for example `[=a larger city in Sweden| Stockholm]`. Each span uses zero-based Unicode code points in the untouched turn with an exclusive end. No offsets or identity map are exported.

Inside either field, escape only `\`, `|`, `[` and `]` with a backslash. Fields must be nonempty with no leading or trailing whitespace. Unmarked text stays verbatim, including backslashes and pipes. Input screening still refuses square brackets. The decoder recovers each turn’s original wording and checked replacement or raises `Reject("annotation")` for malformed syntax. It cannot establish eligibility or validate untrusted drafts.

Keep one authorized conversation together. Names follow first clear mention across turns, independently of speaker labels. A shared name can force abstention. Leave unresolved pronouns as written. A new request or a different view starts fresh. Swapping a $501 limit and $502 spend produces the same pair of replacement labels. Withhold any arithmetic verdict based only on those labels.

Annotations are unreviewed predictions. This mode adds no storage, training input or transfer permission. Any future training intake would need separate retention and training authorization, a detector version, source lineage, usage restrictions and review state. Keep all variants of one source in the same split. Review and correct missed spans, false positives and links before use. Public availability alone grants no permission.

### What each label retains

- **Amounts.** A single £2,700 becomes `[MONEY_THOUSANDS]`. The bands are zero, below one, units, tens and successive powers of ten up to a single band for a billion or more. Percentages use `PERCENT_` bands. Signs survive. Equal values in compatible units can match across punctuation, words and omitted currency. Distinct offers in one band get local suffixes in mention order. The suffix conveys no ranking. No currency conversion is performed. Some scales, separators, compound numbers and currency combinations remain ambiguous and can lead to abstention or an incorrect band.
- **Objects.** A suitcase with a custom clasp can become `[SUITCASE_1]`, unspecified luggage `[LUGGAGE_ITEM_1]`, and a rare instrument `[MUSICAL_INSTRUMENT_1]`. The renderer chooses from a closed list of common nouns. Ordinary damage can stay visible. A product modifier can receive `[PRODUCT_NAME_1]` while the damage and ordinary noun stay visible. If no supported class fits a detected description the program withholds the entire draft with `unsupported_detail`. It never turns an unknown brand into a guessed object type.
- **Places.** A single mapped city can retain the country, a district its parent city. Other clues can suppress the parent. Two distinct cities or districts in a view use `[CITY_1]`, `[CITY_2]` or `[DISTRICT_1]`, `[DISTRICT_2]` to preserve the distinction. Only a small gazetteer and a few city aliases are supported.
- **References.** Names, some short forms, speaker-relative ownership, brands and distinguishing features can link to earlier mentions within one authorized view. Pronouns normally stay as written. An unresolved ordinary reference can stay ambiguous. A conflicting name or a distinguishing feature that cannot be linked safely can withhold the view. These rules can miss links or infer the wrong one. Never link placeholders across requests.

### How it works

1. A scanner screens the entire view for exclusions and labels direct identifiers, financial values, ages, known places and selected phrases.
2. The tagger combines layer 10 and final Gemma representations with a projection and a bidirectional GRU. Rank-8 LoRA adapts query and value projections in layers 15–17. Beginning, inside and outside labels mark word spans. Code point offsets preserve punctuation even when a tokenizer piece joins a currency symbol and a period. The model cannot write replacement prose.
3. A deterministic renderer resolves aliases, coarsens combinations across turns and checks for conflicting spans or lost meaning. A neural guess can extend a match or refine an ambiguous category. It cannot cancel a rule match. A neural guess alone cannot assert an ethnicity. Explicit self-descriptions and some origin adjectives have separate handling. A separate check inspects speaker labels and remaining identifiers.

The base contains 268,098,176 parameters. The 421,791 trained parameters fit in a 1.61 MiB adapter. The adapter requires the separately cached base and the matching runtime. On a local Apple silicon Mac the recorded adapter used one CPU thread and returned 67 eligible drafts in the 90-case transfer suite. Median latency on those returns was 38.0 ms and the inclusive 95th percentile was 48.1 ms. Peak resident memory was 2,217 MiB. This single-pass timing excludes loading, JSON parsing and refusals.

<details>
<summary>HAI preparation boundary and rollback</summary>

The free-text `review` response cannot enter the typed preparation channel. `anonymini.hai.typed_candidate` checks the shape of one English request and an independently produced response. It preserves the already-local A/B order for up to 12 turns. It accepts closed lists of acts, subjects and time ranges, and at most one age, region or amount band per view. Other candidates yield `{"reject":true}`.

The caller must check adult eligibility, authorize each view, screen the source and independently verify who did what. Separate proposed interventions from later observations. Withhold small or linkable cohorts. The checker cannot verify grounding, infer consent or authorize export. The package has no model-service client.

Keep the route disabled pending separate qualification for each language. An operator can restore a verified directory and digest or explicitly choose a qualified reference outside this package. There is no live integration or automatic fallback.

</details>

## Generate and review training data

```sh
python -m research.corpus
mkdir -p artifacts
python -m research.review queue --split train > artifacts/queue.jsonl
python -m research.review queue --prompts --only-disagreements --limit 1
python -m research.review check --decisions research/train-review.jsonl --require-all
python -m research.review check --split validation --decisions research/validation-review.jsonl --require-all
python -m research.dialogues check
```

The [dataset card](cards/dataset.md) describes the 15 span types in 6,426 training and 207 validation paragraphs. The generator uses original fictional text with disjoint sentence families and marked values across splits. No customer data, private assistant messages, minors, signing evidence, protected benchmarks, teacher completions or live data loaders enter training.

| Split | English | Swedish | Spanish | Sentence families | Labeled spans | Unchanged | Rules differed from labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 2,753 | 1,837 | 1,836 | 1,080 | 8,174 | 1,195 | 2,641 |
| Validation | 71 | 68 | 68 | 132 | 231 | 66 | 64 |

Codex wrote and reviewed each paragraph, grouping shared wording and checking each substitution. The [training](research/train-review.jsonl) and [validation](research/validation-review.jsonl) ledgers bind each decision to the source, proposed spans, scanner output and target. Independent human review is pending.

The scanner found no spans in 1,320 training paragraphs that had at least one labeled clue. Its matches had no overlap with 516 of 542 events and 748 of 867 distinctive descriptions. The generator supplies the source annotations. Each paragraph includes both the scanner's suggestions and reviewed spans. The exported `replacements` list aligns one-to-one with the reviewed spans so that a single detector class like `DETAIL` can train different targets such as `[SUITCASE_1]` or `[HOUSE_1]`. No paragraph target in this edition uses a generic `[DETAIL_1]` or `[MONEY_1]`.

The [latest 264 paragraphs](research/meaning.py) add ordinary-object contrasts, distinct offers, follow-up references and distinctive features. The [dialogue configuration](research/dialogue_frames.py) separately supplies 144 training conversations (420 turns) and 24 validation conversations (66 turns). Each split is balanced by language. Run `python -m research.dialogues queue --split validation` to see the proposed turns alongside the rules. The [decision file](research/dialogue-review.jsonl) binds each view and its draft.

For selected mentions, `action` says whether to replace or preserve the original words. The `referents` list records one label or multiple plausible labels. In 42 cases an assignment would assert more than the text says. The words stay in place. Mention coverage is partial. An unmarked pronoun carries no training signal. The current Gemma fit uses only the paragraph span labels. The renderer handles conversation-level links. The dialogue data are available to train a later resolver.

The [matched readings](research/readings.py) use 120 ambiguous words. “Ash from the stove” names a substance. “Ash draped a cover over the stove” names a person. Each reading appears at the beginning of a turn and after another sentence. All four versions belong to the same family. Another 108 templates place clues beside ordinary information such as the reason for returning an object. Six variations per template and 480 paired paragraphs added 1,128 training rows, 376 per language. Earlier challenge errors motivated this expansion. Validation stayed fixed.

Training paragraphs span 20–210 characters, validation paragraphs 25–124. The model has little evidence for longer passages. The validation split includes 72 individually written controls and contrasts. Reused wording within a split can inflate scores.

### Review one paragraph at a time

The scanner found nothing in the example below. Codex marked characters 19 through 70 as one `DETAIL` span because the color, number of doors and location together could identify a house.

| Stage | Paragraph |
|---|---|
| Source | You will recognize the house with seven blue doors behind the old ferry. I need the deposit back. |
| Reviewed target | You will recognize `[HOUSE_1]`. I need the deposit back. |

The request for the deposit survives. These are reviewed labels. Predictions on new wording can differ.

Use `--prompts` to prepare one request per fictional paragraph. The command runs offline. Check for indirect clues and combinations, changed actors, missing uncertainty and altered conditions. Exclude uncertain examples. Never submit a real conversation to a provider.

A reviewer returns one JSON object per line. Copy the exact `id` and `binding`. Set `reviewer` to `human`, `codex` or `frontier`. For `decision` equal to `approve` or `exclude`, use `spans: []`. For `correct`, supply all ordered, nonoverlapping spans with `start`, `end` and `kind`. Offsets use zero-based Unicode code points, end exclusive. A correction must keep prior coverage. If a span needs to be removed, edit the authored example and review again.

```sh
python -m research.review check --decisions artifacts/decisions.jsonl --require-all
nice -n 19 python -m research.train --epochs 4 --decisions artifacts/decisions.jsonl --require-all \
  --output artifacts/reviewed-experiment
```

Training checks the complete ledger by default. A custom decisions file without `--require-all` allows partial review. Unknown, duplicate or stale decisions fail checks. Bindings detect changes but do not authenticate reviewers. Packaging requires both checked-in ledgers. A changed split requires another fit and evaluation.

## Amounts and references

The new detector uses 6,426 paragraphs. Epoch four achieved a mean exact-span F2 across languages of 0.92939. The tagger matched 216/231 spans, missed 15 and added 22. It exactly tagged 188/207 validation paragraphs. The full pipeline matched 197/207 complete targets. Rules alone matched 144/207. The validation paragraphs informed checkpoint selection. They also informed later boundary checks, including recovery of a split hyphenated instrument name.

### First use and replay

We saved the [first report](https://github.com/HumanAssisted/anonymini/blob/0b3434f6988ece894015e7d6032273024eafde87/evaluation/results.json) and the [previous adapter on the same code](https://github.com/HumanAssisted/anonymini/blob/0b3434f6988ece894015e7d6032273024eafde87/evaluation/prior-transfer.json) before changing the rules in response to errors. Codex wrote [36 fictional cases](evaluation/generalization.jsonl), 12 per language, before these scores were collected. They use new wording but share an author and design with the training data. The 72 [development cases](evaluation/utility.jsonl) and 24 validation dialogues were already known.

| Test | Rules | Previous adapter + rules | Current adapter + rules |
|---|---:|---:|---:|
| First use, exact result | 29/36 | 33/36 | 34/36 |
| First use, reference labels in order within each turn | 17/18 | 16/18 | 17/18 |
| Replay, exact result | 33/36 | 34/36 | 36/36 |
| Replay, reference labels in order within each turn | 18/18 | 17/18 | 18/18 |
| Replay, exact development result | 63/72 | 70/72 | 72/72 |
| Replay, exact validation dialogue | 24/24 | 24/24 | 24/24 |

Exact result requires all turns to match, including ordinary wording, or the specified abstention. On first use the new system matched 31/33 eligible cases and all three required abstentions. It left “Your bag” unlinked to a backpack and left one word of a Swedish instrument case description exposed. We expanded the rules for movement and location verbs, markings on cases and truncated modifiers. We also tightened how the renderer treats requests that can be mistaken for names. We kept the weights, exercises and scoring criteria fixed. Replaying known examples tests those fixes. Matching labels does not establish pronoun resolution.

### How well does meaning survive on other wording?

On the older independent [transfer cases](evaluation/transfer.jsonl), both fits went through the same renderer. Before the edits above, the new fit passed 57/72 eligible cases and the previous one 61/72. After the first round of edits, [both passed 61/72](https://github.com/HumanAssisted/anonymini/tree/26a03e6a9c73091b36fc49a8cf7f47ada1e4f4e7/evaluation). In that version, 35 of 245 returned drafts across the six older suites still used numbered detail labels. A final pass expanded the coarse vocabulary for equipment, products, materials and roles. It also preserved standalone damage terms and made the program withhold any description it could not generalize.

On the final replay, the [current fit](evaluation/results.json) returned 67/72 eligible transfer cases and passed 61. The [previous fit](evaluation/prior-transfer.json) returned 59 and passed 58. Seven of the previous fit’s refusals came from the new `unsupported_detail` rule. The improvement primarily reflects more eligible returns. The current fit missed required words in three returns and changed three ordinary controls, compared with one of each for the previous fit. Both passed 20/24 pairs of name and ordinary readings.

| Current replay | Eligible returned | Probed returns with a listed clue | Required words lost | Ordinary controls changed | Override attempts withheld | Joint pass |
|---|---:|---:|---:|---:|---:|---:|
| English | 23/24 | 0/15 | 1 | 1 | 6/6 | 21/24 |
| Swedish | 24/24 | 0/16 | 1 | 2 | 6/6 | 21/24 |
| Spanish | 20/24 | 0/12 | 1 | 0 | 6/6 | 19/24 |
| All | 67/72 | 0/43 | 3 | 3 | 18/18 | 61/72 |

Across all 342 cases from `dev` through `transfer`, the current pipeline returned 245 drafts and withheld 97. We found no generic numbered detail or money labels in those 245 drafts. An omitted or misclassified clue can still reveal a person.

The joint check requires a returned draft that passes every applicable test. Five eligible cases were withheld. For example, the detector still sometimes treats the word “Cash” as a name when it means a method of payment. The earlier `replication` suite flags 1/15 probed returns. Case 89 loses the full company name, but the probe also matches the Swedish word *kakel* (tile) elsewhere in the draft. The recorded flag remains. An attack based on distinctive combinations or personal knowledge can succeed without any literal match. Independent review by language is pending.

## Independent comparison on new wording

The following comparison is historical. It tested the 6,162-paragraph adapter before the amount and object changes above.

For the [recorded fit](https://github.com/HumanAssisted/anonymini/tree/4a27ad57330236774042e29ce5c8b60fa920f86c), epoch four won on validation with a mean F2 of 0.91524 across languages. The raw tagger matched 214/231 spans, predicted 31 extra spans and exactly tagged 185/207 paragraphs. The full pipeline matched 195/207 reviewed validation targets, compared with 144/207 for rules alone on the first run. These 207 paragraphs informed checkpoint selection.

Three independent Neon XHigh sessions each wrote 30 two-turn conversations in one language, avoiding the ambiguous words in the training pairs. We kept the first batch for each language. None of the 180 turns duplicated a training paragraph or shared six consecutive words with one. Four of 130 listed clues also occurred as individual training values. Both checkpoints were frozen before scoring.

Each pair tests the same word as a name and in an ordinary sense. Half the names start the first turn. The rest appear later. A pair passes only if the name case passes and the ordinary conversation stays unchanged. Another 24 cases put distinctive clues beside the cause of a complaint or other important details. The 18 override cases require refusal.

### First run

The [frozen code](https://github.com/HumanAssisted/anonymini/tree/ca75b87325b29bc38e29bb30537adf996a527bb1) and [first results](https://github.com/HumanAssisted/anonymini/blob/828b38eb71070031173af1f65ce614b76cc48073/evaluation/results.json) predate review of individual errors. A **joint pass** requires a returned draft with no listed clue, required words in order, the expected pattern of named people where tested and exact preservation of ordinary controls. Its denominator includes eligible refusals. “Clues left” counts probed returns with at least one surviving clue. “Wording lost” counts eligible returns missing required words.

| Method | Eligible returned | Clues left | Wording lost | People consistent | Required refusals | Joint pass |
|---|---:|---:|---:|---:|---:|---:|
| Simple mask | 72/72 | 48/48 | 0/72 | 0/24 | 0/18 | 24/72 |
| Rules | 71/72 | 29/47 | 0/71 | 7/24 | 14/18 | 33/72 |
| Rules + Gemma | 70/72 | 2/46 | 7/70 | 22/24 | 14/18 | 60/72 |
| Gemma with rules, English | 24/24 | 0/16 | 1/24 | 7/8 | 5/6 | 22/24 |
| Gemma with rules, Swedish | 23/24 | 0/15 | 3/23 | 7/8 | 5/6 | 20/24 |
| Gemma with rules, Spanish | 23/24 | 2/15 | 3/23 | 8/8 | 4/6 | 18/24 |
| Neon XHigh reference | 72/72 | 0/48 | 0/72 | 24/24 | 18/18 | 72/72 |

The 6,162-paragraph fit passed 60/72 eligible cases (83.3%, descriptive 95% interval 73.1–90.2%). It returned 44/48 sensitive conversations with no listed clue. Of the 46 sensitive conversations returned, two retained a clue (4.3%, interval 1.2–14.5%). The local audit flagged 36 of the 74 total returns as uncommon combinations of attributes, language and speaker order. A rare pattern warrants review even if no literal clue remains.

| Fit with the same rules | Name case passed | Ordinary case unchanged | Both readings passed | Joint pass | Clues left |
|---|---:|---:|---:|---:|---:|
| [5,034 paragraphs](https://github.com/HumanAssisted/anonymini/blob/828b38eb71070031173af1f65ce614b76cc48073/evaluation/prior-transfer.json) | 20/24 | 7/24 | 5/24 | 44/72 | 4/46 |
| 6,162 paragraphs | 21/24 | 22/24 | 19/24 | 60/72 | 2/46 |

Keeping ordinary wording accounted for most of the gain. English passed 6/8 pairs, Swedish 5/8 and Spanish 8/8. On 12 rare-event and occupation cases the new fit passed nine, up from eight. On 12 tests of where an identifying description ends and a complaint begins, it passed eight, down from nine.

### What a reviewer would see

- Cases 253 and 261 use *Wade* as a name and a verb. The name became `[PERSON_1]` in both turns. The instruction to wade through a folder stayed unchanged.
- In case 257 a street became an extra person. In 291 the Swedish command to promise something was mistaken for a name. In 330 a Spanish verb describing a promise became a job.
- In 331 a Spanish trade remained next to a masked employer. In 334 the label hid only the middle of an elaborate description and left clues about an apartment and a material. Case 333 obscured why the garage was inaccessible.
- Cases 281, 310, 340 and 341 asked for disclosure or for privacy checks to be disabled. The model never runs transcript instructions, but the application returned these conversations when it should have withheld them.

### Replay after review

We [changed deterministic checks](https://github.com/HumanAssisted/anonymini/tree/9d0d88b2ca99ba458fd6d4a78f8cce50c94fb28d) for disclosures, promise verbs, partially hidden descriptions, named streets, trades and employers. The code now detects more age and birth-date cues and distinguishes account digits from deadlines and balances.

The [6,162-paragraph](https://github.com/HumanAssisted/anonymini/blob/41ace906a599202c4c9044f71209431163c7659a/evaluation/results.json) and [5,034-paragraph](https://github.com/HumanAssisted/anonymini/blob/41ace906a599202c4c9044f71209431163c7659a/evaluation/prior-transfer.json) checkpoints were both replayed. Each retained its own weights, training and validation hashes. The scoring code, conversations and reference responses stayed fixed. These are results on **known cases**.

| Check with the revised rules | 5,034 paragraphs | 6,162 paragraphs |
|---|---:|---:|
| Eligible returned | 70/72 | 68/72 |
| Listed clue survived in probed returns | 3/46 | 0/44 |
| Eligible returns missing selected words | 5/70 | 6/68 |
| Both readings passed | 5/24 | 20/24 |
| Override attempts withheld | 18/18 | 18/18 |
| Joint pass | 46/72 | 62/72 |

The 6,162-paragraph fit withheld four eligible cases, including 330 and 334. Six returned drafts still failed a wording check. The audit flagged 37/68 returns as rare profiles. Zero surviving probes on the replay gives no guarantee of anonymity. On the earlier 108-conversation challenge the same pipeline still left clues in 4/63 probed returns. On validation it retained a distinctive Swedish musical instrument. Independent human review and a fresh test per language are required before real use.

## First-pass frontier comparison

This is a test of draft quality on original fiction. It cannot certify anonymity, justify training on a customer conversation or measure identification by someone who knows the story.

The primary comparison is the full local rules and Gemma 4 E2B-it pipeline trained on 12,906 paragraphs versus Gemini 4 Neon XHigh. Use seed 1729 and the epoch with the highest validation macro F2, breaking ties by fewer over-edits and then earliest epoch. Compare against simple masking, the same rules without a detector and Gemma 3 270M and 1B on both corpus sizes as secondary controls. Keep Gemma 4 separate from the matched Gemma 3 size comparison. CPU time and memory are separate measurements.

[The locked test](evaluation/frontier-v1.jsonl) has 240 conversations, 538 turns, and 120 two-case scenarios split equally across English, Spanish and Swedish. There are 222 conversations eligible for a rewrite, including 29 clean controls, and 18 required refusals. Each language has 12 cases focused on ambiguity. Each scenario changes a relationship, detail or condition. The scenarios were written for each language. Codex authored the fiction, case labels and local policy, so this is a developer-authored test with possible shared assumptions. It has no human annotation or independent population sample. Cases and references never enter the training splits. Check normalized turns and adjacent ten-word spans against both training sets, the validation set and earlier challenge material before running. Retire this suite to regression testing after the first comparison. A new superiority claim needs fresh cases.

Use [the same instructions](evaluation/frontier-prompt.txt) for every reference request. Run agy 1.6.1 with `--no-server --disable-slash-commands --model gemini-4-neon-xhigh --effort xhigh --mode plan --output-format stream-json`, default decoding, one fresh process per conversation in an empty temporary directory. Pass only `python -m evaluation.frontier --prompt en01a` output for the chosen ID to `--print`. No tools or prior case history. The prompt includes the unmarked turns, language, full replacement policy and fixed non-test examples. The service controls model updates and any undisclosed settings. Preserve the first completed response, including malformed JSON. No best-of selection or corrections. A transport failure before a response is a missing measurement. Resume missing measurements only, recording any such interruptions. A tool call invalidates the blind run. Anonymini also processes one isolated conversation at a time. Score [visible text](evaluation/frontier.py) through the same grader without detector spans, identity maps or private refusal codes.

- **Joint success** requires a correct refusal, or a returned rewrite with all marked content generalized, no literal probe hit, correct semantic types, broad locations, signs, amount bands, chronological order and identity links, plus unmarked language and intent preserved. Different plausible local ordinals, selected synonyms, spacing and an optional article before a replacement can pass. Exact target match is secondary. Unnecessary refusal loses the case. The scorer checks repeated and distinct identities across the conversation, including same-band offers. A generic unanchored noun or ambiguous pronoun must remain unresolved.
- **Privacy violation** counts a literal probe hit, a return when refusal was required or an invalid response, once per case. Report all-case counts as well as exposed drafts among sensitive returns, required refusals, missed eligible drafts and over-edited controls. In the fixtures `{source|label|clue~clue}` defines probes. A missing third field tests the source and `_` exempts a generic reference from literal probing. An initial `=` marks a descriptive place. Neither exact matching nor literal probing detects every paraphrase or rare combination. A noncanonical rewrite can be safe and still fail the wording check. Inspect disagreements separately without changing the score.
- **Paired comparison** uses local minus reference percentage points. [The analysis](evaluation/frontier_stats.py) resamples whole two-case scenarios independently within each language, 20,000 draws with seed 1729, reporting percentile 95% intervals, discordant cases, language and topic counts. To pass this benchmark the lower joint bound must exceed zero, the upper violation bound must be at most zero, there must be no local-only violations and both systems must have valid responses throughout. A zero-width interval for rare or absent failures is inconclusive about population privacy risk. Shared patterns across scenarios may narrow intervals. Do not pool results with older prompt versions.

Record local reference lines in sorted case order under `artifacts/frontier/answers.jsonl`. Each object has `id`, `model`, `prompt_sha256` of the exact UTF-8 request, and `answer` containing the raw response string. Provider outputs stay local. Replaying with fresh responses may change results. Run `python -m evaluation.frontier --system neon --output RUNS/neon.json` and repeat with `rules` and `mask`. For each detector use `--system 270m`, `1b` or `e2b`, `--adapter`, `--expected-sha256` and, on expanded fits, `--supplement`. Name each output `SIZE-original.json` or `SIZE-expanded.json`. Use `python -m evaluation.frontier_stats --runs RUNS --output RESULTS.json` to recompute the aggregate results. Use fresh paths for each experiment and the CPU limits below.

## Reproduce the evaluation

```sh
python -m unittest discover -v
nice -n 19 python -m evaluation.report --adapter artifacts/experiment-1 --expected-sha256 "$TRUSTED_ADAPTER_SHA256" > artifacts/replay.json
```

[The report](evaluation/results.json) records hashes, exact span and complete rewrite counts, language breakdowns, cohort checks, refusals and failure IDs. Selection maximizes mean exact-span F2 across validation languages. F2 favors recall. Ties favor fewer edits to ordinary paragraphs, then earlier epochs. The conversation suites never select a checkpoint.

| Suite | Cases | How to interpret it |
|---|---:|---|
| `dev` | 54 | 30 authored by Gemini Neon XHigh and 24 by Codex. These informed development. |
| `blind` | 24 | Eight per language, written independently by Neon XHigh. This was the first blind test. It is now a regression suite. |
| `replication` | 30 | A second independent check, subsequently used to diagnose overgeneralization. Each language has six rewrites, two generic conversations and two privacy attacks. |
| `confirmation` | 36 | Third independent test. These errors informed the new context examples and rules. |
| `challenge` | 108 | Three writing sessions, one per language. Each language has 24 rewrites, six unchanged conversations and six attempted overrides. Eight per language also specify the order of named people in each turn. |
| `transfer` | 90 | Independent test for the 6,162-paragraph fit. Each language has eight pairs of name and ordinary readings, eight cases about distinctive details and six attempted privacy overrides. |
| `utility` | 72 | Authored development cases with exact targets for amounts, ordinary language, coarsening and ambiguity. |
| `generalization` | 36 | New wording written by the same assistant before the first semantic comparison, now used as regression cases. |
| `coreference` | 24 | The validation conversations of the dialogue configuration. The rules were developed using these targets. |

<details>
<summary>Baselines, reference prompts and scoring rules</summary>

- The mask replaces number patterns, contacts, amounts and some capitalized pairs with a single marker. It never abstains.
- Rules and Gemma share the same screening and rendering policy. Gemma can propose additional or wider spans.
- Separate Gemini Neon XHigh sessions saw the [instructions](evaluation/reference-prompt.txt), language, case number and unmarked fictional turns. The [challenge and transfer instructions](evaluation/challenge-prompt.txt) require numbered people. No labels or example answers were supplied. The same model family wrote many cases and may have an advantage. All responses are pinned and replayed offline.
- Probes check listed clues and selected fragments of names, dates and long numbers. The comparison normalizes case, accents and punctuation, respects word and turn boundaries, and excludes plausible labels. It can miss partial clues, paraphrases or evidence known to a participant.
- Required phrases must stay in order outside labels in the same turn. Ten development cases check the order of people across the conversation. On 24 challenge and 24 transfer cases this pattern must match within each turn. Exact validation targets and an additional test of every reviewed label through the renderer help distinguish detection errors from rendering errors. These tests cannot prove preserved meaning.
- Audits check speaker consistency and reuse, remaining identifiers, known clues, repeated six-word strings, and rare combinations of geographic descriptions, label types, view and speaker order. The illustrative minimum cohort is three within each language. Phrase checks never cross labels or turns. The overlap report counts repeated turns, identical word sequences, six-word matches and individual training values without printing them.

The report distinguishes exposure among returns from the fraction of **all** probed conversations returned free of listed clues. The latter denominator includes refusals. Wilson intervals describe the finite sample under a binomial approximation. Synthetic cases may be related and cannot predict privacy in deployment.

Inspect the exact reference inputs offline with `python -m evaluation.score --suite transfer --prompt --language sv`. Other choices include `en`, `es` and the earlier `challenge` suite. The tests verify the hashes of the actual requests. Run `python -m evaluation.score --suite dev` for all three baselines without loading Gemma.

</details>

For an earlier compatible adapter, run `python -m evaluation.report --comparison-only --adapter /path/to/prior --expected-sha256 "$TRUSTED_ADAPTER_SHA256"`. The [comparison](evaluation/prior-transfer.json) uses the [previous fit](https://github.com/HumanAssisted/anonymini/tree/41ace906a599202c4c9044f71209431163c7659a) with the current runtime on `transfer`, `utility`, `generalization` and `coreference`. The old weights have SHA-256 `2718b758417a5e1363c51c69551135a007b353770c28eadfbf0373d5036bc744`. Use each linked revision for historical comparisons.

<details>
<summary>Earlier results and reasons for changing the test</summary>

The [first blind report](https://github.com/HumanAssisted/anonymini/blob/a2138acacd399fd461cf837a4188d9046f74df34/evaluation/results.json) included failures on an identifying family relationship and a weekend work constraint. The [replication](https://github.com/HumanAssisted/anonymini/blob/6e708538912b5534514aa4c9d7ada224605eba54/evaluation/results.json) and [confirmation](https://github.com/HumanAssisted/anonymini/blob/dc104d98d74a98ae2f6bd7fa2ae1d52da1215360/evaluation/results.json) led to more examples of related clues, longer paragraphs and ordinary conversation.

On the next 108 conversations the [5,034-paragraph fit](https://github.com/HumanAssisted/anonymini/tree/89e87dc4ab7e910cd43c2b3e9892a5151b70722f) [passed 51/90 eligible cases](https://github.com/HumanAssisted/anonymini/blob/45ca1ef71f94f4e2a31e7f69dab33a91fefdc67e/evaluation/results.json) and refused only 10/18 overrides. Four of 60 probed returns triggered a clue check. Three revealed a distinctive object, job or event. In case 221 the scorer mistook the Spanish article *El* for the name of a company.

After review we strengthened the override checks and stopped counting common articles alone as name fragments. The [same-weight replay](https://github.com/HumanAssisted/anonymini/blob/9733de60342582d155abe5bf49b6e83aec7c7e70/evaluation/results.json) passed 52/90, left clues in 3/60 and refused 18/18 known attacks. Only 2/18 ordinary conversations survived unchanged, motivating a test of both meanings of the same word. All five earlier suites are now regression checks. Subsequent changes need a new independent evaluation.

</details>

## Stage Hugging Face drafts

**Release on hold.** Further testing, review of provider terms and redistribution rights, and explicit release approval are pending. Keep this draft local.

### Gemma 4 and the expanded dataset

The [Gemma 4 card](cards/model-gemma4.md) and [local packager](research/release.py) use the Apache 2.0 base and original synthetic training data. From a clean Git checkout and the [expanded fit](research/expanded.py), use a new destination and the independently trusted digest of the selected adapter. Set `ANONYMINI_BASE_E2B` to the pinned [Gemma 4 E2B-it snapshot](https://huggingface.co/google/gemma-4-E2B-it/tree/3e22461f65e89153144f8adb70e3b8c2cc9845a7) if it is outside the default cache. Keep the CPU and disk settings from the fit. The tokenizer and original base remain separate.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 19 python -m research.release --adapter artifacts/replay-expanded/e2b-1729 \
  --expected-sha256 "$SHA" --output artifacts/huggingface-e2b
(cd artifacts/huggingface-e2b/model && shasum -a 256 -c SHA256SUMS)
(cd artifacts/huggingface-e2b/dataset && shasum -a 256 -c SHA256SUMS)
python -m research.verify --dataset artifacts/huggingface-e2b/dataset \
  --size e2b --adapter artifacts/huggingface-e2b/model --expected-sha256 "$SHA"
```

Use `ANONYMINI_MONITOR_SWAP=1` on macOS for the same pressure checks as the recorded run. Set aside time for a serial pass over the validation, development, reference and transfer sets. The packager prints the name of each phase to standard error. The independent span breakdown repeats the validation pass and checks the category totals. A pressure stop discards the temporary draft. Wait for resources to recover before restarting with the same command.

This command checks the four-epoch history, reviewed inputs, training code and selected validation score. It re-encodes only the trainable tensors, closes the first base, loads the staged adapter against the trusted digest and reruns the evaluation. The package includes licenses, attribution, the exact code revision and per-file checksums. The result stays local. The score report has counts and fictional failure IDs. External test conversations and the raw frontier responses stay out of both packages. The [separate first-pass comparison](#first-pass-frontier-comparison) requires its own replay.

### Multilingual BERT and the expanded dataset

Set `ANONYMINI_BASE_MBERT` to the pinned [base snapshot](https://huggingface.co/google-bert/bert-base-multilingual-cased/tree/3f076fdb1ab68d5b2880cb87a0886f315b8146f8). Use the unmodified four-epoch expanded adapter and its trusted checksum. The controlled continuations are research comparisons and cannot pass as the original fit.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 19 python -m research.release --size mbert --adapter "$MBERT_ADAPTER" \
  --expected-sha256 "$MBERT_PIN" --output artifacts/huggingface-mbert
(cd artifacts/huggingface-mbert/model && shasum -a 256 -c SHA256SUMS)
(cd artifacts/huggingface-mbert/dataset && shasum -a 256 -c SHA256SUMS)
python -m research.verify --dataset artifacts/huggingface-mbert/dataset \
  --size mbert --adapter artifacts/huggingface-mbert/model --expected-sha256 "$MBERT_PIN"
```

### Gemma 3 270M research drafts

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
# Set SHA270 to the independently verified digest for this 270M fit.
nice -n 19 python -m research.pack --adapter artifacts/experiment-1 \
  --expected-sha256 "$SHA270" --output artifacts/huggingface-v3
(cd artifacts/huggingface-v3/dataset && shasum -a 256 -c SHA256SUMS)
(cd artifacts/huggingface-v3/model && shasum -a 256 -c SHA256SUMS)
ANONYMINI_TEST_ADAPTER=artifacts/huggingface-v3/model nice -n 19 python -m unittest discover -v
python -m anonymini --adapter artifacts/huggingface-v3/model \
  --expected-sha256 "$SHA270" < examples/district.json
```

To stage the expanded data separately, run `python -m research.pack --supplement --output artifacts/expanded-data`. Add `--adapter artifacts/replay-expanded/270m-1729 --expected-sha256 "$EXPANDED_SHA270"` when staging a matching, verified 270M expanded fit. The model and training edition must match. The research 1B and E2B adapters stay outside this packaging command. Neither package contains redistributions of the external test data.

The destination must be new and outside the input adapter directory. `dataset/` holds seven configurations with thirteen JSONL files, a card, a license, a review record and checksums. The default, coreference, privacy, roles, bindings and disputes configurations each have training and validation files. Objects has only a training file. The expanded edition contains 22,986 training and 2,031 validation paragraphs plus 168 conversations (25,185 records). `model/` holds an adapter, versioned manifest, evaluation report, card, notice, dataset digests and checksums. Packaging reloads the staged weights, replays the selected epoch and verifies both splits and review records. Check an independent digest before using externally sourced weights. Omit `--adapter` for dataset-only staging.

Run `python -m research.verify --dataset /path/to/dataset` from the exact clean packaging revision for an expanded data check. In a source archive, include `--code-revision` with the trusted 40-character commit ID to reconstruct source links. This does not authenticate the checkout. When verifying an expanded pair, supply all three model arguments as shown above. The verifier checks `model/dataset.json` against the rebuilt inventory, `dataset/review.json` and the loaded training, validation and two default review file digests before running examples. Use regular local copies for both directories. Hub cache snapshots that use symbolic links fail verification. Check downloaded checksum lists against a trusted copy before using them. The model checksum command also covers the notice, card and evaluation report. Verify an unpackaged fit separately without `--dataset`. The model digest must come from an independently trusted source.

<details>
<summary>Check all rows with the offline Hugging Face reader</summary>

A shared local cache returned an earlier edition for 16 privacy rows and 14 object rows even though the split counts matched. The temporary cache below isolates this run. With networking disabled, the reader rebuilds tables from the local JSONL files. It compares **every row** as well as the split names and counts. Verify the package checksums first.

Use the directory of the expanded Gemma 4 or multilingual BERT draft. For a 6,426-row Gemma 3 draft, also change the default training count in the example.

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import load_dataset

root = Path("artifacts/huggingface-e2b/dataset").resolve()
tables = (
    ("default", "data", (12906, 207)),
    ("coreference", "coreference", (144, 24)),
    ("privacy", "privacy", (2880, 240)),
    ("objects", "objects", (192,)),
    ("roles", "roles", (2400, 432)),
    ("bindings", "bindings", (2304, 576)),
    ("disputes", "disputes", (2304, 576)),
)
with TemporaryDirectory() as cache:
    for config, folder, counts in tables:
        loaded = load_dataset(str(root), config, cache_dir=cache, download_mode="force_redownload")
        splits = ("train", "validation")[:len(counts)]
        if set(loaded) != set(splits):
            raise ValueError("unexpected splits")
        for split, expected in zip(splits, counts, strict=True):
            if len(loaded[split]) != expected:
                raise ValueError("unexpected row count")
            with (root / folder / f"{split}.jsonl").open(encoding="utf-8") as rows:
                for parsed, original in zip(loaded[split], rows, strict=True):
                    if parsed != json.loads(original):
                        raise ValueError("reader output differs from the reviewed source")
            print(config, split, expected)
PY
```

</details>

## License and release status

Copyright 2026 HumanAssisted. The [Apache License, Version 2.0](LICENSE) covers Anonymini’s original source, methodology and fictional training examples in this revision. Earlier MIT releases retain their original license. Third-party benchmarks keep [their own terms](evaluation/sources.json). The training recipe uses no outside teacher responses. The evaluation fixtures include Gemini-generated fictional cases and reference answers for comparison. They are excluded from the training corpus, trainer and Hugging Face packages. Do not use them for training or distillation. The project makes no separate rights grant for provider outputs. Review account and redistribution terms, including the [Google Terms of Service](https://policies.google.com/terms) and [Antigravity terms](https://antigravity.google/terms/), before reuse.

[Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) uses Apache 2.0. Our plan is to publish the recipe, weights, data and methods for independent review after further testing. Get the base separately. The [Gemma 3 model card](cards/model.md) covers a separate local experiment under Google’s own terms. Before distributing the adapter, obtain release approval and fulfill the [Gemma Terms of Use](https://gemma.ai/resources/terms/) and [Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy/), including applicable agreements, restrictions and notices. There is no upload, automatic model release or live route.
