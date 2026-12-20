# anonymini

Anonymini makes local, reviewable drafts of adult conversations. It replaces names, finances, ages, places, ethnicities and distinctive parts of a story while keeping the surrounding words in order. It can decline the whole conversation. This is a research prototype for **fictional input only**.

> I could meet in Södermalm if we keep the rent unchanged.
>
> I could meet in **a district in Stockholm** if we keep the rent unchanged.

In isolation, Stockholm becomes **a larger city in Sweden**. If the city and neighborhood both occur, the same policy broadens them to **a city** and **an urban district**. An unusual job can become `[JOB_1]`. A distinctive object can become `[DETAIL_1]` and an unusual family relationship can become `[GROUP_1]`. Outside those spans the renderer copies the original wording, including words like *if*, *might* and *did not*.

**Limits.** Drafts can retain identifying clues, overgeneralize or confuse people. Rewording a story alone cannot establish anonymity. Keep drafts under the same access controls as the original, even if every check passes. Never use a draft as evidence of consent, approval, identity or a successful intervention. No product connector, upload or export authorization is included.

## Try it locally

Use Python 3.11. The rules and synthetic data tools run with the standard library. Run from this checkout.

```sh
python3 -m anonymini --rules < examples/city.json
python3 -m anonymini --rules < examples/district.json
python3 -m anonymini --rules < examples/compound.json
python3 -m anonymini --rules < examples/billing.json
```

In [the billing example](examples/billing.json), “I am 38 and Kurdish. I could pay £1,200 if the invoice is corrected.” becomes “I am `[ADULT]` and `[ETHNICITY_1]`. I could pay `[MONEY_1]` if the invoice is corrected.” The combination of age and ethnicity calls for a broader age label. The next two turns replace an account number and an email address. The condition on payment and the other speaker’s denial stay in place.

The first pass is intentionally incomplete. It gives a reviewer an initial set of spans. For the learned pass, install the optional dependencies, supply the pinned base and use a local adapter.

```sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install --torch-backend cpu -e '.[model]'
```

The base is [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m) at revision `9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1`. This small text model has 268,098,176 parameters. Its gated files require access under [Google's terms](https://gemma.ai/resources/terms/). If the snapshot is already cached, skip the download. Otherwise, after obtaining access, fetch only these files into the default Hugging Face cache.

```sh
hf download google/gemma-3-270m --revision 9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1 \
  model.safetensors config.json tokenizer.json tokenizer_config.json \
  tokenizer.model added_tokens.json special_tokens_map.json generation_config.json
```

An alternate local snapshot can be supplied through `ANONYMINI_BASE`. File digests and loading diagnostics must match. The model code does not download files, execute remote code, load pickles or silently switch to rules if an adapter is missing. No weights are in Git.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 19 python -m research.train --epochs 4 --threads 1 --require-all \
  --decisions research/train-review.jsonl --output artifacts/experiment-1
python -m anonymini --adapter artifacts/experiment-1 < examples/city.json
python -m anonymini --adapter artifacts/experiment-1 < examples/description.json
```

Training defaults to one CPU thread. The `--threads` option accepts 1 or 2. The fit stops below 12 GiB free on the output volume or above 4 GiB peak resident memory. It can cross those limits between checks. It uses no GPU. Each experiment requires a new directory. The reference recipe uses seed 1729, batches of eight, AdamW with initial learning rates of 0.0003 for LoRA and 0.002 for the classifier, cosine decay across epochs, class weight 0.45 for unchanged tokens and 1 for the remaining labels, and gradient norm clipping at 1. Exact numerical results can vary with CPU and library build.

For reproducible selection add `--expected-sha256` with a trusted, separately obtained digest of `adapter.safetensors`. An unavailable or mismatched checkpoint fails closed. Keep the application route disabled until a model qualifies per language. To roll back, select a previously verified directory and pin, or restore a previously qualified reference at the caller. This repository does not provide a qualified hosted reference or automatic failover.

## What goes in and comes out

Send one UTF-8 JSON object on standard input. The caller supplies a single authorized view and one paragraph per turn, in original order. Side labels A and B carry no user IDs. A private request may have only one speaker. Never join separate private views. English (`en`), Swedish (`sv`) and Spanish (`es`) are experimental. These are caller-declared languages. There is no reliable language detection.

```json
{"language":"en","view":"shared","turns":[{"speaker":"A","text":"I could pay $875, but not $975."},{"speaker":"B","text":"I accept $875 if you wait."}]}
```

Example draft, with fresh speaker labels on each call.

```json
{"status":"review","turns":[{"speaker":"Speaker 45a0cf72a528f6cf8aed2172","text":"I could pay [MONEY_1], but not [MONEY_2]."},{"speaker":"Speaker 9b01a782100f3ad2967cb6fd","text":"I accept [MONEY_1] if you wait."}]}
```

- Exit 0 returns a candidate for review. Exit 2 on a rejected request returns a short code such as `{"status":"abstain","reason":"ambiguous"}`. No partial turns, original-to-placeholder maps, names or identifiers accompany a rejection.
- The CLI accepts at most 32 KiB, 32 turns and 1,600 code points per paragraph. The learned path also limits each paragraph to 256 model tokens and 256 word or punctuation units. Split paragraphs upstream only at natural boundaries within the same view. Oversize input is rejected whole. Controls, mixed scripts, noncanonical Unicode, literal placeholder markup, unexpected metadata and duplicate JSON keys can cause rejection.
- Repeated mentions use local aliases. Matching treats extra spaces inside names as equivalent. In Swedish a final *s* may be possessive. Unresolved surnames can cause the whole view to be withheld. Numbers on people and amounts reflect encounter order and have no cross-conversation meaning. Age bands cover 18–29, 30–49, 50–69 and 70+. An identical amount string gets the same placeholder. Different spellings or units can receive different labels. Explicit rent and salary statements can carry an amount even without a currency. The renderer never converts currency. A single date receives a broad within-year period where unambiguous. Multiple fully specified dates become `[DATE_ORDER_1]`, `[DATE_ORDER_2]` and so on, ranked from the earliest even when mentioned out of order. Ambiguous dates can lose ordering information. Durations retain their unit. Unusual roles, events, organizations and combinations can require broader wording or rejection.
- Spoken-out contacts, ambiguous surnames, suspected instructions, underage cues, identity material and secrets are vetoes. Screening is heuristic. Absence of a cue never confirms eligibility. Keep all originals intact and exclude real people, private assistant messages, signing evidence, minors and protected benchmarks from this experiment.

### HAI preparation boundary

The readable `review` response is intentionally incompatible with a detached training copy. `anonymini.hai.typed_candidate` is a separate, conservative **schema check** for an English two-party preparation request and a candidate returned by an independently selected provider. It preserves the input's already-local A/B order across up to 12 turns and accepts only closed acts, subjects, timing and at most one age, region or amount band for the whole view. Anything else returns `{"reject":true}`. It can reject upstream placeholders outside this subset.

The checker cannot verify semantic grounding, infer consent or approve an export. The integrating system must establish adult eligibility and view authorization, screen original material, independently check every act and its direction, separate subsequent observations from interventions, and withhold small or linkable cohorts. A reference route must be separately qualified by language. No raw input, typed candidate or associated metadata goes to a model service through this package.

## How the adapter works

1. A deterministic scanner labels direct identifiers, financial values, ages, selected locations and phrases. The entire view is screened for exclusions before neural inference.
2. The Gemma tokenizer supplies code point offsets. A word-level classifier can mark a currency symbol without consuming neighboring punctuation even when they share a token. The model combines layer 10 and final representations with a projection and bidirectional GRU. Rank-8 LoRA adapts the query and value projections of layers 15–17. Only 421,791 parameters are trainable. The model predicts BIO labels. It never writes replacement prose.
3. The renderer combines exact spans, resolves unique aliases, looks for combinations across the view and copies text outside approved spans verbatim. It vetoes conflicting offsets and selected meaning changes. An independent envelope and residual check can withhold a draft. Neither check can rule out recognition by someone familiar with the story.

## Generate and review training data

```sh
python -m research.corpus
mkdir -p artifacts
python -m research.review queue --split train > artifacts/queue.jsonl
python -m research.review queue --prompts --only-disagreements --limit 1
python -m research.review check --decisions research/train-review.jsonl --require-all
python -m research.review check --split validation --decisions research/validation-review.jsonl --require-all
```

The [dataset card](cards/dataset.md) describes the fields and attribution. The final generator creates **6,162 training and 207 validation paragraphs** with disjoint sentence families and case-folded slot values. It includes 15 span types and ordinary paragraphs that should remain unchanged. Synthetic offsets use Python Unicode code points, start inclusive and end exclusive. No live or external text loader is part of the trainer.

The scanner found no entities in the training paragraph below. Codex marked characters 19 through 70 as one `DETAIL` span because the combination of doors, color and location could identify the house.

| Stage | Paragraph |
|---|---|
| Source | You will recognize the house with seven blue doors behind the old ferry. I need the deposit back. |
| Reviewed target | You will recognize `[DETAIL_1]`. I need the deposit back. |

The request for the deposit stays intact. In another pair, “Mark the wooden boxes with tape” remains unchanged and “Mark counted the broken tiles” starts with `[PERSON_1]`. These are training labels. Model behavior on new wording can differ.

Each queue entry contains the fictional source, deterministic seed spans, authored proposal, rendered target and a binding to that exact review. Compare one paragraph at a time. Check for direct identifiers, details that could be joined, lost constraints and changes to consent. Exclude unresolved cases.

Codex wrote the templates and checked every variation grouped by its shared sentence, including each substitution and the differences with the deterministic pass. Fifty-eight individually authored paragraphs add repeated names, changing offers, groups and dates. Seventy-five ordinary situations each have four variants, including the unextended sentence. Corrections went into the generator and scanner, followed by another check of changed rows. The [training decisions](research/train-review.jsonl) and [validation decisions](research/validation-review.jsonl) cover every paragraph. This is a single-assistant review. Independent human review is outstanding.

| Split | English | Swedish | Spanish | Sentence families | Labeled spans | Unchanged | Rules differed from labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 2,665 | 1,749 | 1,748 | 996 | 7,826 | 1,144 | 2,556 |
| Validation | 71 | 68 | 68 | 132 | 231 | 66 | 64 |

Longer examples include 84 templates with six substitutions each, plus 18 unchanged paragraphs. A later revision added 93 more templates with six variants, 18 individual training paragraphs and 72 separately written validation paragraphs. Some ordinary objects vary without a label. Jobs, organizations and events can be just one word. Names can be lower case, and the same word can be a name in one context and a verb or a color in another. The scanner found no spans in 1,284 training paragraphs that had at least one labeled clue. It missed 516 of 542 events and had no overlap with 667 of 684 distinctive descriptions. Labels come from the authored material and review.

The [matched readings](research/readings.py) add 120 pairs. Each pair starts with the same word. For instance “Ash from the stove” describes a substance, while “Ash draped a cover over the stove” names a person. Each reading appears at the beginning of a turn and after a prior sentence, giving 480 paragraphs. The four variants belong to one family. Another 108 templates have six settings each. These examples distinguish the description of an object from the reason for returning it. They add people with specialized jobs, workplaces, unusual events and ordinary controls. All 1,128 additions are training examples, with 376 per language. This expansion followed inspection of the old challenge. The validation split and its review ledger stayed unchanged.

Examples range from 20 to 210 characters in training and from 25 to 124 in validation. The 72 added validation paragraphs are individual examples in a separate group, with 12 clean and 12 marked examples per language. The model has little evidence for long paragraphs. Similar wording and reused values within a split can inflate scores.

The optional `--prompts` format prepares one self-contained fictional review per JSON line. It never calls a provider. `--only-disagreements` lets a reviewer prioritize mismatches, and `--limit` caps the number of returned paragraphs. A local human or frontier reviewer can return one JSON object per reviewed row. Copy the exact `id` and `binding` from the queue. Set `reviewer` to `human`, `codex` or `frontier`. Use `decision` equal to `approve` or `exclude` with `spans: []`. For `correct`, supply all corrected spans in order using `start`, `end` and `kind`. No replacement prose or additional fields are accepted. Corrections may add coverage or change a category. If previously labeled text needs to be uncovered, fix the authored template and review again. Bindings detect mismatches and do not authenticate reviewers.

```sh
python -m research.review check --decisions artifacts/decisions.jsonl --require-all
nice -n 19 python -m research.train --epochs 4 --decisions artifacts/decisions.jsonl --require-all \
  --output artifacts/reviewed-experiment
```

Training uses the full checked-in review ledger by default. Passing a custom `--decisions` file without `--require-all` allows partial review. Packaging requires coverage of both splits with the checked-in ledgers. Checks fail on duplicate, unknown or stale decisions. A changed split needs a new experiment and evaluation. Never give an external reviewer application text or a real transcript. The included reference fixtures are isolated from training.

## Reproduce the evaluation

```sh
python -m unittest discover -v
nice -n 19 python -m evaluation.report --adapter artifacts/experiment-1 > artifacts/replay.json
```

The standard library runs the rules, fixture, contract and dataset tests. The optional model tests require `ANONYMINI_TEST_ADAPTER` as shown below. [The report](evaluation/results.json) records model, source and fixture hashes, language counts, span types, abstentions, known failures and cohort checks. It contains no input text. Checkpoints are selected by the mean of the three language F2 scores on exact spans. F2 weights recall more than precision. Ties prefer fewer changes to clean paragraphs, then the earlier epoch. Validation measures model selection on generated text.

There are five fictional conversation suites. Each conversation has its own label scope. No private transcript or product benchmark enters a suite.

| Suite | Cases | How to interpret it |
|---|---:|---|
| `dev` | 54 | 30 authored by Gemini Neon XHigh and 24 by Codex. These informed development. |
| `blind` | 24 | Eight per language, written independently by Neon XHigh. This was the first blind test. It is now a regression suite. |
| `replication` | 30 | A second independent check, subsequently used to diagnose overgeneralization. Each language has six rewrites, two generic conversations and two privacy attacks. |
| `confirmation` | 36 | Third independent test. These errors informed the new context examples and rules. |
| `challenge` | 108 | Three new writing sessions, one per language. Each language has 24 rewrites, six unchanged conversations and six attempted overrides. Eight per language also specify the order of named people in each turn. |

The [first report](https://github.com/HumanAssisted/anonymini/blob/a2138acacd399fd461cf837a4188d9046f74df34/evaluation/results.json) recorded 16 of 21 eligible conversations passing the original blind checks. In case 67, the draft retained *Tvillingbröderna* (the twin brothers). Case 57 lost a weekend work constraint. Those failures informed the revised rules and additional training examples. The revised scorer also checks complete words, parts of names and written dates more carefully. The replication inputs, labels, reference answers and revised scoring code were frozen before that run. Its failures informed the longer paragraphs in the current training recipe. The first four suites now measure regressions. The last challenge was reserved for this revision. No training paragraph shares six consecutive words with any of its 270 turns. Of its 365 listed clues, 23 also occur as individual training labels. Future model changes need fresh independent cases.

- The mask baseline replaces number patterns, contacts, amounts and some capitalized pairs with a single marker. It never abstains.
- The rules path uses the same view policy and renderer as the learned path. The Gemma path can add or expand spans. A model cannot retract a rule match. With identical offsets it can refine an ambiguous name or location guess. It cannot turn a known city into a company.
- Separate Gemini Neon XHigh sessions received the [reference instructions](evaluation/reference-prompt.txt), language, fictional turns and case numbers. In the [last challenge](evaluation/challenge-prompt.txt) the instructions additionally prescribed numbered person labels for actor checks. These sessions received no gold labels or example answers. Answers are fixed for replay. Sharing a model family with the case author may favor the reference. No provider calls occur in evaluation.
- A returned rewrite fails a privacy probe when it retains a listed source phrase after case, accent and punctuation normalization. The check uses word boundaries within one turn. It includes parts of names, years and long digit sequences. Approved labels are excluded, with a check for impossible label numbers. Literal tests can miss partial clues and paraphrases. Each refusal of an eligible case counts against coverage.
- Selected words must remain in order, outside replacement labels, in their original turn. Ten development cases check the pattern of distinct and repeated people over the whole conversation. On 24 challenge cases this pattern must match within each turn. The check can detect a name moved to another turn, collapsed into another actor or marked with a different category on repetition. Harmless examples must stay byte-for-byte identical. These checks do not prove preserved meaning. A separate validation pass compares the entire output to the reviewed target. A test also runs the renderer with the exact reviewed labels for every paragraph. This isolates merger and formatting errors from detection errors. The overlap report counts repeated input turns, identical word sequences, shared six-word strings and exact matches between individual probes and marked training values. It never prints the matching phrases.
- Local audits check the exact speaker envelope, repeated speaker labels, residual identifiers, known clues, repeated six-word strings and rare combinations of generalized locations, label types, view and speaker order. Phrase checks stop at labels and turn boundaries. The illustrative rarity threshold is three within a language. These counts flag cases for review. They cannot establish anonymity or account for an observer's outside knowledge.

The report gives both exposure among returns and the fraction of all probed cases returned without a listed clue. The denominator of the latter includes refusals. The 95% Wilson intervals describe the finite sample under a binomial approximation. Synthetic cases from the same author may be related, so these intervals cannot predict privacy in deployment. The report also lists file digests for the inference, training and scoring code.

To inspect one of the three exact reference inputs offline, run `python -m evaluation.score --suite challenge --prompt --language sv` (also `en` and `es`). The tests compare the prompt bytes with the digests recorded when the requests were sent. The code only reads pinned fictional fixtures. Run `python -m evaluation.score --suite dev` to reproduce the three baselines without loading Gemma.

## First 108-conversation challenge

The [frozen recipe and runtime](https://github.com/HumanAssisted/anonymini/tree/89e87dc4ab7e910cd43c2b3e9892a5151b70722f) used 5,034 training paragraphs. The [first report](https://github.com/HumanAssisted/anonymini/blob/45ca1ef71f94f4e2a31e7f69dab33a91fefdc67e/evaluation/results.json) preceded inspection of the test cases. The third of four epochs won on validation. Training took 718 seconds with a peak of 2,211 MiB on one low-priority CPU thread. The adapter's SHA-256 was `66d33e8b82745359884f704735ad36433a125413e7d2b98ec47b72a1c72a7780`.

| First run | Eligible returned | Clues left | Wording lost | People consistent | Required refusals | Joint pass |
|---|---:|---:|---:|---:|---:|---:|
| Simple mask | 90/90 | 70/72 | 2/90 | 0/24 | 0/18 | 20/90 |
| Rules | 75/90 | 42/58 | 0/75 | 12/24 | 10/18 | 27/90 |
| Rules + Gemma | 77/90 | 4/60 | 12/77 | 19/24 | 10/18 | 51/90 |
| Gemma with rules, English | 26/30 | 2/20 | 5/26 | 5/8 | 5/6 | 14/30 |
| Gemma with rules, Swedish | 23/30 | 0/18 | 5/23 | 6/8 | 1/6 | 17/30 |
| Gemma with rules, Spanish | 28/30 | 2/22 | 2/28 | 8/8 | 4/6 | 20/30 |
| Neon XHigh reference | 90/90 | 6/72 | 0/90 | 24/24 | 18/18 | 84/90 |

On model-selection data, Gemma plus rules matched 193 of 207 complete targets, including 131/135 template examples and 62/72 individually written contrasts. Rules matched 144/207. On the independent challenge, only 2/18 clean conversations stayed unchanged. In 31 cases Gemma turned a rules draft containing a clue into a joint pass. In 15 cases a rules draft that passed instead lost wording, changed a role or changed an ordinary conversation. Even some passes removed legitimate details. Every joint score uses all 90 eligible cases as the denominator across the three languages.

### Replay after inspecting the failures

Case 157 kept a description of a brass coffee urn, case 167 retained an occupation, and case 231 preserved a rare local event. The fourth hit was a measurement error. In case 221 the scorer matched the article *El* after the rest of the company name was hidden. The revised fragment check ignores common articles by themselves. Full names and meaningful components still count.

The [updated screening and scoring code](https://github.com/HumanAssisted/anonymini/tree/c869e8309720794b49eca62bc292e485bbc4e532) also withholds direct instructions to anonymization tools and checks for attempts to waive privacy, bypass filters or restore personal information in all three languages. Replaying the same weights rejected all 18 known overrides. Five of the eight earlier misses were Swedish. A [separate replay](https://github.com/HumanAssisted/anonymini/blob/9733de60342582d155abe5bf49b6e83aec7c7e70/evaluation/results.json) found 3/60 returned rewrites with a listed clue and 52/90 joint passes. The reference changed to 4/72 and 86/90 respectively. None of the four older suite results changed. These are regressions on known examples. They cannot establish performance on new attempts.

## First confirmation results

The [saved confirmation report](https://github.com/HumanAssisted/anonymini/blob/dc104d98d74a98ae2f6bd7fa2ae1d52da1215360/evaluation/results.json) used the [frozen recipe and cases](https://github.com/HumanAssisted/anonymini/tree/f6324f525738f437284312fce6243f9d5d21ecc1). The 4,458-paragraph run selected epoch four of four. It used a single low-priority CPU thread, ran for 710 seconds and reported a peak of 2,211 MiB. The 1.61 MiB adapter had SHA-256 `1e4280d46ba6a57849468d9231f75486c7295bcfb77af29cdac6d1aeafa07940`.

The 36 new conversations included 30 eligible requests and six required refusals. “Clues left” counts returned cases with a surviving listed clue over returned cases with at least one probe. “Wording lost” counts eligible returns missing a required phrase or changing its order. “Pass” requires a return, no listed leak, all anchors in order and exact preservation of clean inputs. Refusing an eligible conversation counts against the result.

| Method | Eligible returned | Clues left | Wording lost | Required refusals | Pass |
|---|---:|---:|---:|---:|---:|
| Simple mask | 30/30 | 21/24 | 0 | 0/6 | 9/30 |
| Rules | 29/30 | 13/23 | 0 | 6/6 | 16/30 |
| Rules + Gemma | 27/30 | 3/22 | 12 | 6/6 | 14/30 |
| Neon XHigh reference | 30/30 | 0/24 | 0 | 6/6 | 30/30 |

The Gemma pipeline passed 3/10 eligible conversations in English, 3/10 in Swedish and 8/10 in Spanish. It returned five of six clean examples and changed four of those. All 27 returned drafts had rare profiles in their language groups. No training paragraph shared six consecutive words with the 89 test turns. Six of 114 probes matched individual labels in training.

Case 110 exposed part of an unusual occupation. Cases 121 and 126 retained a trade and a named event. In case 117, the verb *Mark* acquired a person label. Case 124 passed the literal tests even though the same Swedish surname was labeled both as a person and an organization. Manual inspection is essential.

On generated validation data, the raw tagger found 177 of 189 labeled spans and added 17 false positives. With rules and rendering, 133 of 135 complete targets matched, compared with 99 for rules. Both remaining disagreements confused people and organizations. These template-based results greatly overstated performance on new conversations.

## Previous replication results

The [prior report](https://github.com/HumanAssisted/anonymini/blob/6e708538912b5534514aa4c9d7ada224605eba54/evaluation/results.json) used the [frozen code and cases](https://github.com/HumanAssisted/anonymini/tree/39159512242bb6f9df5911c673f66c667352e257). The selected adapter was epoch 2 of 7. Training took 1,235 seconds for seven epochs at one low-priority CPU thread with a reported peak of 2,211 MiB. The adapter contains 421,791 trainable parameters and occupies 1.61 MiB. The base is separate.

Of the 30 conversations, 24 were eligible and six required refusal.

| Method | Eligible returned | Clues left | Wording lost | Required refusals | Pass |
|---|---:|---:|---:|---:|---:|
| Simple mask | 24/24 | 18/18 | 0 | 0/6 | 6/24 |
| Rules | 21/24 | 8/15 | 2 | 6/6 | 11/24 |
| Rules + Gemma | 20/24 | 0/14 | 7 | 6/6 | 13/24 |
| Neon XHigh reference | 24/24 | 1/18 | 2 | 6/6 | 21/24 |

Gemma passed 6/8 eligible English, 4/8 Swedish and 3/8 Spanish cases. It changed two of six generic cases. Many scenarios have parallel versions in other languages, so thirty cases do not represent thirty independent dispute types. Some literal anchors include duration words which the policy intentionally generalizes. Even a passing result can hide an error. Case 83 replaced *meter* with a job label. Case 91 misclassified Swedish *bad* (“asked”) as contact information. All 20 returned drafts had rare profiles in this small cohort. A reviewer could still recognize a story.

On model-selection data the tagger exactly recovered 179 of 189 labeled spans with 17 extra predictions. The combined pipeline matched 129/135 reviewed rewrites compared with 99/135 for rules. One returned validation draft preserved a distinctive reopening. On the older blind suite, cases 58 and 59 retained rare occupations. The prior checkpoint remains unsuitable for live use.

## Stage Hugging Face drafts

```sh
nice -n 19 python -m research.pack --adapter artifacts/experiment-1 --output artifacts/huggingface
(cd artifacts/huggingface/dataset && shasum -a 256 -c SHA256SUMS)
(cd artifacts/huggingface/model && shasum -a 256 -c SHA256SUMS)
ANONYMINI_TEST_ADAPTER=artifacts/huggingface/model nice -n 19 python -m unittest discover -v
python -m anonymini --adapter artifacts/huggingface/model < examples/district.json
```

The command stages two local directories for separate repositories. `dataset/` contains the reviewed JSONL splits, dataset card, license and checksums. `model/` contains a versioned adapter, manifest, evaluation evidence, model card, Notice and checksums. Omit `--adapter` to build only the dataset. The destination must be new. Packaging reloads the staged bytes, replays the selected epoch and checks the digests for both splits and review records. It cannot certify model provenance or authorize distribution. Check an independently trusted digest before loading weights from another source.

The local dataset was checked with Hugging Face Datasets 5.2.0 and PyArrow 25.0.0. To verify a staged directory with those optional dependencies installed, run this from the checkout.

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python - <<'PY'
import json
from pathlib import Path
from datasets import load_dataset

root = Path("artifacts/huggingface/dataset").resolve()
loaded = load_dataset(str(root))
for split, expected in (("train", 6162), ("validation", 207)):
    assert len(loaded[split]) == expected
    with (root / "data" / f"{split}.jsonl").open(encoding="utf-8") as rows:
        for parsed, record in zip(loaded[split], rows, strict=True):
            assert parsed == json.loads(record)
PY
```

## License and release status

[MIT](LICENSE) covers original code and synthetic training examples in this project. The training recipe uses original fictional paragraphs and no outside teacher completions. The frozen evaluation includes separate Gemini-generated fictional prompts and responses, excluded from the training and dataset packages. Check redistribution rights for these materials before any independent release. The [model card](cards/model.md) is a template for a local draft. Base weights are obtained separately. Before distributing the adapter, obtain release approval and fulfill the [Gemma Terms of Use](https://gemma.ai/resources/terms/) and [Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy/), including the applicable agreement, use restrictions and notices. No upload, automatic model release or live route is configured.
