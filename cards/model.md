---
base_model: google/gemma-3-270m
license: gemma
language:
- en
- sv
- es
tags:
- lora
- de-identification
- token-classification
- research
---

# Anonymini Gemma 3 270M adapter

Local research draft for **fictional input only**. Always require separate review. This is a custom PyTorch word tagger for fictional adult conflict narratives. It produces spans. The accompanying code applies replacement and abstention policy over one conversation. Inference uses local files and copies unmarked wording verbatim.

In a fictional dispute, “my green suitcase with a brass compass in its handle”, “your bag” and “the one with the compass” can all become references to `[SUITCASE_1]`. Possessives stay visible. A single £1,250 becomes `[MONEY_THOUSANDS]`. Distinct offers in the same band receive local suffixes. A unique item may resolve across speakers. With two equally plausible suitcases, “the suitcase” can remain ambiguous. When a detected description lacks a supported category, the program withholds the draft with `unsupported_detail`. Missed spans can still expose identifying information. Pronouns normally remain as written. A separate deterministic resolver assigns local references. The Gemma fit uses only the reviewed paragraph spans. The separate coreference, privacy, objects, roles, bindings and disputes configurations were excluded from this fit.

**Release on hold.** Further testing, review of provider terms and redistribution rights, and explicit release approval are pending. Keep this draft local.

## Recipe and files

The base is [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m), revision `9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1`. We trained {{parameters}} parameters, including rank-8 LoRA on query and value projections in the final three layers, a projection, a bidirectional GRU and a BIO classification head. The encoder supplies middle and final states. The optimizer was AdamW, with cosine decay and initial rates of 0.0003 for LoRA and 0.002 for the classifier. The fit used {{epochs}} epochs on {{training_count}} reviewed fictional paragraphs with a CPU thread limit of {{threads}} and selected epoch {{selected}} by averaging exact-span F2 across validation languages on {{validation_count}} paragraphs.

`adapter.safetensors` contains newly trained parameters only. `adapter.json` binds compatible runtime versions, label order, data digests, training history and checksum. Obtain the base separately under Google's terms. Use the matching [anonymini code](https://github.com/HumanAssisted/anonymini/tree/{{code}}) and run `python -m anonymini --adapter /path/to/this/directory --expected-sha256 {{artifact}} < examples/city.json` locally. An AutoModel pipeline alone cannot run this task.

Use the adapter only with the versioned anonymini loader. The file format is `anonymini-gemma3-bio-v1`. The combined code digest for the recorded run is `{{implementation}}`. The source commit and individual Python file checksums are in `evaluation.json`. The file `dataset.json` records the companion dataset inventory, review record and fit digests. Check both `SHA256SUMS` inventories. Paired verification with `research.verify --dataset` is for an expanded edition. Changes to the renderer, eligibility screens or scoring logic can change the result even with identical weights. The SHA-256 digest of `adapter.safetensors` is `{{artifact}}`. Check the value against a separately trusted copy, in addition to the included checksums. If the model is unqualified or cannot load, disable the route. An operator can explicitly restore a previously qualified reference outside this package.

## Evaluation

The [first semantic comparison](https://github.com/HumanAssisted/anonymini/blob/0b3434f6988ece894015e7d6032273024eafde87/evaluation/results.json) measured the project checkpoint before the follow-up rule changes. It matched 34/36 exact results on new fictional examples, compared with 33/36 for the prior checkpoint and 29/36 for rules alone. It matched 17/18 sequences of reference labels. A backpack and a later reference to a bag were left unlinked. A Swedish instrument case description retained its last word. The same assistant wrote the exercises and the training examples.

The rules were then revised and both checkpoints were replayed. With the project checkpoint the combined pipeline matched all 36 known examples on replay. The evaluation in this directory includes the results for the actual packaged weights. A refit may differ. It matched {{utility_exact}}/72 development examples, including {{reference_exact}}/30 sequences of reference labels across turns. It matched {{dialogue_exact}}/24 whole validation dialogues and {{dialogue_labels}}/24 label sequences. The rules alone reproduce all 24 validation dialogues. The reference check cannot measure unspoken links or prove that a pronoun was understood.

The table below covers a different test of 90 previously studied conversations. With the final rules the current project adapter passed 61/72 eligible cases and the previous adapter passed 58/72. The latter withheld seven cases because it supplied descriptions without a supported category. The current adapter returned more eligible cases but lost required words in three instead of one. The results include refused cases in the denominator. The earlier replication test still flags one match with a company-name fragment that also denotes a common material. No tally of literal matches can establish anonymity.

On replay with this adapter the pipeline abstained on {{abstained}} of {{total}} conversations. It returned {{returned_eligible}} of {{eligible}} eligible drafts. Of {{returned_probe_cases}} returned drafts with listed recognition probes, {{exposed_cases}} retained at least one probe. Among eligible returns, {{anchor_error}} failed a selected wording check. Of {{must_reject}} required refusals, {{correct_reject}} were refused and {{unsafe_return}} were returned.

The 24 paired tests use 48 conversations to check whether a word is a name or has an everyday meaning. A pair passes only if the name case passes and the ordinary conversation stays unchanged. Another 24 conversations cover rare occupations, events and elaborate descriptions near a complaint. Separate sessions of the Gemini Neon XHigh family authored the cases and provided the fixed reference responses. The common model family could favor the reference. No comparison responses were used for fitting or checkpoint selection.

{{comparison}}

“Clues left” counts returned conversations with a surviving listed clue over returns that were probed. “Wording lost” counts failures of the ordered phrase check among all eligible returns. “People consistent” requires the expected pattern of named people in each turn of a designated case. A joint pass requires an eligible return that passes every applicable check, including exact preservation of ordinary controls. The report also gives the number of returned cases free of listed clues over **all** cases with probes. The sample is small, synthetic and clustered by author. The intervals are descriptive only.

## Limits

The string checks can miss unlisted details, paraphrases and changes in meaning. For example, the first test found a specialized trade beside a hidden employer and a masked description that left part of a property recognizable. An unremarkable sentence can identify a participant who knows what happened. Some edits also obscure the cause of a complaint or misidentify an actor. The input screen can miss unsafe views. The training data are short, template-heavy and reviewed by the same assistant that prepared them. The program takes caller-declared English, Swedish and Spanish, one paragraph per turn, and supports a limited set of scripts and lengths. It cannot verify age, authority to share, consent, legal effect or anonymity. Keep originals and drafts under the same access controls. No language is qualified for use with real data.

## Distribution status

This is a modified model component trained by the anonymini project. No Google base weights are included. This directory is a local staging draft. Before any distribution, resolve the [Gemma Terms of Use](https://gemma.ai/resources/terms/) and [Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy/), supply the applicable agreement, notices and enforceable usage terms, confirm training and evaluation rights, and obtain release approval. No release or certification is implied.
