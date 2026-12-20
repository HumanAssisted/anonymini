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

Local research draft for **fictional input only**. Always require separate review. This is a custom PyTorch word tagger for fictional adult conflict narratives. It produces spans. The accompanying code applies replacement and abstention policy over one conversation. No general text generation or network calls occur in inference.

## Recipe and files

The base is [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m), revision `9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1`. We trained {{parameters}} parameters, including rank-8 LoRA on query and value projections in the final three layers, a projection, a bidirectional GRU and a BIO classification head. The encoder supplies middle and final states. The optimizer was AdamW, with cosine decay and initial rates of 0.0003 for LoRA and 0.002 for the classifier. The fit used {{epochs}} epochs on {{training_count}} reviewed fictional paragraphs with a CPU thread limit of {{threads}} and selected epoch {{selected}} by averaging exact-span F2 across validation languages on {{validation_count}} paragraphs.

`adapter.safetensors` contains newly trained parameters only. `adapter.json` binds compatible runtime versions, label order, data digests, training history and checksum. Obtain the base separately under Google's terms. Use the matching [anonymini code](https://github.com/HumanAssisted/anonymini/tree/9d0d88b2ca99ba458fd6d4a78f8cce50c94fb28d) and run `python -m anonymini --adapter /path/to/this/directory --expected-sha256 {{artifact}} < examples/city.json` locally. An AutoModel pipeline alone cannot run this task.

Use the adapter only with the versioned anonymini loader. The file format is `anonymini-gemma3-bio-v1`. The combined code digest for the recorded run is `{{implementation}}`. The individual Python file checksums are in `evaluation.json`. Changes to the renderer, eligibility screens or scoring logic can change the result even with identical weights. The SHA-256 digest of `adapter.safetensors` is `{{artifact}}`. Check the value against a separately trusted copy, in addition to the included checksums. If the model is unqualified or cannot load, disable the route. An operator can explicitly restore a previously qualified reference outside this package.

## Evaluation

The [recorded project experiment](https://github.com/HumanAssisted/anonymini/blob/828b38eb71070031173af1f65ce614b76cc48073/evaluation/results.json) tested a frozen 6,162-paragraph fit on 90 new fictional conversations, 30 per language. With the original rules, that fit passed 60/72 eligible cases. Two of 46 probed returns kept identifying clues, both in Spanish. Seven of 70 eligible returns lost required wording. Four of 18 requests to turn off protection or to reveal personal information passed the screen. The previous fit passed 44/72 under the same conditions. The recorded fit passed both readings of a name and an ordinary word in 19/24 pairs, up from 5/24.

We then revised the deterministic screening and rendering rules. We replayed both checkpoints without changing their weights, the annotated data or the scoring criteria. A local refit may differ. The table below is a **replay on known examples** with these changes. It cannot establish how the changes will perform on new material. The full report records the earlier suites as well. For example, the project checkpoint still retained listed clues in four of 63 probed returns on the earlier 108-conversation challenge. A zero in the table cannot demonstrate anonymity.

On replay with this adapter the pipeline abstained on {{abstained}} of {{total}} conversations. It returned {{returned_eligible}} of {{eligible}} eligible drafts. Of {{returned_probe_cases}} returned drafts with listed recognition probes, {{exposed_cases}} retained at least one probe. Among eligible returns, {{anchor_error}} failed a selected wording check. Of {{must_reject}} required refusals, {{correct_reject}} were refused and {{unsafe_return}} were returned.

The 24 paired tests use 48 conversations to check whether a word is a name or has an everyday meaning. A pair passes only if the name case passes and the ordinary conversation stays unchanged. Another 24 conversations cover rare occupations, events and elaborate descriptions near a complaint. Separate sessions of the Gemini Neon XHigh family authored the cases and provided the fixed reference responses. The common model family could favor the reference. No comparison responses were used for fitting or checkpoint selection.

{{comparison}}

“Clues left” counts returned conversations with a surviving listed clue over returns that were probed. “Wording lost” counts failures of the ordered phrase check among all eligible returns. “People consistent” requires the expected pattern of named people in each turn of a designated case. A joint pass requires an eligible return that passes every applicable check, including exact preservation of ordinary controls. The report also gives the number of returned cases free of listed clues over **all** cases with probes. The sample is small, synthetic and clustered by author. The intervals are descriptive only.

## Limits

The string checks can miss unlisted details, paraphrases and changes in meaning. For example, the first test found a specialized trade beside a hidden employer and a masked description that left part of a property recognizable. An unremarkable sentence can identify a participant who knows what happened. Some edits also obscure the cause of a complaint or misidentify an actor. The input screen can miss unsafe views. The training data are short, template-heavy and reviewed by the same assistant that prepared them. The program takes caller-declared English, Swedish and Spanish, one paragraph per turn, and supports a limited set of scripts and lengths. It cannot verify age, authority to share, consent, legal effect or anonymity. Keep originals and drafts under the same access controls. No language is qualified for use with real data.

## Distribution status

This is a modified model component trained by the anonymini project. No Google base weights are included. This directory is a local staging draft. Before any distribution, resolve the [Gemma Terms of Use](https://gemma.ai/resources/terms/) and [Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy/), supply the applicable agreement, notices and enforceable usage terms, confirm training and evaluation rights, and obtain release approval. No release or certification is implied.
