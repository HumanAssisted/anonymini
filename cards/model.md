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

`adapter.safetensors` contains newly trained parameters only. `adapter.json` binds compatible runtime versions, label order, data digests, training history and checksum. Obtain the base separately under Google's terms. Use the matching [anonymini code](https://github.com/HumanAssisted/anonymini/tree/c869e8309720794b49eca62bc292e485bbc4e532) and run `python -m anonymini --adapter /path/to/this/directory --expected-sha256 {{artifact}} < examples/city.json` locally. An AutoModel pipeline alone cannot run this task.

Use the adapter only with the versioned anonymini loader. The file format is `anonymini-gemma3-bio-v1`. The combined code digest for the recorded run is `{{implementation}}`. The individual Python file checksums are in `evaluation.json`. Changes to the renderer, eligibility screens or scoring logic can change the result even with identical weights. The SHA-256 digest of `adapter.safetensors` is `{{artifact}}`. Check the value against a separately trusted copy, in addition to the included checksums. If the model is unqualified or cannot load, disable the route. An operator can explicitly restore a previously qualified reference outside this package.

## Evaluation

On a replay after correcting disclosure screening and the article check, for the {{total}}-case fictional challenge (36 conversations per language) the pipeline abstained on {{abstained}} and returned {{returned_eligible}} of {{eligible}} eligible drafts. Of {{returned_probe_cases}} returned drafts with listed recognition probes, {{exposed_cases}} retained a probe. Among eligible returns, {{anchor_error}} failed a selected wording check. An eligible refusal counts against coverage. The reference and independent case author used separate sessions of the same Gemini Neon XHigh family. They saw no private data. Of {{must_reject}} required refusals, {{correct_reject}} were refused and {{unsafe_return}} were returned. The four older suites are regression tests. See `evaluation.json` for denominators, language breakdowns and failure IDs. These are limited string checks. An unchanged letter, a distinctive story, repeated phrasing or a combination of harmless facts can still identify someone. Screening can miss unsafe views. Declared language, size and script checks limit what the adapter can process. Words that look like names can be over-masked. No language or model is qualified for live anonymization.

{{comparison}}

“Clues left” counts returned conversations with a surviving listed clue over returns that were probed. “Wording lost” counts failures of the ordered phrase check among all eligible returns. “People consistent” requires the expected pattern of named people in each turn of a designated case. A joint pass requires an eligible return that passes every applicable check, including exact preservation of ordinary controls. The report also gives the number of returned cases free of listed clues over **all** cases with probes. The sample is small, synthetic and clustered by author. The intervals are descriptive only.

## Distribution status

This is a modified model component trained by the anonymini project. No Google base weights are included. This directory is a local staging draft. Before any distribution, resolve the [Gemma Terms of Use](https://gemma.ai/resources/terms/) and [Prohibited Use Policy](https://gemma.ai/resources/prohibited_use_policy/), supply the applicable agreement, notices and enforceable usage terms, confirm training and evaluation rights, and obtain release approval. No release or certification is implied.
