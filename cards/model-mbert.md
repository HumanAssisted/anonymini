---
base_model: google-bert/bert-base-multilingual-cased
license: apache-2.0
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

# Anonymini multilingual BERT adapter

Local draft pending testing and release approval. Use fictional examples only. An output may identify someone, change a fact or link the wrong belongings. A reviewer must check both the residual clues and the meaning of the whole conversation.

The [matching checkout](https://github.com/HumanAssisted/anonymini/tree/{{code}}) loads the adapter on CPU. A word classifier proposes spans within a paragraph. Rules and a renderer decide how to generalize, preserve wording and relate people, items and payments across turns of one view. The model cannot generate free text. If the runner withholds the view, keep the entire input and any draft out of training. No decision here authorizes access, sharing or training.

**Release on hold.** Further testing, review of provider terms and redistribution rights, and explicit release approval are pending. Keep this draft local.

## What is included

The [multilingual BERT cased base](https://huggingface.co/google-bert/bert-base-multilingual-cased/tree/{{base_revision}}) and WordPiece tokenizer are obtained separately from Google. The CPU loader verifies their exact bytes and uses 177,262,848 parameters in the embedding and encoder layers. The base and this adapter are licensed under Apache 2.0. See `LICENSE` and `NOTICE`.

The adapter contains {{parameters}} newly trained parameters. Rank-8 LoRA updates the query and value projections of the final three blocks. A projection, bidirectional GRU and classifier use intermediate and final states to label words in 15 span categories. Windows are bounded. Unsupported input is withheld. This custom adapter requires Anonymini, including the matching label order and policy.

The default expanded training split contains 12,906 fictional paragraphs and {{spans}} reviewed spans in English, Swedish and Spanish. Codex wrote and checked the examples. The separate coreference, privacy, objects, roles, bindings and disputes configurations were excluded from this fit. Training used one CPU thread, seed 1729, batch size eight, AdamW and cosine decay. Initial learning rates were 0.0003 for LoRA and 0.002 for the classifier and projection layers. Epoch {{selected}} of four was selected by mean validation F2 across the three languages with ties broken by fewer edits of clean paragraphs and then the earlier epoch.

The format is `anonymini-mbert-cased-bio-v1`. The SHA-256 of `adapter.safetensors` is `{{artifact}}`. Check against an independent trusted copy. `adapter.json` contains the fit history and input digests. `evaluation.json` records the reloaded adapter's results, source revision and implementation digest `{{implementation}}`. The results use the key `mbert` for this detector with the rules.

`SHA256SUMS` lists this draft's files. The companion `dataset.json` identifies the dataset inventory, the `review.json` decision record and the default training and validation digests. Paired verification rebuilds the expanded data from the matching source, compares each dataset file, checks the inventory and checks training and validation digests, both original review digests and the supplemental training review and source files against the loaded manifest. The separate checksum commands also cover the model card, evaluation and notices. It cannot establish how someone obtained the weights.

The paired check compares the training recipe, the training code recorded by the fit and the validation history before loading the base. It rechecks the dataset link against the loaded adapter. The checksum lists need a trusted source.

## Replay offline

Obtain the base revision `{{base_revision}}` and install the model extras from the matching checkout. Use Python 3.11 and set `ANONYMINI_BASE_MBERT` to the pinned snapshot. Set `ADAPTER` and `DATASET` to the model and expanded dataset directories. Use regular local copies of both directories. Hub cache snapshots with symbolic links fail verification. Check both checksum lists against a trusted copy before using them. Run the following offline. On Linux with GNU coreutils you can use `sha256sum -c SHA256SUMS` in each directory in place of `shasum -a 256 -c SHA256SUMS`.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$ADAPTER" && shasum -a 256 -c SHA256SUMS)
(cd "$DATASET" && shasum -a 256 -c SHA256SUMS)
python -m research.verify --dataset "$DATASET" --size mbert --adapter "$ADAPTER" \
  --expected-sha256 {{artifact}} --show
python -m research.infer --size mbert --adapter "$ADAPTER" \
  --expected-sha256 {{artifact}} < examples/city.json
```

The verifier exits with code 1 for a mismatch against a fictional example. Check each failure. Keep the original and every draft under the same access controls.

Python replay requires Python 3.11 with Unicode 14.0.0. The CPU targets are macOS and Linux on ARM64 (`arm64` or `aarch64`) and `x86_64`. No GPU is required. Measure cold startup separately from repeat requests. Reading and checking the base can dominate startup. CPU architecture, numerical libraries, thread limits and text length affect response time. This draft carries no latency guarantee for a particular host.

### Rust on Linux or macOS

Use Rust 1.88 or newer in the matching checkout. The experimental CPU runner reads local weights without Python. Verify `ANONYMINI_BASE_MBERT`, `ADAPTER` and the expected digest independently. A caller can use `Anonymizer::load_for` once and call `review` separately on each view. Withhold the entire view on refusal. Treat output as sensitive. Keep input and output out of logs.

The default build uses Accelerate on macOS and the portable CPU backend on Linux. To use a separately installed OpenBLAS on Linux, add `--no-default-features --features openblas` to the build. Keep the thread limits in effect before starting the process.

```sh
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
cargo build --release --locked --manifest-path rust/Cargo.toml
./rust/target/release/anonymini --size mbert --base "$ANONYMINI_BASE_MBERT" \
  --adapter "$ADAPTER" --expected-sha256 {{artifact}} < examples/city.json
```

Allow about 0.7 GiB for the resident encoder weights plus the tokenizer, adapter, buffers and host. A busy worker reports `busy`. Retry later with the same input under the same access controls. If a worker reports `SlotStatus::Unavailable`, withhold the view, verify the files and load a new worker. Restart the process if the shared math backend failed.

## Limits and measurements

The tagger matched every labeled span on {{exact_spans}} of 207 validation paragraphs. Language macro F2 was {{macro_f2}}. The full pipeline matched {{exact_text}} of 207 target texts and the reference label sequences in {{coreference}} of 24 known dialogues. These are short, synthetic development examples. Templates repeat. A label match cannot prove that a person would be unrecognizable.

This older development comparison includes 72 eligible conversations and 18 required refusals. The reference family helped author the examples. The instructions and tests differ from the [first-pass comparison](https://github.com/HumanAssisted/anonymini/tree/{{code}}#first-pass-frontier-comparison), which did not include this detector.

{{comparison}}

A clue is a listed fragment that survived in the draft. Wording loss tracks selected phrases. The checks miss paraphrases and unlisted details. A joint pass here requires returning an eligible example and satisfying all applicable checks. The checks cannot certify privacy or replace human review.
