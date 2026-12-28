---
base_model: google/gemma-4-E2B-it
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

# Anonymini Gemma 4 E2B-it adapter

Local Hugging Face draft, pending further testing and release approval. Test only with fiction. A returned draft can disclose identifying details and needs review.

The model marks words in a paragraph. The [Anonymini code](https://github.com/HumanAssisted/anonymini/tree/{{code}}) combines those marks with deterministic checks, assigns references within a conversation and either generalizes the identified details or withholds the entire draft. A returned result keeps the remaining text. It can preserve “the suitcase” when two people could mean different items. A clear reference to one previously described suitcase can become `[SUITCASE_1]`. A payment of £1,250 can become `[MONEY_THOUSANDS]`. A change in currency, owner or amount can matter to an agreement, so a reviewer should check what context the rewrite lost.

**Release on hold.** Further testing, review of provider terms and redistribution rights, and explicit release approval are pending. Keep this draft local.

## Files and method

We adapted the text network of [Google DeepMind's Gemma 4 E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/{{base_revision}}), revision `{{base_revision}}`. Google distributes the base model and tokenizer separately under Apache 2.0. See the accompanying `LICENSE` and `NOTICE`. This Apache 2.0 adapter (copyright 2026 HumanAssisted) contains {{parameters}} newly trained parameters. It adds rank-8 LoRA to the query and output projections in text layers 32 to 34, and uses intermediate and final hidden states, a projection, a bidirectional GRU and a word classifier for 15 span types. It labels input text without generating prose. Use the pinned Gemma 4 loader in Python or select `--size e2b` in Rust.

Google lists [2.3 billion effective and 5.1 billion total parameters](https://gemma.ai/models/gemma-4/model-card/) for E2B. The pinned base weights occupy 10,246,621,918 bytes (9.54 GiB) on disk, including the unused vision and audio towers. Training and inference use the text network. The Python research loader reads frozen prefix layers and selected embedding rows from disk. Use a trusted, immutable base directory throughout the run. The Rust worker keeps the dense text weights resident and verifies the selected rows as it reads them.

The training split contains 12,906 fictional paragraphs in English, Swedish and Spanish, with {{spans}} reviewed spans. Codex authored and reviewed the synthetic material. See the [data generator and review records](https://github.com/HumanAssisted/anonymini/tree/{{code}}/research). The separate coreference, privacy, objects, roles, bindings and disputes configurations were excluded from this fit. The rules handle references across turns. The model was fit on one CPU thread with seed 1729 in batches of eight, with AdamW and cosine decay, starting at 0.0003 for LoRA and 0.002 for the head. Epoch {{selected}} of four had the highest validation macro F2, with ties broken by fewer over-edits and then by earlier epoch.

The adapter format is `anonymini-gemma4-e2b-bio-v1`. `adapter.safetensors` contains only trainable tensors. Its SHA-256 is `{{artifact}}`. Check this against an independent trusted copy. `adapter.json` records the training history, input digests, label order and runtime versions. `evaluation.json` includes the reloaded adapter's scores and the checksums of the Python files for the experiment. The combined implementation digest is `{{implementation}}`.

`SHA256SUMS` lists this draft's files. The companion `dataset.json` identifies the dataset inventory, the `review.json` decision record and the default training and validation digests. Paired verification rebuilds the expanded data from the matching source, compares each dataset file, checks the inventory and checks training and validation digests, both original review digests and the supplemental training review and source files against the loaded manifest. The separate checksum commands also cover the model card, evaluation and notices. It cannot establish how someone obtained the weights.

The paired check compares the training recipe, the training code recorded by the fit and the validation history before loading the base. It rechecks the dataset link against the loaded adapter. The checksum lists need a trusted source.

## Replay locally

Obtain the pinned base and install the model extras as described in the [matching checkout](https://github.com/HumanAssisted/anonymini/tree/{{code}}). Use Python 3.11. Set `ANONYMINI_BASE_E2B` to the verified snapshot if it is outside the default local cache. In that checkout, set `ADAPTER` and `DATASET` to the model and expanded dataset directories. Use regular local copies of both directories. Hub cache snapshots with symbolic links fail verification. Check both checksum lists against a trusted copy before using them. Run the following offline. On Linux with GNU coreutils you can use `sha256sum -c SHA256SUMS` in each directory in place of `shasum -a 256 -c SHA256SUMS`.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$ADAPTER" && shasum -a 256 -c SHA256SUMS)
(cd "$DATASET" && shasum -a 256 -c SHA256SUMS)
python -m research.verify --dataset "$DATASET" --size e2b --adapter "$ADAPTER" \
  --expected-sha256 {{artifact}} --show
python -m research.infer --size e2b --adapter "$ADAPTER" \
  --expected-sha256 {{artifact}} < examples/city.json
```

The verifier compares fictional examples with intended rewrites and refusals. It reports disagreements and exits with code 1 for a mismatch. A match on these known examples does not certify safety. A new training run can produce a different digest or a different decision.

Python replay requires Python 3.11 with Unicode 14.0.0. The CPU targets are macOS and Linux on ARM64 (`arm64` or `aarch64`) and `x86_64`. No GPU is required. Measure cold startup separately from repeat requests. Reading and checking the base can dominate startup. CPU architecture, numerical libraries, thread limits and text length affect response time. This draft carries no latency guarantee for a particular host.

### Rust on Linux or macOS

The [Rust runner](https://github.com/HumanAssisted/anonymini/tree/{{code}}/rust) reads the same text checkpoint and adapter offline on CPU. It is experimental. Build from the matching checkout with Rust 1.88 or newer. In the following example, `ADAPTER` is the directory containing `adapter.safetensors`. `ANONYMINI_BASE_E2B` must point to the pinned local snapshot. Verify both directories and the expected digest independently.

```sh
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
cargo build --release --locked --manifest-path rust/Cargo.toml
./rust/target/release/anonymini --size e2b --base "$ANONYMINI_BASE_E2B" \
  --adapter "$ADAPTER" --expected-sha256 {{artifact}} < examples/city.json
```

The default build uses Accelerate on macOS and the portable CPU backend on Linux. To use a separately installed OpenBLAS on Linux, add `--no-default-features --features openblas` to the build. Keep the thread limits in effect before starting the process.

Allow about 3.5 GiB for resident dense weights in Rust plus memory for the tokenizer, the adapter, buffers and the host. The runner checks the full base on startup and reads selected embedding rows from that file during inference. Keep it immutable. A busy worker reports `busy`. Retry later under the same access controls. A read or integrity failure during inference can put the worker in `SlotStatus::Unavailable`. Withhold the request, check the pinned files and load a new worker. Restart the process if the shared math backend failed. A host can use `Anonymizer::load_for` once and call `review` for each isolated view. Treat every output as sensitive. On refusal, withhold the entire view. Avoid logging the input or draft.

## What was measured

The tagger matched every labeled span on {{exact_spans}} of 207 validation paragraphs, with equal-weight language macro F2 of {{macro_f2}}. After merging rules and rendering, {{exact_text}} of 207 rewrites matched the intended text exactly. The combined system matched the label sequences of {{coreference}} of 24 known validation dialogues. These measurements share the training author's assumptions. They cannot establish correct resolution of ambiguous pronouns.

This table replays an **older development test** with 72 eligible conversations and 18 required refusals. The reference family also helped author this test. Its older instructions differed from the current comparison, including what counted as sufficient detail. Use the [separate first-pass comparison](https://github.com/HumanAssisted/anonymini/tree/{{code}}#first-pass-frontier-comparison) for the protocol on fresh scenarios.

{{comparison}}

A clue is a listed recognition fragment that survived in a probed draft. Wording loss means a selected phrase did not survive in the expected order. A joint pass requires a returned eligible case to pass every applicable check. People consistency tests the expected pattern of references across turns. These checks miss paraphrases and clues outside their lists. A result can pass while an acquaintance still recognizes a person. Conversely, a safe alternative can fail a wording check.

The training material is short and template-heavy. The filters can miss indirect details, merge distinct actors, infer the wrong owner, change a material fact or withhold a usable case. No language has been qualified for real conversations. Keep original and rewritten material under the same access controls. This work cannot establish consent, authority to share, training eligibility or anonymity.
