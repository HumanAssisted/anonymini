//! Pinned Gemma and multilingual BERT word taggers. All intermediate
//! activations, offsets and predictions are local to a single call.
mod gemma;
mod gemma4;
mod head;
mod mbert;
mod weights;

use crate::{
    Checked,
    schema::{KINDS, MAX_TOKENS, Span, checked, is_letter, is_word},
};
use gemma::{Block, Norm, Rotary};
use head::Classifier;
use ndarray::{Array2, Axis, Slice};
use safetensors::Dtype;
use std::collections::VecDeque;
use std::path::Path;
use tokenizers::Tokenizer;
use weights::Weights;

const VOCAB: usize = 262_144;
const WIDTH: usize = 640;
const LAYERS: usize = 18;
const TAP: usize = 10;

pub(crate) struct Tagger {
    tokenizer: Tokenizer,
    classifier: Classifier,
    encoder: Encoder,
}

enum Encoder {
    Small(Box<Small>),
    E2b(Box<gemma4::Model>),
    Mbert(Box<mbert::Model>),
}

struct Small {
    embedding: Vec<u8>,
    local: Rotary,
    global: Rotary,
    blocks: Vec<Block>,
    norm: Norm,
}

struct Input<'a> {
    text: &'a str,
    ids: Vec<u32>,
    words: Vec<Word>,
}

struct Word {
    start: usize,
    end: usize,
    column: usize,
    shape: [bool; 5],
}

fn valid_partition(tokens: usize, paragraphs: &[std::ops::Range<usize>]) -> bool {
    let mut end = 0;
    for part in paragraphs {
        if part.start != end || part.is_empty() || part.end > tokens {
            return false;
        }
        end = part.end;
    }
    tokens != 0 && end == tokens
}

fn word_shape(text: &str, start: usize, end: usize) -> [bool; 5] {
    let part = &text[start..end];
    let mut upper = true;
    let mut title = true;
    let mut cased = false;
    let mut previous = false;
    for c in part.chars() {
        if c.is_uppercase() {
            title &= !previous;
            previous = true;
        } else if c.is_lowercase() {
            title &= previous;
            upper = false;
            previous = true;
        } else {
            previous = false;
        }
        cased |= previous;
    }
    [
        upper && cased,
        title && cased,
        part.chars().all(|c| c.is_ascii_digit()),
        part.chars().all(is_letter),
        start == 0 || text[..start].ends_with(char::is_whitespace),
    ]
}

fn align(text: &str, pieces: &[(usize, usize)]) -> Checked<Vec<Word>> {
    let mut chars = text.char_indices().peekable();
    let mut words = Vec::new();
    while let Some((start, ch)) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        if is_word(ch) {
            while chars.next_if(|(_, c)| is_word(*c)).is_some() {}
        }
        let end = chars.peek().map_or(text.len(), |p| p.0);
        if words.len() >= MAX_TOKENS {
            return Err("size");
        }
        words.push(Word {
            start,
            end,
            column: 0,
            shape: word_shape(text, start, end),
        });
    }
    if words.is_empty() {
        return Err("size");
    }
    let mut j = 0;
    for word in &mut words {
        while j < pieces.len() && pieces[j].1 < word.end {
            j += 1;
        }
        if j >= pieces.len() || pieces[j].0 >= word.end {
            return Err("alignment");
        }
        word.column = j;
    }
    Ok(words)
}

fn decode(text: &str, words: &[Word], logits: &Array2<f32>) -> Checked<Vec<Span>> {
    let mut spans: Vec<Span> = Vec::new();
    let mut inside = false;
    for (word, row) in words.iter().zip(logits.rows()) {
        let mut index = 0;
        for (j, &score) in row.iter().enumerate() {
            if score > row[index] {
                index = j;
            }
        }
        if index != 0 {
            let kind = KINDS[(index - 1) / 2];
            if index % 2 == 0
                && inside
                && let Some(last) = spans.last_mut()
                && last.kind == kind
            {
                last.end = word.end;
            } else {
                spans.push(Span::new(word.start, word.end, kind));
            }
        }
        inside = index != 0;
    }
    checked(text, &spans)?;
    Ok(spans)
}

// A serial OpenBLAS build may lack USE_LOCKING. Protect calls made by this
// library across workers for inference. COLD separately bounds one-off loads.
// Hosts making their own BLAS calls must use a thread-safe distribution.
#[cfg(all(target_os = "linux", feature = "openblas"))]
static BLAS: super::Gate = super::Gate::new();

/// Borrow this token for every batch of the same view. The closure cannot
/// return a borrowed token or release the shared slot between batches.
pub(super) struct Execution(());

pub(super) fn with_blas<T>(run: impl FnOnce(&Execution) -> Checked<T>) -> Checked<T> {
    #[cfg(all(target_os = "linux", feature = "openblas"))]
    {
        BLAS.run(|| run(&Execution(())))
    }
    #[cfg(not(all(target_os = "linux", feature = "openblas")))]
    {
        run(&Execution(()))
    }
}

pub(super) fn single_shot<T>(run: impl FnOnce() -> Checked<T>) -> Checked<T> {
    #[cfg(all(target_os = "linux", feature = "openblas"))]
    {
        // Skip a costly load if inference is already unavailable. Recheck
        // via with_blas after loading. Bound cold requests independently.
        static COLD: super::Gate = super::Gate::new();
        match backend_status() {
            crate::SlotStatus::Ready => {
                // Fresh model per call. An unwind during loading or rendering
                // cannot damage another request's model. Inference owns BLAS.
                let _load = COLD.reserve()?;
                run()
            }
            crate::SlotStatus::Busy => Err("busy"),
            crate::SlotStatus::Unavailable => Err("unavailable"),
        }
    }
    #[cfg(not(all(target_os = "linux", feature = "openblas")))]
    {
        run()
    }
}

pub(super) fn backend_status() -> crate::SlotStatus {
    #[cfg(all(target_os = "linux", feature = "openblas"))]
    {
        BLAS.status()
    }
    #[cfg(not(all(target_os = "linux", feature = "openblas")))]
    {
        crate::SlotStatus::Ready
    }
}

impl Small {
    fn forward(
        &self,
        ids: &[u32],
        paragraphs: &[std::ops::Range<usize>],
    ) -> Checked<(Array2<f32>, Array2<f32>)> {
        self.forward_layers(ids, paragraphs, self.blocks.iter())
    }

    fn forward_layers<'a>(
        &self,
        ids: &[u32],
        paragraphs: &[std::ops::Range<usize>],
        layers: impl Iterator<Item = &'a Block>,
    ) -> Checked<(Array2<f32>, Array2<f32>)> {
        let total = ids.len();
        if total > MAX_TOKENS
            || !valid_partition(total, paragraphs)
            || paragraphs.iter().any(|part| ids[part.start] != 2)
            || ids
                .iter()
                .any(|&id| id as usize >= self.embedding.len() / (WIDTH * 2))
        {
            return Err("alignment");
        }
        let mut state = Array2::<f32>::zeros((total, WIDTH));
        let scale = (WIDTH as f32).sqrt();
        for (mut row, &id) in state.outer_iter_mut().zip(ids) {
            let offset = id as usize * WIDTH * 2;
            for (v, pair) in row.iter_mut().zip(
                self.embedding[offset..offset + 2 * WIDTH]
                    .as_chunks::<2>()
                    .0,
            ) {
                *v = weights::bf16(pair) * scale;
            }
        }
        let mut work = gemma::Workspace::new(total);
        let mut mid = None;
        for (i, block) in layers.enumerate() {
            let rotary = if i % 6 == 5 {
                &self.global
            } else {
                &self.local
            };
            block.forward(&mut state, rotary, paragraphs, &mut work);
            if i + 1 == TAP {
                mid = Some(state.clone());
            }
        }
        self.norm.apply(&mut state);
        let mid = mid.ok_or("model")?;
        Ok((mid, state))
    }
}

impl Tagger {
    pub(crate) fn failed(&self) -> bool {
        matches!(&self.encoder, Encoder::E2b(graph) if graph.failed())
    }

    pub(crate) fn for_architecture(
        architecture: crate::Architecture,
        base: &Path,
        adapter: &Path,
        pin: &str,
    ) -> Checked<Self> {
        match architecture {
            crate::Architecture::Gemma3Small => Self::load(base, adapter, pin),
            crate::Architecture::MultilingualBert => {
                let bytes = weights::adapter(adapter, pin)?;
                let params =
                    Weights::new(&bytes, Dtype::F32, 24).map_err(|_| "incompatible_adapter")?;
                let classifier =
                    Classifier::load(&params, mbert::WIDTH).map_err(|_| "incompatible_adapter")?;
                let updates = mbert::Updates::load(&params).map_err(|_| "incompatible_adapter")?;
                drop(params);
                drop(bytes);
                let tokenizer = mbert::tokenizer(base).map_err(|_| "base_checkpoint")?;
                let model = mbert::Model::load(base, updates).map_err(|_| "base_checkpoint")?;
                Ok(Self {
                    tokenizer,
                    classifier,
                    encoder: Encoder::Mbert(Box::new(model)),
                })
            }
            crate::Architecture::Gemma4E2b => {
                let bytes = weights::bounded_adapter(adapter, pin, 4 * 1024 * 1024)?;
                let params =
                    Weights::new(&bytes, Dtype::F32, 24).map_err(|_| "incompatible_adapter")?;
                let classifier =
                    Classifier::load(&params, gemma4::WIDTH).map_err(|_| "incompatible_adapter")?;
                let updates = gemma4::Updates::load(&params).map_err(|_| "incompatible_adapter")?;
                drop(params);
                drop(bytes);
                let tokenizer = gemma4::tokenizer(base).map_err(|_| "base_checkpoint")?;
                let model = gemma4::Model::load(base, updates).map_err(|_| "base_checkpoint")?;
                Ok(Self {
                    tokenizer,
                    classifier,
                    encoder: Encoder::E2b(Box::new(model)),
                })
            }
        }
    }
    pub(crate) fn load(base: &Path, adapter: &Path, pin: &str) -> Checked<Self> {
        let adapter_bytes = weights::adapter(adapter, pin)?;
        let params =
            Weights::new(&adapter_bytes, Dtype::F32, 24).map_err(|_| "incompatible_adapter")?;
        let classifier = Classifier::load(&params, WIDTH).map_err(|_| "incompatible_adapter")?;
        let updates = (0..LAYERS)
            .map(|i| gemma::Updates::load(&params, i))
            .collect::<Checked<Vec<_>>>()
            .map_err(|_| "incompatible_adapter")?;
        drop(params);
        drop(adapter_bytes);
        // Reject corrupt tokenizers before reading the much larger weights.
        // Keep the verified bytes so parsing cannot race a path change.
        let json = weights::small_tokenizer_bytes(base).map_err(|_| "base_checkpoint")?;
        let data = weights::base(base)?;
        let (blocks, norm, offset) = {
            let base = Weights::new(&data, Dtype::BF16, 236).map_err(|_| "base_checkpoint")?;
            let blocks = updates
                .into_iter()
                .enumerate()
                .map(|(i, layer)| Block::load(&base, layer, i))
                .collect::<Checked<Vec<_>>>()
                .map_err(|_| "base_checkpoint")?;
            let norm =
                Norm::load(&base, "model.norm.weight", WIDTH).map_err(|_| "base_checkpoint")?;
            (
                blocks,
                norm,
                base.embedding_offset(&data)
                    .map_err(|_| "base_checkpoint")?,
            )
        };
        // Finish large checkpoint conversions before building the tokenizer.
        let embedding = weights::embeddings(data, offset);
        let tokenizer = weights::parse_tokenizer(json).map_err(|_| "base_checkpoint")?;
        Ok(Self {
            tokenizer,
            classifier,
            encoder: Encoder::Small(Box::new(Small {
                embedding,
                local: Rotary::new(10_000.),
                global: Rotary::new(1_000_000.),
                blocks,
                norm,
            })),
        })
    }

    fn encode<'a>(&self, text: &'a str) -> Checked<Input<'a>> {
        let tokens = self.tokenizer.encode(text, true).map_err(|_| "model")?;
        let ids = tokens.get_ids();
        if ids.len() > MAX_TOKENS {
            return Err("size");
        }
        let valid = match &self.encoder {
            Encoder::Mbert(_) => mbert::valid_ids(ids),
            Encoder::Small(_) | Encoder::E2b(_) => {
                ids.first() == Some(&2) && ids.iter().all(|&id| (id as usize) < VOCAB)
            }
        };
        if !valid {
            return Err("alignment");
        }
        let words = align(text, tokens.get_offsets())?;
        Ok(Input {
            text,
            ids: ids.to_vec(),
            words,
        })
    }

    // Pack only complete paragraphs of this one pre-screened view. Bound
    // total token and attention storage to the same size as a single turn.
    // Preserve the order of refusals if a later paragraph is oversized.
    fn pack<'a>(
        inputs: &mut std::iter::Peekable<impl Iterator<Item = Checked<Input<'a>>>>,
        limit: usize,
    ) -> Checked<Vec<Input<'a>>> {
        let mut batch = Vec::new();
        let mut used = 0;
        // Keep at most one lookahead within this view. Defer any error until
        // earlier turns have passed the policy, exactly as in the serial path.
        while batch.len() < limit {
            match inputs.peek() {
                Some(Ok(input)) if used + input.ids.len() <= MAX_TOKENS => {
                    used += input.ids.len();
                    batch.push(inputs.next().ok_or("alignment")??);
                }
                Some(Err(reason)) if batch.is_empty() => return Err(*reason),
                _ => break,
            }
        }
        if batch.is_empty() {
            return Err("size");
        }
        Ok(batch)
    }

    fn forward(
        &self,
        batch: &[Input<'_>],
        _execution: &Execution,
    ) -> Checked<Vec<Checked<Array2<f32>>>> {
        let mut total = 0;
        let mut paragraphs = Vec::with_capacity(batch.len());
        for input in batch {
            let start = total;
            total += input.ids.len();
            paragraphs.push(start..total);
        }
        if total == 0 || total > MAX_TOKENS {
            return Err("size");
        }
        let ids: Vec<_> = batch
            .iter()
            .flat_map(|input| input.ids.iter().copied())
            .collect();
        let (mid, state) = match &self.encoder {
            Encoder::Small(graph) => graph.forward(&ids, &paragraphs)?,
            Encoder::E2b(graph) => graph.forward(&ids, &paragraphs)?,
            Encoder::Mbert(graph) => graph.forward(&ids, &paragraphs)?,
        };
        // A classifier failure in a later turn cannot preempt a policy
        // refusal in an earlier turn. The merge consumes these in order.
        Ok(batch
            .iter()
            .zip(paragraphs)
            .map(|(input, rows)| {
                let section = Slice::from(rows);
                self.classifier.logits(
                    mid.slice_axis(Axis(0), section),
                    state.slice_axis(Axis(0), section),
                    &input.words,
                )
            })
            .collect())
    }

    /// The merge policy consumes one paragraph at a time, in order. Keep
    /// prefetched predictions inside this call and discard them on any veto.
    pub(crate) fn detector<'a>(
        &'a self,
        view: &'a crate::View,
        execution: &'a Execution,
    ) -> impl FnMut(&str) -> Checked<Vec<Span>> + 'a {
        let mut inputs = view.turns.iter().map(|t| self.encode(&t.text)).peekable();
        let mut pending = VecDeque::new();
        move |text| {
            if pending.is_empty() {
                let batch = Self::pack(&mut inputs, crate::MAX_TURNS)?;
                let outputs = self.forward(&batch, execution)?;
                for (input, logits) in batch.into_iter().zip(outputs) {
                    pending.push_back((
                        input.text,
                        logits.and_then(|scores| decode(input.text, &input.words, &scores)),
                    ));
                }
            }
            match pending.pop_front() {
                Some((source, spans)) if source == text => spans,
                _ => Err("alignment"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", feature = "openblas"))]
    #[test]
    fn concurrent_blas_calls_abstain_even_across_instances() {
        let _run = crate::MODEL_TEST
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let review = |raw: &[u8]| crate::Anonymizer::review_once("missing", "missing", raw);
        let valid = include_bytes!("../../../examples/city.json");
        let rejected = include_bytes!("../../../examples/decline.json");
        let infer = || {
            with_blas(|_| {
                for _ in 0..3 {
                    assert_eq!(backend_status(), crate::SlotStatus::Busy);
                    assert_eq!(with_blas(|_| Ok(())), Err("busy"));
                }
                // A warm inference reservation must not block an independent
                // load, which can read weights without entering BLAS.
                assert!(matches!(
                    crate::Anonymizer::load("missing", "missing"),
                    Err(crate::LoadError("incompatible_adapter"))
                ));
                assert!(matches!(
                    review(valid),
                    crate::Outcome::Abstain { reason: "busy" }
                ));
                assert!(matches!(
                    review(rejected),
                    crate::Outcome::Abstain {
                        reason: "instruction"
                    }
                ));
                Ok(())
            })
        };
        infer().unwrap();
        for rendering in [false, true] {
            let err = std::panic::catch_unwind(|| {
                single_shot::<()>(|| {
                    if rendering {
                        with_blas(|_| Ok(()))?;
                    }
                    panic!("single-shot unwind outside inference")
                })
            });
            assert!(err.is_err());
            assert_eq!(single_shot(|| Ok(())), Ok(()));
        }
        assert_eq!(backend_status(), crate::SlotStatus::Ready);
        single_shot(|| {
            // A competing single-shot load is bounded. A warm worker can
            // still reserve the backend while this load is in progress.
            assert_eq!(backend_status(), crate::SlotStatus::Ready);
            assert!(matches!(
                review(valid),
                crate::Outcome::Abstain { reason: "busy" }
            ));
            std::thread::scope(|scope| scope.spawn(infer).join().unwrap())
        })
        .unwrap();
        assert!(matches!(
            review(valid),
            crate::Outcome::Abstain {
                reason: "incompatible_adapter"
            }
        ));
        assert_eq!(backend_status(), crate::SlotStatus::Ready);
    }

    #[test]
    fn small_rejects_misaligned_inputs_before_embedding_lookup() {
        let model = Small {
            embedding: vec![0; 4 * WIDTH * 2],
            blocks: vec![],
            local: Rotary::new(10_000.),
            global: Rotary::new(1_000_000.),
            norm: Norm::direct(ndarray::Array1::ones(WIDTH)),
        };
        let err = |ids: &[u32], parts: &[std::ops::Range<usize>]| model.forward(ids, parts).err();
        let too_long = [2; MAX_TOKENS + 1];
        assert_eq!(
            err(&too_long, std::slice::from_ref(&(0..too_long.len()))),
            Some("alignment")
        );
        assert_eq!(err(&[2, 1, 2], &[0..1, 2..3]), Some("alignment"));
        assert_eq!(err(&[2, 1, 3], &[0..2, 2..3]), Some("alignment"));
        assert_eq!(err(&[2, 4, 2], &[0..2, 2..3]), Some("alignment"));
        // A valid input reaches the absent intermediate layer.
        assert_eq!(err(&[2, 3, 2], &[0..2, 2..3]), Some("model"));
    }

    #[test]
    fn packed_turns_bound_lookahead_and_defer_later_errors() -> Checked<()> {
        let count = std::cell::Cell::new(0);
        let example = |n| {
            Ok(Input {
                text: "x",
                ids: vec![2; n],
                words: Vec::new(),
            })
        };
        let mut stream = [
            example(1),
            example(MAX_TOKENS - 1),
            example(3),
            Err("alignment"),
            example(2),
        ]
        .into_iter()
        .inspect(|_| count.set(count.get() + 1))
        .peekable();
        let batch = Tagger::pack(&mut stream, 32)?;
        assert_eq!(batch.len(), 2);
        assert_eq!(count.get(), 3);
        let next = Tagger::pack(&mut stream, 32)?;
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].ids.len(), 3);
        assert_eq!(count.get(), 4);
        assert!(matches!(Tagger::pack(&mut stream, 32), Err("alignment")));
        assert_eq!(count.get(), 4);

        let mut too_long = [example(MAX_TOKENS + 1)].into_iter().peekable();
        assert!(matches!(Tagger::pack(&mut too_long, 32), Err("size")));
        Ok(())
    }

    #[test]
    fn python_character_semantics_for_every_admitted_scalar() {
        use crate::{characters, schema::clean};
        use sha2::{Digest, Sha256};
        use unicode_normalization::is_nfkc;

        let mut semantics = Sha256::new();
        for &(lo, hi) in characters::ALLOWED {
            for i in lo..=hi {
                let ch = char::from_u32(i).unwrap();
                let text = ch.to_string();
                let stable = is_nfkc(&text);
                semantics.update(i.to_le_bytes());
                semantics.update([u8::from(stable)]);
                if stable {
                    semantics.update(clean(&text).as_bytes());
                    let [upper, title, digit, alpha, start] = word_shape(&text, 0, text.len());
                    assert!(start);
                    semantics.update([is_word(ch), alpha, upper, title, digit].map(u8::from));
                }
            }
        }
        assert_eq!(crate::hex(&semantics.finalize()), characters::SEMANTICS);
    }

    #[test]
    fn word_boundaries_are_bytes_with_shared_token_endpoints() {
        let words = align("Åsa £8.", &[(0, 0), (0, 4), (4, 7), (7, 9)]).unwrap();
        assert_eq!(words.len(), 4);
        assert_eq!(words[0].shape, [false, true, false, true, true]);
        assert_eq!(words[1].start, 5);
        assert_eq!(words[2].column, words[3].column);
        assert!(words[2].shape[2]);
        assert!(matches!(align("short", &[]), Err("alignment")));
        assert!(matches!(
            align(&"a ".repeat(MAX_TOKENS + 1), &[]),
            Err("size")
        ));
    }

    #[test]
    fn orphan_and_contiguous_bio_labels() {
        let text = "A B x C D";
        let words = align(text, &[(0, text.len())]).unwrap();
        let mut scores = Array2::zeros((5, 31));
        for (i, label) in [2, 2, 0, 2, 4].into_iter().enumerate() {
            scores[(i, label)] = 1.;
        }
        let spans = decode(text, &words, &scores).unwrap();
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].source(text), "A B");
        assert_eq!(spans[2].kind, "PLACE");
    }

    #[test]
    #[ignore = "requires local checkpoints and a synthetic PyTorch fixture"]
    fn compare_logits() {
        compare_reference(crate::Architecture::Gemma3Small, crate::ADAPTER_SHA256, 207);
    }

    #[test]
    #[ignore = "requires the pinned Gemma 4 E2B base, adapter and synthetic PyTorch fixture"]
    fn e2b_reference() {
        let pin = std::env::var("ANONYMINI_E2B_PIN").expect("pin");
        compare_reference(crate::Architecture::Gemma4E2b, &pin, 246);
    }

    #[test]
    #[ignore = "requires the pinned mBERT base, adapter and synthetic PyTorch fixture"]
    fn mbert_reference() {
        let pin = std::env::var("ANONYMINI_MBERT_PIN").expect("pin");
        compare_reference(crate::Architecture::MultilingualBert, &pin, 248);
    }

    fn compare_reference(graph: crate::Architecture, pin: &str, minimum: usize) {
        let _run = crate::MODEL_TEST
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        #[derive(serde::Deserialize)]
        struct Example {
            text: String,
            logits: Vec<Vec<f32>>,
            ids: Vec<u32>,
            columns: Vec<usize>,
            spans: Vec<(usize, usize, String)>,
        }
        let read = |name| std::env::var_os(name).expect("missing fixture path");
        let root = read("ANONYMINI_BASE");
        let adapter = read("ANONYMINI_ADAPTER");
        let base = Path::new(&root);
        let path = Path::new(&adapter);
        for other in [
            crate::Architecture::Gemma3Small,
            crate::Architecture::Gemma4E2b,
            crate::Architecture::MultilingualBert,
        ] {
            if other != graph {
                assert!(matches!(
                    Tagger::for_architecture(other, Path::new("missing"), path, pin),
                    Err("incompatible_adapter")
                ));
            }
        }
        let model = Tagger::for_architecture(graph, base, path, pin).unwrap();
        let examples: Vec<Example> =
            serde_json::from_slice(&std::fs::read(read("ANONYMINI_TEST_LOGITS")).unwrap()).unwrap();
        assert!(examples.len() >= minimum);
        if graph == crate::Architecture::MultilingualBert {
            assert!(examples.iter().any(|e| e.ids.len() == MAX_TOKENS));
            assert!(
                examples
                    .iter()
                    .any(|e| e.ids == [101, 100, 102] && e.text == "a".repeat(110))
            );
            let too_long = vec!["offer"; MAX_TOKENS - 1].join(" ");
            assert!(matches!(model.encode(&too_long), Err("size")));
        }
        if graph != crate::Architecture::Gemma3Small {
            assert!(examples.iter().any(|e| e.ids.len() >= 250));
            for marker in ["Åsa", "Devolví", "💡"] {
                assert!(examples.iter().any(|e| e.text.contains(marker)));
            }
        }
        for limit in [1, crate::MAX_TURNS] {
            let mut worst: f32 = 0.;
            let mut total = 0;
            let mut calls = 0;
            let mut remaining = examples.as_slice();
            let mut inputs = examples.iter().map(|c| model.encode(&c.text)).peekable();
            while !remaining.is_empty() {
                let batch = Tagger::pack(&mut inputs, limit).unwrap();
                calls += 1;
                let outputs = with_blas(|execution| model.forward(&batch, execution)).unwrap();
                assert_eq!(batch.len(), outputs.len());
                let (cases, next) = remaining.split_at(batch.len());
                remaining = next;
                for ((case, input), actual) in cases.iter().zip(batch).zip(outputs) {
                    let actual = actual.unwrap();
                    assert_eq!(case.ids, input.ids);
                    let words = input.words;
                    assert_eq!(
                        case.columns,
                        words.iter().map(|w| w.column).collect::<Vec<_>>()
                    );
                    let spans = decode(&case.text, &words, &actual).unwrap();
                    let tuples = spans
                        .iter()
                        .map(|s| (s.start, s.end, s.kind.to_owned()))
                        .collect::<Vec<_>>();
                    assert_eq!(case.spans, tuples);
                    assert_eq!(case.logits.len(), actual.nrows());
                    for (expected, row) in case.logits.iter().zip(actual.rows()) {
                        assert_eq!(expected.len(), row.len());
                        let best = |r: &[f32]| {
                            (0..r.len())
                                .reduce(|a, b| if r[a] < r[b] { b } else { a })
                                .unwrap()
                        };
                        assert_eq!(best(expected), best(row.as_slice().unwrap()));
                        for (a, b) in expected.iter().zip(row) {
                            worst = worst.max((a - b).abs());
                            total += 1;
                        }
                    }
                }
            }
            assert_eq!(calls == examples.len(), limit == 1);
            eprintln!("{calls} encoder calls, {total} logits, maximum absolute error {worst}");
            assert!(worst < 0.005);
        }
    }
}
