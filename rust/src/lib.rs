#![forbid(unsafe_code)]
//! Local, synchronous inference for in-boundary human review. No draft is
//! an authorization to share or train. The caller must protect the output.
//! Set VECLIB_MAXIMUM_THREADS=1 before process startup on Apple Accelerate.
//! On Linux set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before startup.
//! Set TOKENIZERS_PARALLELISM=false in the host before startup too.
//! Cargo can unify ndarray/blas with features from other dependencies.
//! Check the resolved features and linked libraries in the final host.
//! On Linux enable openblas here for a shared OpenBLAS dependency. Other
//! callers of BLAS must use a concurrency-safe build. With this feature a
//! complete view owns one slot across all batches, even across independent
//! workers in this copy of the crate. A competing request returns "busy".
//! Host logging, panic hooks, swap and crash dumps must also protect source text.
#[cfg(all(target_os = "macos", feature = "accelerate"))]
extern crate anonymini_accelerate;
#[cfg(all(target_os = "linux", feature = "openblas"))]
extern crate anonymini_openblas;

/// Backend configured by this crate's features. This cannot inspect the
/// final host's linked symbols or detect Cargo feature unification.
pub const BACKEND: &str = if cfg!(all(target_os = "macos", feature = "accelerate")) {
    "accelerate"
} else if cfg!(all(target_os = "linux", feature = "openblas")) {
    "openblas"
} else {
    "portable"
};

mod aliases;
mod amounts;
mod characters;
mod descriptions;
mod merge;
mod model;
mod policy;
mod references;
mod render;
mod rules;
mod schema;
pub use schema::{DraftTurn, MAX_BYTES, MAX_CHARS, MAX_TURNS, Outcome, Turn, View};

/// Default versioned adapter pin. Never derive the expected digest from the input files.
pub const ADAPTER_SHA256: &str = "48e253ee81d775fddbceaac9dbe703de20c7c621ffc4cbc3c2d35fcfad073a3b";

/// Select the deployment's pinned inference graph, independently of request data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Architecture {
    /// The default Gemma 3 270M graph.
    Gemma3Small,
    /// The experimental Gemma 4 E2B-it text graph, with a caller-approved adapter digest.
    Gemma4E2b,
    /// The experimental 177M multilingual cased BERT encoder, with a caller-approved digest.
    MultilingualBert,
}

type Checked<T> = Result<T, &'static str>;

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(2 * bytes.len());
    for &b in bytes {
        output.push(DIGITS[(b >> 4) as usize] as char);
        output.push(DIGITS[(b & 15) as usize] as char);
    }
    output
}

use std::{
    fmt,
    path::Path,
    sync::atomic::{AtomicU8, Ordering},
};

/// Startup failed before any text could be processed. Deliberately omits
/// filesystem paths, model metadata and external error strings.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct LoadError(&'static str);

impl LoadError {
    pub fn code(self) -> &'static str {
        self.0
    }
}
impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for LoadError {}

fn outcome(result: Checked<Vec<DraftTurn>>) -> Outcome {
    match result {
        Ok(turns) => Outcome::Review { turns },
        Err(reason) => Outcome::Abstain { reason },
    }
}

fn draft(
    p: &policy::Policy,
    view: &View,
    model: &model::Tagger,
    execution: &model::Execution,
) -> Checked<Vec<DraftTurn>> {
    let mut groups = merge::detect(p, view, model.detector(view, execution))?;
    render::render(p, view, &mut groups)
}

/// Nonblocking snapshot of a loaded worker. No text or model I/O is needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SlotStatus {
    /// The slot was available at the instant of the check.
    Ready,
    /// Another request currently holds the slot or the shared BLAS lock.
    Busy,
    /// A weight read or integrity check failed, or a request panicked.
    /// Stop routing work here. Check the installation and replace this worker.
    Unavailable,
}

// The immutable tagger is Send + Sync. Only requests can claim a slot.
// A health check reads the state without competing for the reservation.
struct Gate(AtomicU8);
struct Reservation<'a> {
    slot: &'a Gate,
}

impl Gate {
    const READY: u8 = 0;
    const BUSY: u8 = 1;
    const FAILED: u8 = 2;

    const fn new() -> Self {
        Self(AtomicU8::new(Self::READY))
    }

    fn status(&self) -> SlotStatus {
        match self.0.load(Ordering::Acquire) {
            Self::READY => SlotStatus::Ready,
            Self::BUSY => SlotStatus::Busy,
            _ => SlotStatus::Unavailable,
        }
    }

    fn reserve(&self) -> Checked<Reservation<'_>> {
        match self.0.compare_exchange(
            Self::READY,
            Self::BUSY,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => Ok(Reservation { slot: self }),
            Err(Self::BUSY) => Err("busy"),
            Err(_) => Err("unavailable"),
        }
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        let next = if std::thread::panicking() {
            Gate::FAILED
        } else {
            Gate::READY
        };
        self.slot.0.store(next, Ordering::Release);
    }
}

fn availability(local: SlotStatus, shared: SlotStatus, failed: bool) -> SlotStatus {
    use SlotStatus::{Busy, Ready, Unavailable};
    match (local, shared) {
        _ if failed => Unavailable,
        (Unavailable, _) | (_, Unavailable) => Unavailable,
        (Busy, _) | (_, Busy) => Busy,
        _ => Ready,
    }
}

/// One local CPU inference slot. Load once and reuse in a bounded worker.
/// Sharing with Arc is safe. Concurrent calls to the same slot abstain with
/// "busy". Run synchronous calls outside an async executor's core threads.
pub struct Anonymizer {
    policy: &'static policy::Policy,
    model: model::Tagger,
    slot: Gate,
}

impl Anonymizer {
    /// Load only the compiled-in, digest-pinned base, tokenizer and adapter.
    /// Directories (including any symlink targets) must be deployment-controlled.
    pub fn load(base: impl AsRef<Path>, adapter: impl AsRef<Path>) -> Result<Self, LoadError> {
        Self::load_pinned(base, adapter, ADAPTER_SHA256)
    }

    /// Load a separately approved adapter or roll back to a previously approved
    /// one. Supply a trusted lowercase SHA-256 from deployment configuration,
    /// never the request, an adjacent manifest, or a hash computed on the fly.
    /// The Gemma revision, tensor layout and label order remain fixed.
    pub fn load_pinned(
        base: impl AsRef<Path>,
        adapter: impl AsRef<Path>,
        pin: &str,
    ) -> Result<Self, LoadError> {
        Self::load_for(Architecture::Gemma3Small, base, adapter, pin)
    }

    /// Explicit graph selection for a trusted deployment. E2B keeps approximately
    /// 3.5 GiB of text weights plus a verified, open handle to its token tables.
    /// Multilingual BERT loads its WordPiece tokenizer and encoder into memory.
    /// Supply a trusted adapter pin and protect both model directories.
    /// E2B verifies the selected token rows on each call. Keep the open
    /// checkpoint immutable. A read error or row mismatch disables this
    /// instance. Verify the installation and load a fresh instance to recover.
    pub fn load_for(
        architecture: Architecture,
        base: impl AsRef<Path>,
        adapter: impl AsRef<Path>,
        pin: &str,
    ) -> Result<Self, LoadError> {
        let policy = policy::policy().map_err(LoadError)?;
        let model =
            model::Tagger::for_architecture(architecture, base.as_ref(), adapter.as_ref(), pin)
                .map_err(LoadError)?;
        Ok(Self {
            policy,
            model,
            slot: Gate::new(),
        })
    }

    /// Inspect without waiting, taking a reservation or submitting a test request.
    /// A ready slot can become busy before the next call. A poisoned global
    /// OpenBLAS lock requires recycling the host process.
    pub fn status(&self) -> SlotStatus {
        availability(
            self.slot.status(),
            model::backend_status(),
            self.model.failed(),
        )
    }

    /// Validate and process one complete typed view. Neither aliases nor
    /// inputs are cached across calls. The output still requires review.
    pub fn review(&self, view: &View) -> Outcome {
        // Bound caller-supplied strings before claiming a slot. Keep the
        // more expensive regex screening and inference under the same lock.
        if let Err(reason) = view.validate() {
            return Outcome::Abstain { reason };
        }
        outcome((|| {
            let _request = self.slot.reserve()?;
            if self.model.failed() {
                return Err("base_checkpoint");
            }
            let execution = model::reserve_blas()?;
            rules::screen_view(self.policy, view)?;
            draft(self.policy, view, &self.model, &execution)
        })())
    }

    /// For untrusted transport bytes. Rejects duplicate fields, unexpected
    /// keys, positional arrays, invalid UTF-8 and oversized documents.
    pub fn review_json(&self, raw: &[u8]) -> Outcome {
        match schema::parse(raw) {
            Ok(view) => self.review(&view),
            Err(reason) => Outcome::Abstain { reason },
        }
    }

    /// Single-request entry point for a short-lived process. Rejects policy
    /// violations before reading checkpoints. Prefer load and review_json
    /// for a long-lived service.
    pub fn review_once(base: impl AsRef<Path>, adapter: impl AsRef<Path>, raw: &[u8]) -> Outcome {
        Self::review_once_pinned(base, adapter, ADAPTER_SHA256, raw)
    }

    /// Single-request version of load_pinned, with preflight before weight I/O.
    pub fn review_once_pinned(
        base: impl AsRef<Path>,
        adapter: impl AsRef<Path>,
        pin: &str,
        raw: &[u8],
    ) -> Outcome {
        Self::review_once_for(Architecture::Gemma3Small, base, adapter, pin, raw)
    }

    /// Validate and screen a single JSON view before loading the chosen graph.
    pub fn review_once_for(
        architecture: Architecture,
        base: impl AsRef<Path>,
        adapter: impl AsRef<Path>,
        pin: &str,
        raw: &[u8],
    ) -> Outcome {
        match schema::parse(raw) {
            Ok(view) => Self::review_once_view_for(architecture, base, adapter, pin, &view),
            Err(reason) => Outcome::Abstain { reason },
        }
    }

    /// One typed request with the same preflight as review_once_pinned.
    /// The caller controls the deployment directories and trusted pin.
    pub fn review_once_view_pinned(
        base: impl AsRef<Path>,
        adapter: impl AsRef<Path>,
        pin: &str,
        view: &View,
    ) -> Outcome {
        Self::review_once_view_for(Architecture::Gemma3Small, base, adapter, pin, view)
    }

    /// Single typed view with the same preflight, architecture and pin checks.
    pub fn review_once_view_for(
        architecture: Architecture,
        base: impl AsRef<Path>,
        adapter: impl AsRef<Path>,
        pin: &str,
        view: &View,
    ) -> Outcome {
        outcome((|| {
            view.validate()?;
            let p = policy::policy()?;
            rules::screen_view(p, view)?;
            let execution = model::reserve_blas()?;
            let model = model::Tagger::for_architecture(
                architecture,
                base.as_ref(),
                adapter.as_ref(),
                pin,
            )?;
            draft(p, view, &model, &execution)
        })())
    }
}

// Avoid racing the OpenBLAS contention test or loading several real
// checkpoints when a test harness schedules ignored tests concurrently.
#[cfg(test)]
static MODEL_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polling_never_reserves_or_recovers_an_unavailable_slot() {
        use SlotStatus::{Busy, Ready, Unavailable};
        use std::sync::Barrier;
        let gate = Gate::new();
        let barrier = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..20_000 {
                    assert!(matches!(gate.status(), Ready | Busy));
                }
            });
            barrier.wait();
            for _ in 0..20_000 {
                let _claim = gate.reserve().unwrap();
                assert_eq!(gate.status(), Busy);
                assert!(matches!(gate.reserve(), Err("busy")));
            }
        });
        assert_eq!(gate.status(), Ready);
        assert_eq!(availability(Ready, Ready, true), Unavailable);
        assert_eq!(availability(Ready, Busy, false), Busy);
        assert_eq!(availability(Busy, Unavailable, false), Unavailable);
        let crash = std::panic::catch_unwind(|| {
            let _claim = gate.reserve().unwrap();
            panic!("synthetic failure");
        });
        assert!(crash.is_err());
        assert_eq!(gate.status(), Unavailable);
        assert!(matches!(gate.reserve(), Err("unavailable")));
    }

    fn shareable<T: Send + Sync>() {}
    #[test]
    fn shareable_and_fail_closed() {
        let _run = MODEL_TEST.lock().unwrap_or_else(|err| err.into_inner());
        shareable::<Anonymizer>();
        let missing = Path::new("nonexistent-private-deployment-path");
        let view = include_bytes!("../../examples/city.json");
        assert!(matches!(
            Anonymizer::review_once(missing, missing, view),
            Outcome::Abstain {
                reason: "incompatible_adapter"
            }
        ));
        for pin in ["", "caller input", &"f".repeat(63), &"z".repeat(64)] {
            assert!(matches!(
                Anonymizer::load_pinned(missing, missing, pin),
                Err(LoadError("incompatible_adapter"))
            ));
        }
        let bad = include_bytes!("../../examples/decline.json");
        for graph in [Architecture::Gemma4E2b, Architecture::MultilingualBert] {
            for pin in [
                "",
                "invalid",
                &"A".repeat(64),
                &"0".repeat(63),
                &"g".repeat(64),
            ] {
                assert!(matches!(
                    Anonymizer::load_for(graph, missing, missing, pin),
                    Err(LoadError("incompatible_adapter"))
                ));
            }
            assert!(matches!(
                Anonymizer::review_once_for(graph, missing, missing, "", b"{"),
                Outcome::Abstain { reason: "schema" }
            ));
            let declined = schema::parse(bad).unwrap();
            assert!(matches!(
                Anonymizer::review_once_view_for(graph, missing, missing, "", &declined),
                Outcome::Abstain {
                    reason: "instruction"
                }
            ));
            assert!(matches!(
                Anonymizer::review_once_for(graph, missing, missing, &"0".repeat(64), view),
                Outcome::Abstain {
                    reason: "incompatible_adapter"
                }
            ));
        }
        let outcome = Anonymizer::review_once(missing, missing, bad);
        assert_eq!(
            serde_json::to_string(&outcome).unwrap(),
            r#"{"status":"abstain","reason":"instruction"}"#
        );
    }

    #[test]
    #[ignore = "requires local Gemma base and the default adapter"]
    fn offline_coverage_and_isolation() {
        let _run = MODEL_TEST.lock().unwrap_or_else(|err| err.into_inner());
        let base = std::env::var_os("ANONYMINI_BASE").unwrap();
        let adapter = std::env::var_os("ANONYMINI_ADAPTER").unwrap();
        let runner = Anonymizer::load(&base, &adapter).unwrap();
        let raw = include_bytes!("../../examples/city.json");
        assert_eq!(runner.status(), SlotStatus::Ready);
        let first = runner.review_json(raw);
        let second = runner.review(&schema::parse(raw).unwrap());
        let (Outcome::Review { turns: a }, Outcome::Review { turns: b }) = (first, second) else {
            panic!("fixture unexpectedly withheld");
        };
        assert!(a[0].speaker != b[0].speaker);
        assert!(a[0].text == b[0].text);
        assert!(a[0].text.contains("a larger city in Sweden"));
        assert!(a[0].text.starts_with("[PERSON_1]"));
        let blocked = include_bytes!("../../examples/decline.json");
        assert!(matches!(
            runner.review_json(blocked),
            Outcome::Abstain {
                reason: "instruction"
            }
        ));
        let mut view = schema::parse(raw).unwrap();
        view.turns[1].text = "x ".repeat(350);
        assert!(matches!(
            runner.review(&view),
            Outcome::Abstain { reason: "size" }
        ));
        {
            let _held = runner.slot.reserve().unwrap();
            assert_eq!(runner.status(), SlotStatus::Busy);
            for lost in ["\u{fffc}", "\u{fffd}"] {
                view.turns[1].text = lost.into();
                assert!(matches!(
                    runner.review(&view),
                    Outcome::Abstain {
                        reason: "unsafe_unicode"
                    }
                ));
            }
            view.turns[0].speaker = "unknown".into();
            assert!(matches!(
                runner.review(&view),
                Outcome::Abstain { reason: "schema" }
            ));
            std::thread::scope(|scope| {
                let result = scope.spawn(|| runner.review_json(raw)).join().unwrap();
                assert!(matches!(result, Outcome::Abstain { reason: "busy" }));
            });
        }
        assert_eq!(runner.status(), SlotStatus::Ready);
        assert!(matches!(runner.review_json(raw), Outcome::Review { .. }));
        assert!(matches!(
            Anonymizer::load_pinned(&base, &adapter, &"0".repeat(64)),
            Err(LoadError("incompatible_adapter"))
        ));
        std::thread::scope(|scope| {
            let failure = scope.spawn(|| {
                let _slot = runner.slot.reserve().unwrap();
                panic!("synthetic worker failure");
            });
            assert!(failure.join().is_err());
        });
        assert_eq!(runner.status(), SlotStatus::Unavailable);
        assert!(matches!(
            runner.review_json(raw),
            Outcome::Abstain {
                reason: "unavailable"
            }
        ));
    }
}
