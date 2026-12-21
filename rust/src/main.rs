#![forbid(unsafe_code)]
use anonymini::{
    ADAPTER_SHA256, Anonymizer, Architecture, MAX_BYTES, MAX_TURNS, Outcome, Turn, View,
};
use std::{
    env,
    io::{self, Read, Write},
    path::PathBuf,
    process::ExitCode,
};

// Convenience input for one fictional speaker. Delimit paragraphs without
// guessing the identity of a speaker or splitting a conversation into jobs.
// Apply the byte cap to the actual input before building the typed view.
fn text_request(language: &str, raw: &[u8]) -> Result<View, &'static str> {
    if raw.len() > MAX_BYTES {
        return Err("size");
    }
    if !matches!(language, "en" | "sv" | "es") {
        return Err("language");
    }
    let source = std::str::from_utf8(raw).map_err(|_| "schema")?;
    let mut turns = Vec::new();
    for line in source
        .lines()
        .filter(|line| !line.trim_matches(' ').is_empty())
    {
        if turns.len() == MAX_TURNS {
            return Err("schema");
        }
        turns.push(Turn {
            speaker: "A".into(),
            text: line.into(),
        });
    }
    Ok(View {
        language: language.into(),
        view: "private".into(),
        turns,
    })
}

fn run() -> Outcome {
    let mut args = env::args_os().skip(1);
    let (mut base, mut adapter) = (None, None);
    let mut expected = None;
    let mut language = None;
    let mut architecture = None;
    let usage = Outcome::Abstain {
        reason: "arguments",
    };
    while let Some(arg) = args.next() {
        let Some(path) = args.next().filter(|p| !p.is_empty()) else {
            return usage;
        };
        if arg == "--base" && base.is_none() {
            base = Some(PathBuf::from(path));
        } else if arg == "--adapter" && adapter.is_none() {
            adapter = Some(PathBuf::from(path));
        } else if arg == "--size" && architecture.is_none() {
            architecture = Some(match path.to_str() {
                Some("270m") => Architecture::Gemma3Small,
                Some("e2b") => Architecture::Gemma4E2b,
                Some("mbert") => Architecture::MultilingualBert,
                _ => return usage,
            });
        } else if arg == "--text" && language.is_none() {
            let Ok(lang) = path.into_string() else {
                return usage;
            };
            language = Some(lang);
        } else if arg == "--expected-sha256" && expected.is_none() {
            let Ok(digest) = path.into_string() else {
                return usage;
            };
            expected = Some(digest);
        } else {
            return usage;
        }
    }
    let graph = architecture.unwrap_or(Architecture::Gemma3Small);
    let base_variable = match graph {
        Architecture::Gemma3Small => "ANONYMINI_BASE",
        Architecture::Gemma4E2b => "ANONYMINI_BASE_E2B",
        Architecture::MultilingualBert => "ANONYMINI_BASE_MBERT",
        _ => return usage,
    };
    let base = base.or_else(|| {
        env::var_os(base_variable)
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
    });
    let adapter = adapter.or_else(|| {
        env::var_os("ANONYMINI_ADAPTER")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
    });
    let (Some(base), Some(adapter)) = (base, adapter) else {
        return usage;
    };
    if graph != Architecture::Gemma3Small && expected.is_none() {
        return usage;
    }
    let mut raw = Vec::with_capacity(MAX_BYTES + 1);
    if io::stdin()
        .lock()
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut raw)
        .is_err()
    {
        return Outcome::Abstain {
            reason: "unavailable",
        };
    }
    let pin = expected.as_deref().unwrap_or(ADAPTER_SHA256);
    match language {
        Some(lang) => match text_request(&lang, &raw) {
            Ok(view) => Anonymizer::review_once_view_for(graph, base, adapter, pin, &view),
            Err(reason) => Outcome::Abstain { reason },
        },
        None => Anonymizer::review_once_for(graph, base, adapter, pin, &raw),
    }
}

fn protected(f: impl FnOnce() -> Outcome + std::panic::UnwindSafe) -> Outcome {
    std::panic::catch_unwind(f).unwrap_or(Outcome::Abstain {
        reason: "unavailable",
    })
}

fn main() -> ExitCode {
    // Only the standalone process owns its panic hook. Never write data or
    // internal errors to stderr, even when RUST_BACKTRACE is set by a host.
    std::panic::set_hook(Box::new(|_| {}));
    if env::args_os().len() == 2 && env::args_os().nth(1).is_some_and(|a| a == "--build-info") {
        let info = serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "backend": anonymini::BACKEND,
            "debug_assertions": cfg!(debug_assertions),
            "default_sha256": ADAPTER_SHA256,
            "source_sha256": env!("ANONYMINI_SOURCE_SHA256"),
        });
        return match writeln!(io::stdout().lock(), "{info}") {
            Ok(()) => ExitCode::SUCCESS,
            Err(_) => ExitCode::from(2),
        };
    }
    if env::args_os().len() == 2 && env::args_os().nth(1).is_some_and(|a| a == "--help") {
        return match writeln!(
            io::stdout().lock(),
            concat!(
                "anonymini [--base DIR] [--adapter DIR] [--size 270m|e2b|mbert] [--expected-sha256 PIN] [--text en|sv|es]\n",
                "The default is 270m. Experimental e2b and mbert require --expected-sha256 and a complete local base.\n",
                "Use --build-info alone to inspect this CPU build without loading any weights.\n",
                "Use --base or ANONYMINI_BASE (270m), ANONYMINI_BASE_E2B (e2b), or ANONYMINI_BASE_MBERT (mbert). Use --adapter or ANONYMINI_ADAPTER.\n",
                "Before startup set VECLIB_MAXIMUM_THREADS=1 on macOS or OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 on Linux.\n",
                "Set TOKENIZERS_PARALLELISM=false before startup on either platform.\n",
                "Reads one JSON view on stdin. With --text, each nonblank line is one paragraph from the same speaker.\n",
                "Exit 0 returns a sensitive review draft. Exit 2 withholds the whole view."
            )
        ) {
            Ok(()) => ExitCode::SUCCESS,
            Err(_) => ExitCode::from(2),
        };
    }
    let outcome = protected(run);
    let Ok(mut encoded) = serde_json::to_vec(&outcome) else {
        return ExitCode::from(2);
    };
    encoded.push(b'\n');
    let mut output = io::stdout().lock();
    if output
        .write_all(&encoded)
        .and_then(|()| output.flush())
        .is_err()
        || matches!(outcome, Outcome::Abstain { .. })
    {
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_input_is_one_private_view_or_fails_wholly() {
        let value = text_request(
            "sv",
            "Jag kan vänta.\r\n  \r\n\r\nJag sa inte ja.\n".as_bytes(),
        )
        .unwrap();
        assert!(value.view == "private" && value.language == "sv");
        assert_eq!(value.turns.len(), 2);
        assert!(value.turns.iter().all(|t| t.speaker == "A"));
        assert!(
            value.turns[0].text == "Jag kan vänta." && value.turns[1].text == "Jag sa inte ja."
        );
        assert_eq!(
            text_request("en", &vec![0; MAX_BYTES + 1]).err(),
            Some("size")
        );
        assert_eq!(
            text_request("en", "x\n".repeat(MAX_TURNS + 1).as_bytes()).err(),
            Some("schema")
        );
        assert_eq!(text_request("en", &[0xff]).err(), Some("schema"));
        assert_eq!(text_request("unknown", b"x").err(), Some("language"));
    }

    #[test]
    fn panic_is_an_abstention() {
        assert!(matches!(
            protected(|| panic!("test canary")),
            Outcome::Abstain {
                reason: "unavailable"
            }
        ));
    }
}
