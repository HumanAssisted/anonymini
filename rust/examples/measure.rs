//! Offline fixture driver for evaluation.native. The timing includes JSON
//! decoding, the full review and JSON encoding. Never use on actual records.
#![forbid(unsafe_code)]
use anonymini::{Anonymizer, MAX_BYTES};
use std::{
    env,
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    process::ExitCode,
    time::Instant,
};

fn run() -> Option<()> {
    let start = Instant::now();
    let mut args = env::args_os().skip(1);
    let base = PathBuf::from(args.next()?);
    let adapter = PathBuf::from(args.next()?);
    if cfg!(debug_assertions) {
        return None;
    }
    // Separate, explicitly pinned variant. Never misidentify its results
    // as a measurement of the default graph.
    let mut extra = None;
    if let Some(graph) = args.next() {
        let name = graph.into_string().ok()?;
        let architecture = match name.as_str() {
            "e2b" => anonymini::Architecture::Gemma4E2b,
            "mbert" => anonymini::Architecture::MultilingualBert,
            _ => return None,
        };
        extra = Some((name, architecture, args.next()?.into_string().ok()?));
        if args.next().is_some() {
            return None;
        }
    }
    let model = match &extra {
        None => Anonymizer::load(base, adapter),
        Some((_, graph, pin)) => Anonymizer::load_for(*graph, base, adapter, pin),
    }
    .ok()?;
    let mut output = io::stdout().lock();
    let mut input = io::stdin().lock();
    let backend = anonymini::BACKEND;
    let mut header = serde_json::json!({
        "backend": backend,
        "debug_assertions": false,
        "load_ns": start.elapsed().as_nanos(),
        "version": env!("CARGO_PKG_VERSION"),
        "default_sha256": anonymini::ADAPTER_SHA256,
        "source_sha256": env!("ANONYMINI_SOURCE_SHA256"),
    });
    if let Some((name, _, pin)) = extra {
        let fields = header.as_object_mut()?;
        fields.remove("default_sha256");
        fields.insert("architecture".into(), name.into());
        fields.insert("adapter_sha256".into(), pin.into());
    }
    writeln!(output, "{header}").ok()?;
    output.flush().ok()?;
    loop {
        let mut line = Vec::new();
        let n = (&mut input)
            // The test framing cap is distinct from the public API byte cap.
            .take(2 * MAX_BYTES as u64 + 2)
            .read_until(b'\n', &mut line)
            .ok()?;
        if n == 0 {
            break;
        }
        if line.pop() != Some(b'\n') || line.len() > 2 * MAX_BYTES {
            return None;
        }
        let start = Instant::now();
        let result = model.review_json(&line);
        let bytes = serde_json::to_vec(&result).ok()?;
        let elapsed = start.elapsed().as_nanos();
        write!(output, "{elapsed}\t").ok()?;
        output.write_all(&bytes).ok()?;
        output.write_all(b"\n").ok()?;
        output.flush().ok()?;
    }
    Some(())
}

fn main() -> ExitCode {
    if run().is_some() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    }
}
