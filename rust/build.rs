//! Identify this checkout for offline replay. Only the digest is passed to
//! the targets. The host application's own lockfile and BLAS build are separate.
#![forbid(unsafe_code)]
use sha2::{Digest, Sha256};

fn main() {
    println!("cargo::rustc-env=ANONYMINI_SOURCE_SHA256={}", sources());
}

fn sources() -> String {
    // A Cargo vendor tree may install the nested BLAS crates separately.
    // The host can still embed the library. Measurements require a complete
    // source checkout and reject a missing or stale digest.
    let files = [
        "Cargo.lock",
        "Cargo.toml",
        "accelerate/Cargo.toml",
        "accelerate/src/lib.rs",
        "build.rs",
        "examples/measure.rs",
        "openblas/Cargo.toml",
        "openblas/build.rs",
        "openblas/src/lib.rs",
        "src/aliases.rs",
        "src/amounts.rs",
        "src/characters.rs",
        "src/descriptions.rs",
        "src/lib.rs",
        "src/main.rs",
        "src/merge.rs",
        "src/model/gemma.rs",
        "src/model/gemma4.rs",
        "src/model/gemma4/storage.rs",
        "src/model/head.rs",
        "src/model/mbert.rs",
        "src/model/mod.rs",
        "src/model/weights.rs",
        "src/policy.json",
        "src/policy.rs",
        "src/references.rs",
        "src/render.rs",
        "src/rules.rs",
        "src/schema.rs",
    ];
    let mut hash = Sha256::new();
    for path in files {
        let data = match std::fs::read(path) {
            Ok(data) => data,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return "unavailable".to_owned();
            }
            Err(error) => panic!("cannot fingerprint {path}: {error}"),
        };
        hash.update(format!("rust/{path}\0"));
        hash.update(Sha256::digest(data));
    }
    // Emit the explicit watch list only for a complete checkout. Cargo
    // otherwise watches the package by default. Watching a missing sibling
    // in a vendor tree would force a rebuild on every invocation.
    for path in files {
        println!("cargo::rerun-if-changed={path}");
    }
    let mut result = String::with_capacity(64);
    for b in hash.finalize() {
        use std::fmt::Write as _;
        write!(&mut result, "{b:02x}").expect("writing into a String");
    }
    result
}
