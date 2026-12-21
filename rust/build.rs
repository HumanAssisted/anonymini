//! Identify this checkout for offline replay. Only the digest is passed to
//! the targets. The host application's own lockfile and BLAS build are separate.
#![forbid(unsafe_code)]
use sha2::{Digest, Sha256};

fn main() {
    println!("cargo::rustc-env=ANONYMINI_SOURCE_SHA256={}", sources());
}

fn sources() -> String {
    let mut hash = Sha256::new();
    macro_rules! include_sources {
        ($($path:literal),+ $(,)?) => {
            $(
                println!(concat!("cargo::rerun-if-changed=", $path));
                hash.update(concat!("rust/", $path, "\0"));
                hash.update(Sha256::digest(include_bytes!($path)));
            )+
        };
    }
    // Keep sorted by path. A missing or stale file fails the Python check.
    include_sources!(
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
        "src/model/head.rs",
        "src/model/mod.rs",
        "src/model/weights.rs",
        "src/policy.json",
        "src/policy.rs",
        "src/references.rs",
        "src/render.rs",
        "src/rules.rs",
        "src/schema.rs",
    );
    let mut result = String::with_capacity(64);
    for b in hash.finalize() {
        use std::fmt::Write as _;
        write!(&mut result, "{b:02x}").expect("writing into a String");
    }
    result
}
