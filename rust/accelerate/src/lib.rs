#![forbid(unsafe_code)]
//! Keep ndarray's BLAS feature and its provider on the same target. Activating
//! ndarray/blas directly in the parent would break --all-features on Linux.
#[cfg(target_os = "macos")]
extern crate accelerate_src;
