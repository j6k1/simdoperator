pub mod common;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod avx2;
pub mod autoselect;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
pub mod neon;
