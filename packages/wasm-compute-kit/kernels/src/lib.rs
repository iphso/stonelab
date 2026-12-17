//! wasm-compute-kit kernels: CPU work that has no GPU version worth having,
//! compiled to wasm32 + simd128 and driven from TypeScript (src/).
//!
//! Conventions every kernel follows (the TS side relies on them):
//! - Raw `extern "C"` exports over linear memory: pointers are byte offsets the
//!   TS `Heap` handed out (`wck_alloc`), lengths are element counts.
//! - Dense matrices are row-major f64.
//! - **Bitwise reproducible against the plain-TS reference of the same
//!   kernel**: SIMD only ever runs independent lanes (the same scalar op per
//!   element, in the same order); no FMA (wasm has none outside relaxed-simd,
//!   which is never enabled), no reassociation, no reordering of a sum. Where
//!   the reference skips work (a zero multiplier), so does the kernel -- that
//!   decides the sign of a zero result.
//! - Errors are return codes, never panics (panic = abort traps the instance).

pub mod dense;
pub mod ehd_particles;
pub mod frontal;
pub mod grid;
pub mod mem;
pub mod spray_trace;
mod simd;
