//! wck-ik: whole-body differential IK (frax.ik's method, ElastiQP's problem class) for game
//! skeletons, natively and in wasm32.
//!
//!   skel.rs   bones, joints (hinge / hinge+twist / ball / free root) with limits, collision spheres
//!   body.rs   one character: animated pose in, IK offset kept across frames, FK, tasks, the step
//!   qp.rs     dense Cholesky + the elastic QP's box dual (projected coordinate descent)
//!   ffi.rs    extern "C" surface for the TS wrapper (src/ik/index.ts)

pub mod body;
pub mod ffi;
pub mod fixture;
pub mod math;
pub mod qp;
pub mod skel;

#[cfg(test)]
mod tests;
