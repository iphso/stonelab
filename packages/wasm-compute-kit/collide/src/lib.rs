//! wck-collide: collision detection in WebAssembly, shaped after Rapier/parry.
//!
//! - Shapes (ball, cuboid, capsule, convex hull, height field, triangle mesh) in a shared table;
//!   colliders are (shape, scale, f64 pose, groups, flags) in a generational arena, so one
//!   library mesh serves every placed copy at its own size.
//! - Broad phase: two 4-wide SIMD BVHs (static and moving), f32 bounds relative to the world
//!   origin, fat boxes so a collider re-enters the tree only when it leaves its margin;
//!   persistent pairs with added / removed events.
//! - Narrow phase: contact manifolds with stable feature ids (warm starting), GJK/EPA for general
//!   convex pairs, per-triangle against height fields and meshes.
//! - Scene queries in batches (one call, thousands of rays): ray casts (closest, any, or every
//!   hit along the ray), shape casts, overlaps, signed point projection, with collision-group
//!   filters, and per-ray groups and skip lists for ray batches.
//! - A kinematic character controller (slide, climb limit, autostep, snap to ground), batched.
//!
//! Same conventions as the kernels crate: `extern "C"` over linear memory, errors as return
//! codes, no FMA, deterministic order of work -- the same inputs give the same bits natively
//! (a game server) and in wasm32 (the client).

pub mod bvh;
pub mod character;
pub mod ffi;
pub mod gjk;
pub mod hull;
pub mod math;
pub mod narrow;
pub mod shape;
pub mod tri;
pub mod world;
#[cfg(test)]
mod tests;
