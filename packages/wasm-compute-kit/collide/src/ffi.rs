//! `extern "C"` surface over linear memory (pointers are byte offsets the TS side allocated with
//! `col_alloc`; counts are elements). Handles are (index, generation) pairs of u32; batched calls
//! take them interleaved. Poses are 7 f64: px py pz qx qy qz qw. Every query takes a filter as
//! (mem, filter, exclude index or u32::MAX, flags) -- flags bit 0: include sensors.
//!
//! Return codes: counts >= 0; -1 a bad handle or shape, -2 bad input.

use std::alloc::{alloc, dealloc, Layout};

use crate::character::CharacterOptions;
use crate::hull::ConvexHull;
use crate::math::{v3, Aabb, Iso, V3};
use crate::shape::{HeightField, Inst, Shape, TriMesh};
use crate::world::{Filter, Groups, World, NONE};

/// Bumped whenever an export's signature or semantics change.
pub const ABI: u32 = 2;

#[no_mangle]
pub extern "C" fn col_abi() -> u32 { ABI }

#[no_mangle]
pub extern "C" fn col_alloc(size: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(size.max(1), align.max(1)) {
        Ok(l) => unsafe { alloc(l) },
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn col_free(ptr: *mut u8, size: usize, align: usize) {
    if ptr.is_null() { return; }
    if let Ok(l) = Layout::from_size_align(size.max(1), align.max(1)) { unsafe { dealloc(ptr, l) } }
}

#[inline(always)]
unsafe fn w<'a>(p: *mut World) -> &'a mut World { &mut *p }
#[inline(always)]
unsafe fn f64s<'a>(p: *const f64, n: usize) -> &'a [f64] { if n == 0 { &[] } else { std::slice::from_raw_parts(p, n) } }
#[inline(always)]
unsafe fn u32s<'a>(p: *const u32, n: usize) -> &'a [u32] { if n == 0 { &[] } else { std::slice::from_raw_parts(p, n) } }
#[inline(always)]
fn filt(mem: u32, filter: u32, exclude: u32, flags: u32) -> Filter<'static> {
    Filter { groups: Groups { mem, filter }, exclude, sensors: flags & 1 != 0, skip: &[] }
}
/// A scale from 3 f64 at k, or 1 1 1 for null.
#[inline]
unsafe fn scale_at(k: *const f64) -> V3 {
    if k.is_null() { return V3::ONE; }
    let s = f64s(k, 3);
    v3(s[0], s[1], s[2])
}

// ---------------------------------------------------------------------------------------------
// world

#[no_mangle]
pub extern "C" fn col_world_new(ox: f64, oy: f64, oz: f64) -> *mut World { Box::into_raw(Box::new(World::new(v3(ox, oy, oz)))) }

#[no_mangle]
pub unsafe extern "C" fn col_world_free(p: *mut World) { if !p.is_null() { drop(Box::from_raw(p)); } }

/// Fat-box margin and contact prediction distance (m).
#[no_mangle]
pub unsafe extern "C" fn col_world_params(p: *mut World, margin: f64, prediction: f64) {
    let w = w(p);
    w.margin = margin.max(0.0);
    w.prediction = prediction.max(0.0);
}

/// Speculative contacts on (1) or off (0): see World::speculative.
#[no_mangle]
pub unsafe extern "C" fn col_world_speculative(p: *mut World, on: u32) { w(p).speculative = on != 0; }

/// The current pairs as (a, b, touching) u32 triples at col_pairs_ptr; returns the count.
#[no_mangle]
pub unsafe extern "C" fn col_pairs(p: *mut World) -> u32 { w(p).pairs_flat_fill() }
#[no_mangle]
pub unsafe extern "C" fn col_pairs_ptr(p: *mut World) -> *const u32 { w(p).pairs_flat.as_ptr() }

#[no_mangle]
pub unsafe extern "C" fn col_world_origin(p: *mut World, ox: f64, oy: f64, oz: f64) { w(p).set_origin(v3(ox, oy, oz)); }

/// Build both trees now (every pending insert in, binned SAH).
#[no_mangle]
pub unsafe extern "C" fn col_rebuild(p: *mut World) { w(p).rebuild(); }

/// Heap bytes into out (f64 x3): shapes, colliders and pairs, trees.
#[no_mangle]
pub unsafe extern "C" fn col_world_bytes(p: *mut World, out: *mut f64) {
    let (a, b, c) = w(p).heap_bytes();
    std::ptr::copy_nonoverlapping([a as f64, b as f64, c as f64].as_ptr(), out, 3);
}

/// Broad + narrow phase; returns the number of contact points.
#[no_mangle]
pub unsafe extern "C" fn col_update(p: *mut World) -> i32 {
    let w = w(p);
    w.update();
    w.stats.contacts as i32
}

/// Contact points of the last update: CONTACT_STRIDE f64 each (a, b, feature, dist, n, pa, pb).
#[no_mangle]
pub unsafe extern "C" fn col_contacts_ptr(p: *mut World) -> *const f64 { w(p).contacts_flat.as_ptr() }
#[no_mangle]
pub unsafe extern "C" fn col_contacts_len(p: *mut World) -> u32 { w(p).stats.contacts }

/// Events of the last update: (a, b, kind) u32 triples.
#[no_mangle]
pub unsafe extern "C" fn col_events_ptr(p: *mut World) -> *const u32 { w(p).events.as_ptr() }
#[no_mangle]
pub unsafe extern "C" fn col_events_len(p: *mut World) -> u32 { (w(p).events.len() / 3) as u32 }

/// Stats into out (u32 x 12): pairs, moved, narrow run, narrow reused, contacts, colliders,
/// static tree rebuilds, moving tree rebuilds, static pending, moving pending, static tree
/// incremental inserts, moving tree incremental inserts.
#[no_mangle]
pub unsafe extern "C" fn col_stats(p: *mut World, out: *mut u32) {
    let w = w(p);
    let s = w.stats;
    let live = w.cols.iter().filter(|c| c.live).count() as u32;
    let v = [s.pairs, s.moved, s.narrow_run, s.narrow_reused, s.contacts, live, w.stat.rebuilds, w.dynm.rebuilds,
             w.stat.pending_len() as u32, w.dynm.pending_len() as u32, w.stat.inserts, w.dynm.inserts];
    std::ptr::copy_nonoverlapping(v.as_ptr(), out, v.len());
}

// ---------------------------------------------------------------------------------------------
// shapes

#[no_mangle]
pub unsafe extern "C" fn col_shape_ball(p: *mut World, r: f64) -> i32 {
    if !(r > 0.0 && r.is_finite()) { return -2; }
    w(p).add_shape(Shape::Ball { r }) as i32
}
#[no_mangle]
pub unsafe extern "C" fn col_shape_cuboid(p: *mut World, hx: f64, hy: f64, hz: f64) -> i32 {
    if !(hx > 0.0 && hy > 0.0 && hz > 0.0) { return -2; }
    w(p).add_shape(Shape::Cuboid { h: v3(hx, hy, hz) }) as i32
}
#[no_mangle]
pub unsafe extern "C" fn col_shape_capsule(p: *mut World, hh: f64, r: f64) -> i32 {
    if !(hh >= 0.0 && r > 0.0) { return -2; }
    w(p).add_shape(Shape::Capsule { hh, r }) as i32
}
/// Hull of n points (f64 xyz), rounded by `radius`.
#[no_mangle]
pub unsafe extern "C" fn col_shape_convex(p: *mut World, pts: *const f64, n: u32, radius: f64) -> i32 {
    let s = f64s(pts, 3 * n as usize);
    let v: Vec<V3> = s.chunks_exact(3).map(|c| v3(c[0], c[1], c[2])).collect();
    match ConvexHull::from_points(&v, radius.max(0.0)) {
        Some(h) => w(p).add_shape(Shape::Convex(Box::new(h))) as i32,
        None => -2,
    }
}
/// nx x nz heights (f32, row-major by z), spacing dx, dz; NaN = hole.
#[no_mangle]
pub unsafe extern "C" fn col_shape_heightfield(p: *mut World, nx: u32, nz: u32, dx: f64, dz: f64, h: *const f32) -> i32 {
    if nx < 2 || nz < 2 || !(dx > 0.0 && dz > 0.0) { return -2; }
    let n = (nx * nz) as usize;
    let v = std::slice::from_raw_parts(h, n).to_vec();
    w(p).add_shape(Shape::HeightField(Box::new(HeightField::new(nx, nz, dx, dz, v)))) as i32
}
/// nv vertices (f64 xyz), nt triangles (u32 x3).
#[no_mangle]
pub unsafe extern "C" fn col_shape_trimesh(p: *mut World, vs: *const f64, nv: u32, is: *const u32, nt: u32) -> i32 {
    let v: Vec<V3> = f64s(vs, 3 * nv as usize).chunks_exact(3).map(|c| v3(c[0], c[1], c[2])).collect();
    let t: Vec<[u32; 3]> = u32s(is, 3 * nt as usize).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    if t.is_empty() { return -2; }
    w(p).add_shape(Shape::TriMesh(Box::new(TriMesh::new(v, t)))) as i32
}
/// A convex shape's hull as f64s at col_export_ptr; returns the count (-1: not a convex shape).
/// Layout: nv, nf, ni, volume, centroid (3), inertia per unit density about the centroid (9,
/// row-major); then nv points (xyz); nf planes (nx ny nz d, outward); nf + 1 loop offsets; ni
/// vertex indices (each face's loop counter-clockwise from outside).
#[no_mangle]
pub unsafe extern "C" fn col_shape_convex_export(p: *mut World, sid: u32) -> i32 {
    let w = w(p);
    let Some(Shape::Convex(h)) = w.shape(sid) else { return -1 };
    let ni: usize = h.faces.iter().map(|f| f.verts.len()).sum();
    let (vol, _) = h.mass_props();
    let mut v: Vec<f64> = Vec::with_capacity(16 + 3 * h.pts.len() + 5 * h.faces.len() + 1 + ni);
    v.extend_from_slice(&[h.pts.len() as f64, h.faces.len() as f64, ni as f64, vol, h.centroid.x, h.centroid.y, h.centroid.z]);
    v.extend_from_slice(&h.inertia_tensor());
    for q in &h.pts { v.extend_from_slice(&[q.x, q.y, q.z]); }
    for f in &h.faces { v.extend_from_slice(&[f.n.x, f.n.y, f.n.z, f.d]); }
    let mut o = 0usize;
    v.push(0.0);
    for f in &h.faces { o += f.verts.len(); v.push(o as f64); }
    for f in &h.faces { for &k in &f.verts { v.push(k as f64); } }
    w.export = v;
    w.export.len() as i32
}
#[no_mangle]
pub unsafe extern "C" fn col_export_ptr(p: *mut World) -> *const f64 { w(p).export.as_ptr() }

#[no_mangle]
pub unsafe extern "C" fn col_shape_free(p: *mut World, sid: u32) -> i32 { if w(p).remove_shape(sid) { 0 } else { -1 } }

/// Volume and principal inertia per unit density at scale (sx, sy, sz) into out (f64 x4).
#[no_mangle]
pub unsafe extern "C" fn col_shape_mass(p: *mut World, sid: u32, sx: f64, sy: f64, sz: f64, out: *mut f64) -> i32 {
    let Some(s) = w(p).shape(sid) else { return -1 };
    let k = v3(sx, sy, sz);
    if !s.scale_ok(k) { return -2; }
    let (v, i) = Inst::new(s, k).mass_props();
    std::ptr::copy_nonoverlapping([v, i.x, i.y, i.z].as_ptr(), out, 4);
    0
}

// ---------------------------------------------------------------------------------------------
// colliders

/// A collider of shape sid at pose, scaled by (sx, sy, sz) along the shape's axes. Returns the
/// index (its generation via col_gen); -1 a bad shape, -2 a scale the shape cannot take (balls
/// and rounded hulls: uniform; capsules: sx = sz) or a non-finite box.
#[no_mangle]
pub unsafe extern "C" fn col_add(p: *mut World, sid: u32, pose: *const f64, sx: f64, sy: f64, sz: f64, mem: u32, filter: u32, flags: u32, user: u32) -> i32 {
    let iso = Iso::from_slice(f64s(pose, 7));
    let w = w(p);
    let Some(s) = w.shape(sid) else { return -1 };
    if !s.scale_ok(v3(sx, sy, sz)) { return -2; }
    match w.add_scaled(sid, iso, v3(sx, sy, sz), Groups { mem, filter }, flags, user) {
        Some((i, _)) => i as i32,
        None => -2,
    }
}
/// Re-scale a collider: 0, -1 a bad handle, -2 a scale its shape cannot take.
#[no_mangle]
pub unsafe extern "C" fn col_set_scale(p: *mut World, idx: u32, gen: u32, sx: f64, sy: f64, sz: f64) -> i32 {
    let w = w(p);
    let Some(c) = w.get(idx, gen) else { return -1 };
    if !w.shape(c.shape).map_or(false, |s| s.scale_ok(v3(sx, sy, sz))) { return -2; }
    if w.set_scale(idx, gen, v3(sx, sy, sz)) { 0 } else { -2 }
}
/// A collider's scale (3 f64) into out.
#[no_mangle]
pub unsafe extern "C" fn col_scale(p: *mut World, idx: u32, gen: u32, out: *mut f64) -> i32 {
    let Some(c) = w(p).get(idx, gen) else { return -1 };
    std::ptr::copy_nonoverlapping([c.scale.x, c.scale.y, c.scale.z].as_ptr(), out, 3);
    0
}
#[no_mangle]
pub unsafe extern "C" fn col_gen(p: *mut World, idx: u32) -> u32 { w(p).cols.get(idx as usize).map_or(NONE, |c| c.gen) }
#[no_mangle]
pub unsafe extern "C" fn col_user(p: *mut World, idx: u32) -> u32 { w(p).cols.get(idx as usize).map_or(NONE, |c| c.user) }
#[no_mangle]
pub unsafe extern "C" fn col_remove(p: *mut World, idx: u32, gen: u32) -> i32 { if w(p).remove(idx, gen) { 0 } else { -1 } }

#[no_mangle]
pub unsafe extern "C" fn col_set_pose(p: *mut World, idx: u32, gen: u32, pose: *const f64) -> i32 {
    if w(p).set_pose(idx, gen, Iso::from_slice(f64s(pose, 7)), V3::ZERO) { 0 } else { -1 }
}

/// n poses: handles (idx, gen) u32 pairs, poses 7 f64 each, disps 3 f64 each or null.
/// Returns how many were applied.
#[no_mangle]
pub unsafe extern "C" fn col_set_poses(p: *mut World, n: u32, handles: *const u32, poses: *const f64, disps: *const f64) -> i32 {
    let w = w(p);
    let n = n as usize;
    let h = u32s(handles, 2 * n);
    let ps = f64s(poses, 7 * n);
    let ds = if disps.is_null() { &[][..] } else { f64s(disps, 3 * n) };
    let mut ok = 0;
    for k in 0..n {
        let d = if ds.is_empty() { V3::ZERO } else { v3(ds[3 * k], ds[3 * k + 1], ds[3 * k + 2]) };
        if w.set_pose(h[2 * k], h[2 * k + 1], Iso::from_slice(&ps[7 * k..7 * k + 7]), d) { ok += 1; }
    }
    ok
}

#[no_mangle]
pub unsafe extern "C" fn col_set_groups(p: *mut World, idx: u32, gen: u32, mem: u32, filter: u32) -> i32 {
    if w(p).set_groups(idx, gen, Groups { mem, filter }) { 0 } else { -1 }
}
#[no_mangle]
pub unsafe extern "C" fn col_set_flags(p: *mut World, idx: u32, gen: u32, flags: u32) -> i32 {
    if w(p).set_flags(idx, gen, flags) { 0 } else { -1 }
}
/// The pose (7 f64) of a collider into out.
#[no_mangle]
pub unsafe extern "C" fn col_pose(p: *mut World, idx: u32, gen: u32, out: *mut f64) -> i32 {
    let Some(c) = w(p).get(idx, gen) else { return -1 };
    let i = c.pose;
    std::ptr::copy_nonoverlapping([i.p.x, i.p.y, i.p.z, i.q.x, i.q.y, i.q.z, i.q.w].as_ptr(), out, 7);
    0
}

// ---------------------------------------------------------------------------------------------
// queries (batched)

/// Visit order for a batch: Morton order of the points (x, y, z at `stride`), so neighbouring
/// queries walk the same tree nodes while they are still in cache. Results are per query, so the
/// order never changes an output.
fn morton_order(s: &[f64], stride: usize, n: usize) -> Vec<u32> {
    if n < 64 { return (0..n as u32).collect(); }
    let (mut lo, mut hi) = (V3::splat(f64::INFINITY), V3::splat(f64::NEG_INFINITY));
    for k in 0..n { let p = v3(s[stride * k], s[stride * k + 1], s[stride * k + 2]); lo = lo.min(p); hi = hi.max(p); }
    let ext = (hi - lo).max_elem();
    if !(ext > 0.0 && ext.is_finite()) { return (0..n as u32).collect(); }
    let sc = 1048575.0 / ext;
    #[inline(always)]
    fn spread(x: u64) -> u64 {
        let mut x = x & 0x1f_ffff;
        x = (x | x << 32) & 0x1f00000000ffff;
        x = (x | x << 16) & 0x1f0000ff0000ff;
        x = (x | x << 8) & 0x100f00f00f00f00f;
        x = (x | x << 4) & 0x10c30c30c30c30c3;
        (x | x << 2) & 0x1249249249249249
    }
    let mut keys: Vec<(u64, u32)> = (0..n).map(|k| {
        let q = |a: usize, l: f64| (((s[stride * k + a] - l) * sc) as u64).min(1048575);
        (spread(q(0, lo.x)) | spread(q(1, lo.y)) << 1 | spread(q(2, lo.z)) << 2, k as u32)
    }).collect();
    keys.sort_unstable();
    keys.into_iter().map(|x| x.1).collect()
}

/// Per-ray filters for the ray batches: groups (2 u32 per ray: mem, filter; null = the call's),
/// and skip lists -- `skip` (nskip indices) for every ray, or with `skip_offs` (n + 1 u32, CSR)
/// ray k's own skip[skip_offs[k] .. skip_offs[k + 1]].
struct RayFilters<'a> {
    base: Filter<'static>,
    groups: &'a [u32],
    skip: &'a [u32],
    offs: &'a [u32],
    shared: Vec<u32>,
    own: Vec<u32>,
}
impl<'a> RayFilters<'a> {
    unsafe fn new(n: usize, base: Filter<'static>, groups: *const u32, skip: *const u32, nskip: u32, offs: *const u32) -> Option<RayFilters<'a>> {
        let g = if groups.is_null() { &[][..] } else { u32s(groups, 2 * n) };
        let sk = if skip.is_null() { &[][..] } else { u32s(skip, nskip as usize) };
        let of = if offs.is_null() { &[][..] } else { u32s(offs, n + 1) };
        if !of.is_empty() && (of[0] != 0 || of.windows(2).any(|x| x[1] < x[0]) || of[n] as usize > sk.len()) { return None; }
        let mut shared = Vec::new();
        if of.is_empty() && !sk.is_empty() { shared = sk.to_vec(); shared.sort_unstable(); shared.dedup(); }
        Some(RayFilters { base, groups: g, skip: sk, offs: of, shared, own: Vec::new() })
    }
    /// Ray k's filter.
    fn get(&mut self, k: usize) -> Filter<'_> {
        let mut f = self.base;
        if !self.groups.is_empty() { f.groups = Groups { mem: self.groups[2 * k], filter: self.groups[2 * k + 1] }; }
        let skip: &[u32] = if !self.offs.is_empty() {
            let s = &self.skip[self.offs[k] as usize..self.offs[k + 1] as usize];
            if s.len() <= 8 { s } else {
                self.own.clear();
                self.own.extend_from_slice(s);
                self.own.sort_unstable();
                &self.own
            }
        } else { &self.shared };
        Filter { skip, ..f }
    }
}

/// n rays (ox oy oz dx dy dz tmax, 7 f64 each). out: 6 f64 per ray (t, nx, ny, nz, index, feature),
/// index -1 for a miss. `mode` 0: closest hit (solid), 1: closest hit (hollow: exits from inside),
/// 2: blocked or not only (t = 0 / -1). Per-ray groups and skips: see RayFilters (all null: the
/// call's mem / filter / exclude for every ray). Returns the number of hits; -2 bad offsets.
#[no_mangle]
pub unsafe extern "C" fn col_cast_rays(p: *mut World, n: u32, rays: *const f64, mode: u32, mem: u32, filter: u32, exclude: u32, qflags: u32,
                                       groups: *const u32, skip: *const u32, nskip: u32, skip_offs: *const u32, out: *mut f64) -> i32 {
    let w = w(p);
    let Some(mut rf) = RayFilters::new(n as usize, filt(mem, filter, exclude, qflags), groups, skip, nskip, skip_offs) else { return -2 };
    let r = f64s(rays, 7 * n as usize);
    let out = std::slice::from_raw_parts_mut(out, 6 * n as usize);
    let mut hits = 0;
    for k in morton_order(r, 7, n as usize) {
        let k = k as usize;
        let f = rf.get(k);
        let x = &r[7 * k..7 * k + 7];
        let (o, d) = (v3(x[0], x[1], x[2]), v3(x[3], x[4], x[5]));
        let o6 = &mut out[6 * k..6 * k + 6];
        if mode == 2 {
            let b = w.ray_blocked(o, d, x[6], &f);
            hits += b as i32;
            o6.copy_from_slice(&[if b { 0.0 } else { -1.0 }, 0.0, 0.0, 0.0, if b { 0.0 } else { -1.0 }, 0.0]);
            continue;
        }
        match w.cast_ray(o, d, x[6], mode == 0, &f) {
            Some((i, h)) => {
                hits += 1;
                o6.copy_from_slice(&[h.t, h.n.x, h.n.y, h.n.z, i as f64, h.feature as f64]);
            }
            None => o6.copy_from_slice(&[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]),
        }
    }
    hits
}

/// Every collider along each of n rays (one hit per collider, its first; `solid` as mode 0 vs 1
/// above), the max_hits nearest per ray sorted by t then index. Results as CSR in world buffers:
/// offsets (n + 1 u32) at col_batch_offsets, hits (6 f64 each: t, n, index, feature) at
/// col_batch_hits. Filters as col_cast_rays. Returns the total number of hits; -2 bad offsets.
#[no_mangle]
pub unsafe extern "C" fn col_cast_rays_all(p: *mut World, n: u32, rays: *const f64, solid: u32, max_hits: u32, mem: u32, filter: u32, exclude: u32, qflags: u32,
                                           groups: *const u32, skip: *const u32, nskip: u32, skip_offs: *const u32) -> i32 {
    let w = w(p);
    let n = n as usize;
    let Some(mut rf) = RayFilters::new(n, filt(mem, filter, exclude, qflags), groups, skip, nskip, skip_offs) else { return -2 };
    let r = f64s(rays, 7 * n);
    let mut per: Vec<Vec<(u32, crate::shape::RayHit)>> = vec![Vec::new(); n];
    let mut tmp = Vec::new();
    for k in morton_order(r, 7, n) {
        let k = k as usize;
        let f = rf.get(k);
        let x = &r[7 * k..7 * k + 7];
        w.cast_ray_all(v3(x[0], x[1], x[2]), v3(x[3], x[4], x[5]), x[6], solid != 0, max_hits as usize, &f, &mut tmp);
        per[k] = tmp.clone();
    }
    let mut offs = Vec::with_capacity(n + 1);
    let mut hits = Vec::new();
    offs.push(0u32);
    for v in &per {
        for (i, h) in v { hits.extend_from_slice(&[h.t, h.n.x, h.n.y, h.n.z, *i as f64, h.feature as f64]); }
        offs.push((hits.len() / 6) as u32);
    }
    w.batch_offsets = offs;
    w.batch_hits = hits;
    (w.batch_hits.len() / 6) as i32
}
#[no_mangle]
pub unsafe extern "C" fn col_batch_hits(p: *mut World) -> *const f64 { w(p).batch_hits.as_ptr() }

/// n rays against shape sid alone, in its own frame at scale (sx, sy, sz): 6 f64 out per ray (t,
/// n, 0, 0; t -1 for a miss). `method` picks a sharp hull's ray (hull::RAY_*: 0 auto, 1 planes,
/// 2 GJK, 3 face BVH); other shapes ignore it. For benchmarks and cross-checks. Returns hits.
#[no_mangle]
pub unsafe extern "C" fn col_shape_rays(p: *mut World, sid: u32, n: u32, rays: *const f64, method: u32, solid: u32, sx: f64, sy: f64, sz: f64, out: *mut f64) -> i32 {
    let w = w(p);
    let Some(s) = w.shape(sid) else { return -1 };
    let k = v3(sx, sy, sz);
    if !s.scale_ok(k) { return -2; }
    let i = Inst::new(s, k);
    let r = f64s(rays, 7 * n as usize);
    let out = std::slice::from_raw_parts_mut(out, 6 * n as usize);
    let mut hits = 0;
    for j in 0..n as usize {
        let x = &r[7 * j..7 * j + 7];
        let (o, d) = (v3(x[0], x[1], x[2]), v3(x[3], x[4], x[5]));
        let h = match (s, method) {
            (Shape::Convex(c), m) if m != 0 && c.radius == 0.0 => {
                let (ol, dl) = (o.div_elem(k), d.div_elem(k));
                c.ray_with(m, ol, dl, x[6], solid != 0).map(|mut h| { if !k.is_uniform() { h.n = h.n.div_elem(k).norm_or(h.n); } h })
            }
            _ => i.ray(o, d, x[6], solid != 0),
        };
        match h {
            Some(h) => { hits += 1; out[6 * j..6 * j + 6].copy_from_slice(&[h.t, h.n.x, h.n.y, h.n.z, 0.0, 0.0]); }
            None => out[6 * j..6 * j + 6].copy_from_slice(&[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        }
    }
    hits
}

/// Colliders overlapping a world box (6 f64: min, max); writes up to cap indices, returns the total.
#[no_mangle]
pub unsafe extern "C" fn col_intersect_aabb(p: *mut World, b: *const f64, mem: u32, filter: u32, exclude: u32, qflags: u32, out: *mut u32, cap: u32) -> i32 {
    let w = w(p);
    let s = f64s(b, 6);
    let bx = Aabb::new(v3(s[0], s[1], s[2]), v3(s[3], s[4], s[5]));
    let mut v = Vec::new();
    w.intersect_aabb(&bx, &filt(mem, filter, exclude, qflags), &mut v);
    let m = v.len().min(cap as usize);
    std::ptr::copy_nonoverlapping(v.as_ptr(), out, m);
    v.len() as i32
}

/// Batched box queries (area of interest, AoE): n boxes (6 f64 each). Results as CSR into
/// world-owned buffers: offsets (n + 1 u32) at col_batch_offsets, indices at col_batch_items.
/// Returns the total number of results.
#[no_mangle]
pub unsafe extern "C" fn col_intersect_aabbs(p: *mut World, n: u32, b: *const f64, mem: u32, filter: u32, qflags: u32) -> i32 {
    let w = w(p);
    let s = f64s(b, 6 * n as usize);
    let n = n as usize;
    let mut offs = vec![0u32; n + 1];
    let mut items: Vec<u32> = Vec::new();
    let mut tmp: Vec<u32> = Vec::new();
    let f = filt(mem, filter, NONE, qflags);
    // Morton order for the walk, CSR in the caller's order
    let mut per: Vec<(u32, u32)> = vec![(0, 0); n];
    let mut flat: Vec<u32> = Vec::new();
    let centres: Vec<f64> = (0..n).flat_map(|k| [(s[6 * k] + s[6 * k + 3]) * 0.5, (s[6 * k + 1] + s[6 * k + 4]) * 0.5, (s[6 * k + 2] + s[6 * k + 5]) * 0.5]).collect();
    for k in morton_order(&centres, 3, n) {
        let k = k as usize;
        tmp.clear();
        let bx = Aabb::new(v3(s[6 * k], s[6 * k + 1], s[6 * k + 2]), v3(s[6 * k + 3], s[6 * k + 4], s[6 * k + 5]));
        w.intersect_aabb(&bx, &f, &mut tmp);
        tmp.sort_unstable();
        per[k] = (flat.len() as u32, tmp.len() as u32);
        flat.extend_from_slice(&tmp);
    }
    for k in 0..n {
        let (a, c) = per[k];
        items.extend_from_slice(&flat[a as usize..(a + c) as usize]);
        offs[k + 1] = items.len() as u32;
    }
    w.batch_offsets = offs;
    w.batch_items = items;
    w.batch_items.len() as i32
}
#[no_mangle]
pub unsafe extern "C" fn col_batch_offsets(p: *mut World) -> *const u32 { w(p).batch_offsets.as_ptr() }
#[no_mangle]
pub unsafe extern "C" fn col_batch_items(p: *mut World) -> *const u32 { w(p).batch_items.as_ptr() }

/// Colliders shape `sid` at `pose` and scale (3 f64 at `scale`, null = 1) overlaps (exact); up to
/// cap indices, returns the total.
#[no_mangle]
pub unsafe extern "C" fn col_intersect_shape(p: *mut World, sid: u32, pose: *const f64, scale: *const f64, mem: u32, filter: u32, exclude: u32, qflags: u32, out: *mut u32, cap: u32) -> i32 {
    let w = w(p);
    let Some(s) = w.shape(sid) else { return -1 };
    let k = scale_at(scale);
    if !s.scale_ok(k) { return -2; }
    let mut v = Vec::new();
    w.intersect_shape(Inst::new(s, k), &Iso::from_slice(f64s(pose, 7)), &filt(mem, filter, exclude, qflags), &mut v);
    let m = v.len().min(cap as usize);
    std::ptr::copy_nonoverlapping(v.as_ptr(), out, m);
    v.len() as i32
}

/// Sweep shape `sid` (at scale: 3 f64, null = 1) from `pose` by disp (3 f64), t in [0, tmax]. out
/// (11 f64): t, index, n (3), pa (3, on the swept shape), pb (3, on the hit collider). Returns 1
/// on a hit, 0 none.
#[no_mangle]
pub unsafe extern "C" fn col_cast_shape(p: *mut World, sid: u32, pose: *const f64, scale: *const f64, disp: *const f64, tmax: f64, target: f64,
                                        mem: u32, filter: u32, exclude: u32, qflags: u32, out: *mut f64) -> i32 {
    let w = w(p);
    let Some(s) = w.shape(sid) else { return -1 };
    let k = scale_at(scale);
    if !s.scale_ok(k) { return -2; }
    let d = f64s(disp, 3);
    match w.cast_shape(Inst::new(s, k), &Iso::from_slice(f64s(pose, 7)), v3(d[0], d[1], d[2]), tmax, target.max(0.0), &filt(mem, filter, exclude, qflags)) {
        Some((i, t)) => {
            let v = [t.t, i as f64, t.n.x, t.n.y, t.n.z, t.pa.x, t.pa.y, t.pa.z, t.pb.x, t.pb.y, t.pb.z];
            std::ptr::copy_nonoverlapping(v.as_ptr(), out, 11);
            1
        }
        None => 0,
    }
}

/// n points (3 f64); out 6 f64 each: closest point (3), signed distance, index (-1: nothing within
/// maxd), feature. Returns how many found something.
#[no_mangle]
pub unsafe extern "C" fn col_project_points(p: *mut World, n: u32, pts: *const f64, maxd: f64, solid: u32,
                                            mem: u32, filter: u32, exclude: u32, qflags: u32, out: *mut f64) -> i32 {
    let w = w(p);
    let f = filt(mem, filter, exclude, qflags);
    let s = f64s(pts, 3 * n as usize);
    let out = std::slice::from_raw_parts_mut(out, 6 * n as usize);
    let mut found = 0;
    for k in morton_order(s, 3, n as usize) {
        let k = k as usize;
        let q = v3(s[3 * k], s[3 * k + 1], s[3 * k + 2]);
        let o6 = &mut out[6 * k..6 * k + 6];
        match w.project_point(q, maxd, solid != 0, &f) {
            Some((i, pr, d)) => {
                found += 1;
                o6.copy_from_slice(&[pr.point.x, pr.point.y, pr.point.z, d, i as f64, pr.feature as f64]);
            }
            None => o6.copy_from_slice(&[0.0, 0.0, 0.0, f64::INFINITY, -1.0, 0.0]),
        }
    }
    found
}

// ---------------------------------------------------------------------------------------------
// characters

/// Move n character colliders (handles: (idx, gen) pairs) by desired motions (3 f64 each).
/// opts (9 f64): up (3), offset, climb_cos, step_height, step_width, snap, iterations.
/// `apply` 1: set each collider's pose to the result (later characters see earlier ones).
/// out 8 f64 each: translation (3), grounded (0/1), ground normal (3), ground index (-1 none).
/// Returns how many moved (valid handles).
#[no_mangle]
pub unsafe extern "C" fn col_move_characters(p: *mut World, n: u32, handles: *const u32, desired: *const f64, opts: *const f64,
                                             apply: u32, mem: u32, filter: u32, qflags: u32, out: *mut f64) -> i32 {
    let w = w(p);
    let n = n as usize;
    let h = u32s(handles, 2 * n);
    let d = f64s(desired, 3 * n);
    let o = f64s(opts, 9);
    let opt = CharacterOptions {
        up: v3(o[0], o[1], o[2]).norm_or(V3::Y), offset: o[3].max(0.0), climb_cos: o[4], step_height: o[5].max(0.0),
        step_width: o[6].max(0.0), snap: o[7].max(0.0), iterations: (o[8] as u32).clamp(1, 16),
    };
    let out = std::slice::from_raw_parts_mut(out, 8 * n);
    let mut moved = 0;
    for k in 0..n {
        let (idx, gen) = (h[2 * k], h[2 * k + 1]);
        let o8 = &mut out[8 * k..8 * k + 8];
        let Some(c) = w.get(idx, gen) else { o8.copy_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]); continue };
        let pose = c.pose;
        let Some(s) = w.inst(idx) else { continue };
        let was = w.grounded.get(idx as usize).copied().unwrap_or(0) != 0;
        let f = Filter { groups: Groups { mem, filter }, exclude: idx, sensors: qflags & 1 != 0, skip: &[] };
        let m = w.move_character(s, &pose, v3(d[3 * k], d[3 * k + 1], d[3 * k + 2]), &opt, &f, was);
        if w.grounded.len() <= idx as usize { w.grounded.resize(idx as usize + 1, 0); }
        w.grounded[idx as usize] = m.grounded as u8;
        if apply != 0 { w.set_pose(idx, gen, Iso { p: pose.p + m.translation, q: pose.q }, m.translation); }
        moved += 1;
        o8.copy_from_slice(&[m.translation.x, m.translation.y, m.translation.z, m.grounded as u8 as f64,
                             m.ground_n.x, m.ground_n.y, m.ground_n.z, if m.ground == NONE { -1.0 } else { m.ground as f64 }]);
    }
    moved
}

// ---------------------------------------------------------------------------------------------
// determinism self-test

/// The hash `selftest(1)` gives natively (cargo test checks it); the wasm build must give the same
/// (vitest checks it). Update both when a deliberate change moves any output bit.
pub const SELFTEST_1: u64 = 0xae74397b887c70ce;

/// Build a mixed scene (every shape kind, rotations, 950 km from the origin), run updates, rays,
/// shape casts, projections and character moves, and hash every output bit (FNV-1a 64). Only
/// + - * / sqrt in the scene generation, so it is the same scene everywhere.
pub fn selftest(seed: u32) -> u64 {
    use crate::character::CharacterOptions;
    use crate::math::Quat;
    use crate::world::{F_STATIC, F_SENSOR};
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |x: u64| { for k in 0..8 { h ^= (x >> (8 * k)) & 0xff; h = h.wrapping_mul(0x100000001b3); } };
    let mut s = seed as u64 | 1;
    let mut r = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 11) as f64 / (1u64 << 53) as f64 };
    let far = v3(950_000.0, 0.0, -950_000.0);
    let mut w = World::new(far);
    let (nx, nz) = (33u32, 33u32);
    let mut hs = Vec::new();
    for j in 0..nz { for i in 0..nx { let (x, z) = (i as f64 / 8.0 - 2.0, j as f64 / 8.0 - 2.0); hs.push((x * x * 0.3 - z * 0.5 + x * z * 0.2) as f32); } }
    let hf = w.add_shape(Shape::HeightField(Box::new(HeightField::new(nx, nz, 2.0, 2.0, hs))));
    w.add(hf, Iso::at(far + v3(-10.0, -3.0, -10.0)), Groups::ALL, F_STATIC, 0);
    let pts: Vec<V3> = (0..24).map(|_| v3(r() - 0.5, r() - 0.5, r() - 0.5)).collect();
    let mesh_v = vec![v3(-3.0, 0.0, -3.0), v3(3.0, 0.0, -3.0), v3(3.0, 0.5, 3.0), v3(-3.0, 0.5, 3.0), v3(0.0, 2.0, 0.0)];
    let shapes = [
        w.add_shape(Shape::Ball { r: 0.4 }),
        w.add_shape(Shape::Cuboid { h: v3(0.5, 0.3, 0.7) }),
        w.add_shape(Shape::Capsule { hh: 0.5, r: 0.25 }),
        w.add_shape(Shape::Convex(Box::new(ConvexHull::from_points(&pts, 0.0).unwrap()))),
        w.add_shape(Shape::Convex(Box::new(ConvexHull::from_points(&pts, 0.05).unwrap()))),
        w.add_shape(Shape::TriMesh(Box::new(TriMesh::new(mesh_v, vec![[0, 2, 1], [0, 3, 2], [0, 4, 1], [1, 4, 2]])))),
    ];
    let rq = |r: &mut dyn FnMut() -> f64| Quat { x: r() - 0.5, y: r() - 0.5, z: r() - 0.5, w: r() - 0.5 }.normalized();
    let mut dyns = Vec::new();
    for i in 0..300u32 {
        let k = (i % 6) as usize;
        let st = k == 5 || i % 4 == 0;
        let p = far + v3(r() * 50.0 - 5.0, r() * 4.0, r() * 50.0 - 5.0);
        let fl = if st { F_STATIC } else if i % 17 == 0 { F_SENSOR } else { 0 };
        let (idx, gen) = w.add(shapes[k], Iso::new(p, rq(&mut r)), Groups::ALL, fl, i).unwrap();
        if !st { dyns.push((idx, gen)); }
    }
    for _ in 0..20 {
        for &(i, g) in &dyns {
            let c = w.get(i, g).unwrap().pose;
            let dq = Quat { x: (r() - 0.5) * 0.1, y: (r() - 0.5) * 0.1, z: (r() - 0.5) * 0.1, w: 1.0 };
            let np = Iso::new(c.p + v3(r() - 0.5, (r() - 0.5) * 0.3, r() - 0.5) * 0.3, dq.mul(c.q).normalized());
            w.set_pose(i, g, np, V3::ZERO);
        }
        w.update();
        for x in &w.contacts_flat { eat(x.to_bits()); }
        for &e in &w.events { eat(e as u64); }
    }
    let f = Filter::default();
    for _ in 0..300 {
        let o = far + v3(r() * 60.0 - 10.0, r() * 6.0 + 1.0, r() * 60.0 - 10.0);
        let d = v3(r() - 0.5, r() - 0.7, r() - 0.5);
        if let Some((i, hit)) = w.cast_ray(o, d, 40.0, true, &f) { eat(i as u64); eat(hit.t.to_bits()); eat(hit.n.x.to_bits()); eat(hit.n.y.to_bits()); eat(hit.n.z.to_bits()); }
        if let Some((i, pr, d)) = w.project_point(o, 20.0, false, &f) { eat(i as u64); eat(pr.point.x.to_bits()); eat(pr.point.z.to_bits()); eat(d.to_bits()); }
    }
    let probe = w.add_shape(Shape::Capsule { hh: 0.4, r: 0.3 });
    for _ in 0..100 {
        let p = Iso::new(far + v3(r() * 50.0, r() * 6.0 + 2.0, r() * 50.0), rq(&mut r));
        if let Some((i, t)) = w.cast_shape(Inst::from(w.shape(probe).unwrap()), &p, v3(r() - 0.5, -2.0, r() - 0.5) * 5.0, 1.0, 0.01, &f) {
            eat(i as u64); eat(t.t.to_bits()); eat(t.n.y.to_bits()); eat(t.pb.x.to_bits());
        }
    }
    let o = CharacterOptions::default();
    for c in 0..20 {
        let mut p = Iso::at(far + v3(c as f64 * 2.0 + 1.0, 8.0, 15.0));
        let mut g = false;
        for _ in 0..30 {
            let m = w.move_character(Inst::from(w.shape(probe).unwrap()), &p, v3(0.12, -0.2, 0.05), &o, &f, g);
            p.p += m.translation;
            g = m.grounded;
            eat(m.translation.x.to_bits()); eat(m.translation.y.to_bits()); eat(m.translation.z.to_bits()); eat(g as u64);
        }
    }

    // scaled instances (one library shape each, many sizes), streamed in after the trees are
    // built (incremental inserts), a closed mesh's signed distance, the face-BVH hull ray,
    // all-hits rays with skip lists
    let mut sp = Vec::new();
    {
        // a closed rock: an octahedron subdivided once, radially bumped
        let mut v = vec![v3(1.0, 0.0, 0.0), v3(-1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, -1.0, 0.0), v3(0.0, 0.0, 1.0), v3(0.0, 0.0, -1.0)];
        let mut t: Vec<[u32; 3]> = vec![[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]];
        let mut mid = std::collections::BTreeMap::new();
        let mut nt = Vec::new();
        for x in &t {
            let mut m = [0u32; 3];
            for e in 0..3 {
                let (a, b) = (x[e].min(x[(e + 1) % 3]), x[e].max(x[(e + 1) % 3]));
                m[e] = *mid.entry((a, b)).or_insert_with(|| { v.push((v[a as usize] + v[b as usize]).norm_or(V3::Y)); (v.len() - 1) as u32 });
            }
            nt.extend_from_slice(&[[x[0], m[0], m[2]], [x[1], m[1], m[0]], [x[2], m[2], m[1]], [m[0], m[1], m[2]]]);
        }
        t = nt;
        for p in v.iter_mut() { *p = *p * (0.7 + 0.6 * r()); }
        let rock = w.add_shape(Shape::TriMesh(Box::new(TriMesh::new(v, t))));
        let big: Vec<V3> = (0..160).map(|_| v3(r() - 0.5, (r() - 0.5) * 0.6, r() - 0.5).norm_or(V3::Y)).collect();
        let big = w.add_shape(Shape::Convex(Box::new(ConvexHull::from_points(&big, 0.0).unwrap())));
        let lib = [(rock, 0u32), (big, 0), (shapes[1], 0), (shapes[2], 1), (shapes[0], 2), (shapes[4], 2)];
        for i in 0..60u32 {
            let (sid, kind) = lib[(i % 6) as usize];
            let f = 0.5 + 1.5 * r();
            let k = match kind { 0 => v3(f, 0.5 + r(), 0.5 + 1.5 * r()), 1 => v3(f, 0.5 + r(), f), _ => V3::splat(f) };
            let p = far + v3(r() * 50.0 - 5.0, r() * 4.0, r() * 50.0 - 5.0);
            let st = i % 3 != 0;
            let (idx, gen) = w.add_scaled(sid, Iso::new(p, rq(&mut r)), k, Groups { mem: 1 << (i % 4), filter: u32::MAX }, if st { F_STATIC } else { 0 }, 1000 + i).unwrap();
            if !st { sp.push((idx, gen)); }
        }
    }
    for step in 0..6 {
        for &(i, g) in &sp {
            let c = w.get(i, g).unwrap().pose;
            w.set_pose(i, g, Iso::new(c.p + v3(r() - 0.5, (r() - 0.5) * 0.3, r() - 0.5) * 0.3, c.q), V3::ZERO);
            if step == 3 { let k = w.get(i, g).unwrap().scale; w.set_scale(i, g, k * 1.1); }
        }
        w.update();
        for x in &w.contacts_flat { eat(x.to_bits()); }
        for &e in &w.events { eat(e as u64); }
    }
    eat(w.stat.inserts as u64); eat(w.stat.rebuilds as u64);
    let mut hits = Vec::new();
    for q in 0..200u32 {
        let o = far + v3(r() * 60.0 - 10.0, r() * 6.0 + 1.0, r() * 60.0 - 10.0);
        let d = v3(r() - 0.5, r() - 0.7, r() - 0.5);
        let skip: Vec<u32> = (0..(q % 5)).map(|j| 300 + (q * 7 + j * 13) % 60).collect();
        let mut skip_s = skip.clone();
        skip_s.sort_unstable();
        let f = Filter { groups: Groups { mem: u32::MAX, filter: 1 << (q % 4) | 1 << ((q / 4) % 4) }, skip: &skip_s, ..Filter::default() };
        w.cast_ray_all(o, d, 40.0, q % 2 == 0, 4, &f, &mut hits);
        for (i, hit) in &hits { eat(*i as u64); eat(hit.t.to_bits()); eat(hit.n.x.to_bits()); eat(hit.n.y.to_bits()); eat(hit.n.z.to_bits()); }
        if let Some((i, pr, d)) = w.project_point(o, 20.0, false, &f) { eat(i as u64); eat(pr.point.x.to_bits()); eat(pr.point.y.to_bits()); eat(d.to_bits()); }
    }
    let probe = w.add_shape(Shape::Capsule { hh: 0.4, r: 0.3 });
    let pk = v3(1.4, 0.8, 1.4);
    for _ in 0..60 {
        let p = Iso::new(far + v3(r() * 50.0, r() * 6.0 + 2.0, r() * 50.0), rq(&mut r));
        if let Some((i, t)) = w.cast_shape(Inst::new(w.shape(probe).unwrap(), pk), &p, v3(r() - 0.5, -2.0, r() - 0.5) * 5.0, 1.0, 0.01, &f) {
            eat(i as u64); eat(t.t.to_bits()); eat(t.n.y.to_bits()); eat(t.pb.x.to_bits());
        }
    }
    for c in 0..10 {
        let mut p = Iso::at(far + v3(c as f64 * 4.0 + 1.0, 8.0, 25.0));
        let mut g = false;
        for _ in 0..30 {
            let m = w.move_character(Inst::new(w.shape(probe).unwrap(), pk), &p, v3(0.12, -0.2, 0.05), &o, &f, g);
            p.p += m.translation;
            g = m.grounded;
            eat(m.translation.x.to_bits()); eat(m.translation.y.to_bits()); eat(m.translation.z.to_bits()); eat(g as u64);
        }
    }
    h
}

/// selftest(seed) into out (lo, hi u32).
#[no_mangle]
pub unsafe extern "C" fn col_selftest(seed: u32, out: *mut u32) {
    let h = selftest(seed);
    *out = h as u32;
    *out.add(1) = (h >> 32) as u32;
}

#[cfg(test)]
mod tests {
    #[test]
    fn selftest_hash_is_pinned() {
        let h = super::selftest(1);
        assert_eq!(h, super::selftest(1), "not even reproducible in-process");
        assert_eq!(h, super::SELFTEST_1, "selftest(1) = {h:#018x}");
    }
}
