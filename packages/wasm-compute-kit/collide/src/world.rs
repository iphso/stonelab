//! The collision world: shapes, colliders, broad phase, pairs, contacts, events, queries.
//!
//! Per step (`update`):
//! 1. Both trees refit (one reverse pass each; a rebuild only when pending inserts or SAH
//!    degradation call for it).
//! 2. Every collider whose *fat* box changed this step queries the moving tree (and, if it moves
//!    itself, the static tree) for new pairs. A pair of two moved colliders is found by the lower
//!    index only.
//! 3. Pairs whose fat boxes separated, or whose collider was removed or disabled, are dropped.
//! 4. Narrow phase per pair -- skipped when neither collider's pose changed (its manifold is
//!    reused), which is most pairs in a world of idle props and parked players.
//! 5. Touch transitions become events (contact started / stopped, sensor enter / exit).
//!
//! Everything iterates vectors in index order; the pair map is only ever looked up, never
//! iterated, so the order of work -- and every output bit -- is the same natively and in wasm.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::bvh::Bvh;
use crate::gjk::{self, Toi};
use crate::math::{fmin, Aabb, Iso, V3};
use crate::narrow::{self, ContactPoint};
use crate::shape::{Inst, Projection, RayHit, Shape};

/// Lives in the static tree: found by moving colliders, never pairs with another static one.
pub const F_STATIC: u32 = 1;
/// Overlaps are reported as sensor events; no contact points.
pub const F_SENSOR: u32 = 2;
/// Out of the broad phase and every query until re-enabled.
pub const F_DISABLED: u32 = 4;
/// In the trees for queries (rays, casts, the character controller) but pairs only with sensors:
/// no contact manifolds. For kinematic characters, whose motion comes from queries anyway --
/// an MMO's players and NPCs walking among thousands of props cost nothing in the narrow phase,
/// and still get trigger-volume events.
pub const F_QUERY_ONLY: u32 = 8;

pub const EV_CONTACT_START: u32 = 1;
pub const EV_CONTACT_STOP: u32 = 2;
pub const EV_SENSOR_ENTER: u32 = 3;
pub const EV_SENSOR_EXIT: u32 = 4;

pub const NONE: u32 = u32::MAX;

/// Rapier's interaction groups: a and b interact iff each one's membership meets the other's filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Groups {
    pub mem: u32,
    pub filter: u32,
}
impl Groups {
    pub const ALL: Groups = Groups { mem: u32::MAX, filter: u32::MAX };
    #[inline(always)]
    pub fn test(self, o: Groups) -> bool { (self.mem & o.filter) != 0 && (o.mem & self.filter) != 0 }
}

/// A query's filter: groups, a collider to skip (the caller's own), more to skip (`skip`: sorted
/// when longer than 8, for a binary search), and whether sensors count.
#[derive(Clone, Copy, Debug)]
pub struct Filter<'a> {
    pub groups: Groups,
    pub exclude: u32,
    pub sensors: bool,
    pub skip: &'a [u32],
}
impl Default for Filter<'static> {
    fn default() -> Self { Filter { groups: Groups::ALL, exclude: NONE, sensors: false, skip: &[] } }
}
impl<'a> Filter<'a> {
    #[inline(always)]
    pub fn skips(&self, idx: u32) -> bool {
        idx == self.exclude || (!self.skip.is_empty() && if self.skip.len() <= 8 { self.skip.contains(&idx) } else { self.skip.binary_search(&idx).is_ok() })
    }
}

pub struct Collider {
    pub shape: u32,
    pub pose: Iso,
    /// Scale of the shape along its local axes (1 1 1: as built). See `Inst`.
    pub scale: V3,
    pub groups: Groups,
    pub flags: u32,
    pub user: u32,
    pub gen: u32,
    pub live: bool,
    /// World box of the shape at `pose`, and the enlarged box the tree holds.
    pub tight: Aabb,
    pub fat: Aabb,
    /// Fat box changed since the last update (needs a pair query).
    moved: bool,
    /// Pose changed since the last update (its pairs need a fresh manifold).
    touched: bool,
    /// Speculative reach (m): |disp| of its last set_pose when the world is speculative, else 0.
    /// A pair's contacts are made within prediction + both reaches.
    pub reach: f64,
}

impl Collider {
    #[inline(always)]
    pub fn is_static(&self) -> bool { self.flags & F_STATIC != 0 }
    #[inline(always)]
    fn active(&self) -> bool { self.live && self.flags & F_DISABLED == 0 }
}

/// Do two colliders' flags let them pair? (static-static never; query-only only with a sensor)
#[inline(always)]
fn may_pair(fa: u32, fb: u32) -> bool {
    if fa & fb & F_STATIC != 0 { return false; }
    if (fa | fb) & F_QUERY_ONLY != 0 && (fa | fb) & F_SENSOR == 0 { return false; }
    true
}

struct Pair {
    a: u32,
    b: u32,
    ga: u32,
    gb: u32,
    touching: bool,
    sensor: bool,
    /// Contacts from the last narrow phase (reused while neither pose changes).
    contacts: Vec<ContactPoint>,
}

#[derive(Default)]
struct SplitMix(u64);
impl Hasher for SplitMix {
    fn finish(&self) -> u64 {
        let mut z = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn write(&mut self, b: &[u8]) { for &x in b { self.0 = (self.0 << 8) | x as u64; } }
    fn write_u64(&mut self, x: u64) { self.0 = x; }
}
type PairMap = HashMap<u64, u32, BuildHasherDefault<SplitMix>>;

#[inline(always)]
fn key(a: u32, b: u32) -> u64 { ((a as u64) << 32) | b as u64 }

/// Values per contact point in `contacts_flat`: a, b, feature, dist, n (3), pa (3), pb (3).
pub const CONTACT_STRIDE: usize = 13;

pub struct World {
    pub origin: V3,
    pub shapes: Vec<Option<Shape>>,
    shape_refs: Vec<u32>,
    free_shapes: Vec<u32>,
    pub cols: Vec<Collider>,
    free: Vec<u32>,
    pub stat: Bvh,
    pub dynm: Bvh,
    /// Fat-box pad (m): a collider re-enters its tree only after moving this far.
    pub margin: f64,
    /// Contacts are made this far apart (m). The fat boxes always hold the tight box grown by
    /// it (plus the collider's reach), so every pair within prediction is in the pair list.
    pub prediction: f64,
    /// Speculative contacts: a collider's expected motion (set_pose's disp) widens its pairs'
    /// contact distance by |disp| -- predictive contacts for a solver (made before they touch).
    pub speculative: bool,
    /// (a, b, touching) triples of the current pairs (filled by `pairs_flat_fill`).
    pub pairs_flat: Vec<u32>,
    /// Scratch output of `col_shape_convex_export`.
    pub export: Vec<f64>,
    moved: Vec<u32>,
    pairs: Vec<Pair>,
    map: PairMap,
    /// Outputs of the last update.
    pub contacts_flat: Vec<f64>,
    pub events: Vec<u32>,
    pub stats: Stats,
    /// Per collider index: grounded after its last character move (for snapping).
    pub grounded: Vec<u8>,
    /// CSR results of the last batched overlap query.
    pub batch_offsets: Vec<u32>,
    pub batch_items: Vec<u32>,
    /// Hits of the last all-hits ray batch (6 f64 each, CSR by batch_offsets).
    pub batch_hits: Vec<f64>,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub pairs: u32,
    pub moved: u32,
    pub narrow_run: u32,
    pub narrow_reused: u32,
    pub contacts: u32,
}

impl World {
    pub fn new(origin: V3) -> World {
        World {
            origin, shapes: Vec::new(), shape_refs: Vec::new(), free_shapes: Vec::new(),
            cols: Vec::new(), free: Vec::new(), stat: Bvh::new(origin), dynm: Bvh::new(origin),
            margin: 0.1, prediction: 0.02, speculative: false, pairs_flat: Vec::new(), export: Vec::new(), moved: Vec::new(), pairs: Vec::new(), map: PairMap::default(),
            contacts_flat: Vec::new(), events: Vec::new(), stats: Stats::default(), grounded: Vec::new(),
            batch_offsets: Vec::new(), batch_items: Vec::new(), batch_hits: Vec::new(),
        }
    }

    // ------------------------------------------------------------------------------------------
    // shapes

    pub fn add_shape(&mut self, s: Shape) -> u32 {
        if let Some(i) = self.free_shapes.pop() {
            self.shapes[i as usize] = Some(s);
            self.shape_refs[i as usize] = 0;
            return i;
        }
        self.shapes.push(Some(s));
        self.shape_refs.push(0);
        (self.shapes.len() - 1) as u32
    }

    /// Drop a shape no collider uses; false if it is in use or unknown.
    pub fn remove_shape(&mut self, sid: u32) -> bool {
        let i = sid as usize;
        if i >= self.shapes.len() || self.shapes[i].is_none() || self.shape_refs[i] != 0 { return false; }
        self.shapes[i] = None;
        self.free_shapes.push(sid);
        true
    }

    #[inline]
    pub fn shape(&self, sid: u32) -> Option<&Shape> { self.shapes.get(sid as usize).and_then(|s| s.as_ref()) }

    // ------------------------------------------------------------------------------------------
    // colliders

    pub fn add(&mut self, sid: u32, pose: Iso, groups: Groups, flags: u32, user: u32) -> Option<(u32, u32)> {
        self.add_scaled(sid, pose, V3::ONE, groups, flags, user)
    }

    /// A collider of shape `sid` at scale `k` (see `Shape::scale_ok`; None if refused).
    pub fn add_scaled(&mut self, sid: u32, pose: Iso, k: V3, groups: Groups, flags: u32, user: u32) -> Option<(u32, u32)> {
        let s = self.shape(sid)?;
        if !s.scale_ok(k) { return None; }
        let tight = Inst::new(s, k).aabb(&pose);
        if !tight.min.is_finite() || !tight.max.is_finite() { return None; }
        self.shape_refs[sid as usize] += 1;
        let fat = tight.grow(self.margin + self.prediction);
        let c = Collider { shape: sid, pose, scale: k, groups, flags, user, gen: 0, live: true, tight, fat, moved: true, touched: true, reach: 0.0 };
        let idx = if let Some(i) = self.free.pop() {
            // 20 bits: (gen, index) packs exactly into one JS number (gen * 2^32 + index)
            let gen = (self.cols[i as usize].gen + 1) & 0xF_FFFF;
            self.cols[i as usize] = Collider { gen, ..c };
            i
        } else {
            self.cols.push(c);
            (self.cols.len() - 1) as u32
        };
        if flags & F_DISABLED == 0 { self.tree_set(idx); }
        self.moved.push(idx);
        Some((idx, self.cols[idx as usize].gen))
    }

    #[inline]
    pub fn get(&self, idx: u32, gen: u32) -> Option<&Collider> {
        self.cols.get(idx as usize).filter(|c| c.live && c.gen == gen)
    }

    /// A collider's shape at its scale (the collider must be live).
    #[inline]
    pub fn inst(&self, idx: u32) -> Option<Inst<'_>> {
        let c = &self.cols[idx as usize];
        self.shapes[c.shape as usize].as_ref().map(|s| Inst::new(s, c.scale))
    }

    fn tree_set(&mut self, idx: u32) {
        let c = &self.cols[idx as usize];
        if c.is_static() { self.stat.set(idx, &c.fat); } else { self.dynm.set(idx, &c.fat); }
    }
    fn tree_remove(&mut self, idx: u32) {
        self.stat.remove(idx);
        self.dynm.remove(idx);
    }

    pub fn remove(&mut self, idx: u32, gen: u32) -> bool {
        if self.get(idx, gen).is_none() { return false; }
        self.tree_remove(idx);
        let c = &mut self.cols[idx as usize];
        c.live = false;
        let sid = c.shape;
        self.shape_refs[sid as usize] -= 1;
        self.free.push(idx);
        true
    }

    /// Move a collider. `disp` is its expected motion over the next step (velocity x h): the fat
    /// box stretches along it, so a fast body re-inserts once per margin, not once per frame.
    pub fn set_pose(&mut self, idx: u32, gen: u32, pose: Iso, disp: V3) -> bool {
        let Some(c) = self.cols.get(idx as usize) else { return false };
        if !c.live || c.gen != gen { return false; }
        let Some(s) = self.shapes[c.shape as usize].as_ref() else { return false };
        let tight = Inst::new(s, c.scale).aabb(&pose);
        if !tight.min.is_finite() || !tight.max.is_finite() { return false; }
        let reach = if self.speculative { disp.len() } else { 0.0 };
        let pad = self.prediction + reach;
        let c = &mut self.cols[idx as usize];
        c.touched |= pose != c.pose || reach != c.reach;
        c.pose = pose;
        c.tight = tight;
        c.reach = reach;
        // the fat box holds the tight one grown by the contact distance: a pair within prediction
        // is always a pair (a box that only held `tight` could miss one once it drifted inside it)
        if !c.fat.contains(&tight.grow(pad)) {
            let mut fat = tight.grow(self.margin + pad);
            if disp != V3::ZERO {
                let moved = Aabb::new(tight.min + disp, tight.max + disp);
                fat = fat.union(moved.grow(self.margin + pad));
            }
            c.fat = fat;
            if !c.moved { c.moved = true; self.moved.push(idx); }
            if c.flags & F_DISABLED == 0 { self.tree_set(idx); }
        }
        true
    }

    /// Re-scale a collider (as a pose change: its pairs get fresh manifolds). False for a bad
    /// handle or a scale its shape cannot take.
    pub fn set_scale(&mut self, idx: u32, gen: u32, k: V3) -> bool {
        let Some(c) = self.get(idx, gen) else { return false };
        let Some(s) = self.shapes[c.shape as usize].as_ref() else { return false };
        if !s.scale_ok(k) { return false; }
        if k == c.scale { return true; }
        let (pose, reach) = (c.pose, c.reach);
        let c = &mut self.cols[idx as usize];
        c.scale = k;
        c.touched = true;
        // the box test in set_pose decides on re-insertion
        let ok = self.set_pose(idx, gen, pose, V3::ZERO);
        self.cols[idx as usize].reach = reach;
        ok
    }

    pub fn set_groups(&mut self, idx: u32, gen: u32, g: Groups) -> bool {
        let Some(c) = self.cols.get_mut(idx as usize) else { return false };
        if !c.live || c.gen != gen { return false; }
        c.groups = g;
        // pairs re-checked: treat as moved so new partners are found; stale ones go in step 3
        c.touched = true;
        if !c.moved { c.moved = true; self.moved.push(idx); }
        true
    }

    pub fn set_flags(&mut self, idx: u32, gen: u32, flags: u32) -> bool {
        let Some(c) = self.cols.get(idx as usize) else { return false };
        if !c.live || c.gen != gen { return false; }
        let old = c.flags;
        if old == flags { return true; }
        if (old ^ flags) & (F_STATIC | F_DISABLED) != 0 { self.tree_remove(idx); }
        let c = &mut self.cols[idx as usize];
        c.flags = flags;
        c.touched = true;
        if !c.moved { c.moved = true; self.moved.push(idx); }
        if flags & F_DISABLED == 0 && (old ^ flags) & (F_STATIC | F_DISABLED) != 0 { self.tree_set(idx); }
        true
    }

    /// Build both trees now from every pending insert and current box (binned SAH): for after a
    /// burst of adds, instead of leaving it to `update`'s thresholds.
    pub fn rebuild(&mut self) {
        self.stat.rebuild();
        self.dynm.rebuild();
    }

    /// Heap bytes: shapes, colliders (and pairs), trees.
    pub fn heap_bytes(&self) -> (usize, usize, usize) {
        let shapes: usize = self.shapes.iter().map(|s| s.as_ref().map_or(0, |s| s.heap_bytes())).sum::<usize>()
            + self.shapes.capacity() * core::mem::size_of::<Option<Shape>>() + self.shape_refs.capacity() * 4;
        let cols = self.cols.capacity() * core::mem::size_of::<Collider>() + self.free.capacity() * 4
            + self.pairs.iter().map(|p| core::mem::size_of::<Pair>() + p.contacts.capacity() * core::mem::size_of::<ContactPoint>()).sum::<usize>()
            + self.map.capacity() * 16 + self.grounded.capacity();
        (shapes, cols, self.stat.heap_bytes() + self.dynm.heap_bytes())
    }

    /// Move the world origin (the trees' f32 frame): a rebuild of both trees.
    pub fn set_origin(&mut self, o: V3) {
        self.origin = o;
        self.stat = Bvh::new(o);
        self.dynm = Bvh::new(o);
        for i in 0..self.cols.len() as u32 {
            if self.cols[i as usize].active() { self.tree_set(i); }
        }
        self.stat.rebuild();
        self.dynm.rebuild();
    }

    // ------------------------------------------------------------------------------------------
    // the step

    pub fn update(&mut self) {
        self.stat.refit();
        self.dynm.refit();
        self.events.clear();
        self.stats.moved = self.moved.len() as u32;

        // 2. new pairs
        let moved = core::mem::take(&mut self.moved);
        let mut found: Vec<(u32, u32)> = Vec::new();
        for &m in &moved {
            let c = &self.cols[m as usize];
            if !c.active() { continue; }
            let (fat, st, g, fl) = (c.fat, c.is_static(), c.groups, c.flags);
            let cols = &self.cols;
            let mut visit = |o: u32| -> bool {
                if o == m { return true; }
                let oc = &cols[o as usize];
                if oc.moved && o < m { return true; }
                if !oc.active() || !may_pair(fl, oc.flags) || !g.test(oc.groups) { return true; }
                found.push(if m < o { (m, o) } else { (o, m) });
                true
            };
            self.dynm.query_aabb(&fat, &mut visit);
            if !st { self.stat.query_aabb(&fat, &mut visit); }
        }
        for (a, b) in found {
            let k = key(a, b);
            if self.map.contains_key(&k) { continue; }
            let (ca, cb) = (&self.cols[a as usize], &self.cols[b as usize]);
            let sensor = (ca.flags | cb.flags) & F_SENSOR != 0;
            self.map.insert(k, self.pairs.len() as u32);
            self.pairs.push(Pair { a, b, ga: ca.gen, gb: cb.gen, touching: false, sensor, contacts: Vec::new() });
        }
        for &m in &moved { self.cols[m as usize].moved = false; }
        self.moved = moved;
        self.moved.clear();

        // 3 + 4. drop stale pairs, narrow phase the rest
        self.contacts_flat.clear();
        let (mut run, mut reused) = (0u32, 0u32);
        let mut i = 0;
        while i < self.pairs.len() {
            let p = &self.pairs[i];
            let (ca, cb) = (&self.cols[p.a as usize], &self.cols[p.b as usize]);
            let alive = ca.live && cb.live && ca.gen == p.ga && cb.gen == p.gb;
            let keep = alive && ca.active() && cb.active() && may_pair(ca.flags, cb.flags) && ca.fat.overlaps(&cb.fat) && ca.groups.test(cb.groups);
            if !keep {
                if p.touching {
                    let kind = if p.sensor { EV_SENSOR_EXIT } else { EV_CONTACT_STOP };
                    self.events.extend_from_slice(&[p.a, p.b, kind]);
                }
                self.map.remove(&key(p.a, p.b));
                self.pairs.swap_remove(i);
                if i < self.pairs.len() {
                    let q = &self.pairs[i];
                    self.map.insert(key(q.a, q.b), i as u32);
                }
                continue;
            }
            let sensor = (ca.flags | cb.flags) & F_SENSOR != 0;
            let fresh = ca.touched || cb.touched || sensor != p.sensor;
            let (sa, sb) = (Inst::new(self.shapes[ca.shape as usize].as_ref().unwrap(), ca.scale), Inst::new(self.shapes[cb.shape as usize].as_ref().unwrap(), cb.scale));
            let (ia, ib) = (ca.pose, cb.pose);
            let p = &mut self.pairs[i];
            p.sensor = sensor;
            let was = p.touching;
            if fresh {
                run += 1;
                p.contacts.clear();
                if sensor {
                    p.touching = ca.tight.overlaps(&cb.tight) && gjk::intersects(sa, &ia, sb, &ib);
                } else {
                    narrow::manifold(sa, &ia, sb, &ib, self.prediction + ca.reach + cb.reach, &mut p.contacts);
                    p.touching = p.contacts.iter().any(|c| c.dist <= 0.0);
                }
            } else {
                reused += 1;
            }
            if p.touching != was {
                let kind = match (sensor, p.touching) {
                    (true, true) => EV_SENSOR_ENTER, (true, false) => EV_SENSOR_EXIT,
                    (false, true) => EV_CONTACT_START, (false, false) => EV_CONTACT_STOP,
                };
                self.events.extend_from_slice(&[p.a, p.b, kind]);
            }
            for c in &p.contacts {
                self.contacts_flat.extend_from_slice(&[
                    p.a as f64, p.b as f64, c.feature as f64, c.dist, c.n.x, c.n.y, c.n.z,
                    c.pa.x, c.pa.y, c.pa.z, c.pb.x, c.pb.y, c.pb.z,
                ]);
            }
            i += 1;
        }
        for c in self.cols.iter_mut() { c.touched = false; }
        self.stats.pairs = self.pairs.len() as u32;
        self.stats.narrow_run = run;
        self.stats.narrow_reused = reused;
        self.stats.contacts = (self.contacts_flat.len() / CONTACT_STRIDE) as u32;
    }

    /// Current pairs into `pairs_flat` as (a, b, touching) triples, in the world's order; returns
    /// the count.
    pub fn pairs_flat_fill(&mut self) -> u32 {
        self.pairs_flat.clear();
        for p in &self.pairs { self.pairs_flat.extend_from_slice(&[p.a, p.b, p.touching as u32]); }
        self.pairs.len() as u32
    }

    /// Current pairs (a, b, touching), in the world's order.
    pub fn pairs(&self) -> impl Iterator<Item = (u32, u32, bool)> + '_ {
        self.pairs.iter().map(|p| (p.a, p.b, p.touching))
    }

    // ------------------------------------------------------------------------------------------
    // queries

    #[inline]
    fn admits(&self, idx: u32, f: &Filter) -> bool {
        let c = &self.cols[idx as usize];
        c.active() && f.groups.test(c.groups) && (f.sensors || c.flags & F_SENSOR == 0) && !f.skips(idx)
    }

    /// Closest hit of o + t d (world), t in [0, tmax] in units of |d|.
    pub fn cast_ray(&self, o: V3, d: V3, tmax: f64, solid: bool, f: &Filter) -> Option<(u32, RayHit)> {
        let mut best: Option<(u32, RayHit)> = None;
        let mut test = |idx: u32, tm: f64| -> Option<f64> {
            if !self.admits(idx, f) { return None; }
            let c = &self.cols[idx as usize];
            let s = self.inst(idx)?;
            // rotation keeps |d|, so t is the same in the collider's frame
            let h = s.ray(c.pose.inv_point(o), c.pose.inv_dir(d), tm, solid)?;
            if best.map_or(true, |b| h.t < b.1.t) {
                best = Some((idx, RayHit { t: h.t, n: c.pose.dir(h.n), feature: h.feature }));
            }
            Some(h.t)
        };
        let t1 = self.dynm.ray(o, d, tmax, &mut test);
        self.stat.ray(o, d, fmin(t1, tmax), &mut test);
        best
    }

    /// Does anything block o + t d for t in [0, tmax]? (line of sight: stops at the first hit)
    pub fn ray_blocked(&self, o: V3, d: V3, tmax: f64, f: &Filter) -> bool {
        let hit = core::cell::Cell::new(false);
        let test = |idx: u32, tm: f64| -> Option<f64> {
            if hit.get() || !self.admits(idx, f) { return None; }
            let c = &self.cols[idx as usize];
            let s = self.inst(idx)?;
            s.ray(c.pose.inv_point(o), c.pose.inv_dir(d), tm, true)?;
            hit.set(true);
            Some(-1.0)
        };
        // the static world first: it is where walls are
        self.stat.ray(o, d, tmax, &test);
        if !hit.get() { self.dynm.ray(o, d, tmax, &test); }
        hit.get()
    }

    /// Every collider o + t d hits for t in [0, tmax] (each one's first hit; hollow: a convex
    /// collider holding the origin is hit where the ray leaves it), the `max` nearest, sorted by
    /// t (then index), into `out` (cleared first).
    pub fn cast_ray_all(&self, o: V3, d: V3, tmax: f64, solid: bool, max: usize, f: &Filter, out: &mut Vec<(u32, RayHit)>) {
        out.clear();
        if max == 0 { return; }
        let mut test = |idx: u32, tm: f64| -> Option<f64> {
            if !self.admits(idx, f) { return None; }
            let c = &self.cols[idx as usize];
            let s = self.inst(idx)?;
            let h = s.ray(c.pose.inv_point(o), c.pose.inv_dir(d), tm, solid)?;
            let hit = (idx, RayHit { t: h.t, n: c.pose.dir(h.n), feature: h.feature });
            // sorted insert by (t, index); past `max`, the farthest drops off and bounds the search
            let at = out.iter().position(|x| (h.t, idx) < (x.1.t, x.0)).unwrap_or(out.len());
            if at >= max { return None; }
            out.insert(at, hit);
            if out.len() > max { out.pop(); }
            if out.len() == max { Some(out[max - 1].1.t) } else { None }
        };
        let t1 = self.dynm.ray(o, d, tmax, &mut test);
        self.stat.ray(o, d, fmin(t1, tmax), &mut test);
    }

    /// Colliders whose (tight) box overlaps `b`.
    pub fn intersect_aabb(&self, b: &Aabb, f: &Filter, out: &mut Vec<u32>) {
        let mut visit = |idx: u32| -> bool {
            if self.admits(idx, f) && self.cols[idx as usize].tight.overlaps(b) { out.push(idx); }
            true
        };
        self.dynm.query_aabb(b, &mut visit);
        self.stat.query_aabb(b, &mut visit);
    }

    /// Colliders the shape at `pose` overlaps (exact).
    pub fn intersect_shape<'s>(&self, s: impl Into<Inst<'s>>, pose: &Iso, f: &Filter, out: &mut Vec<u32>) {
        let s = s.into();
        let b = s.aabb(pose);
        let mut visit = |idx: u32| -> bool {
            if !self.admits(idx, f) { return true; }
            let c = &self.cols[idx as usize];
            if !c.tight.overlaps(&b) { return true; }
            if let Some(cs) = self.inst(idx) {
                if gjk::intersects(s, pose, cs, &c.pose) { out.push(idx); }
            }
            true
        };
        self.dynm.query_aabb(&b, &mut visit);
        self.stat.query_aabb(&b, &mut visit);
    }

    /// Sweep shape `s` from `pose` by `disp` (t in [0, tmax], fraction of disp): the first collider
    /// it comes within `target` of. Toi points: pa on the swept shape, pb on the collider, n from
    /// the collider toward the shape.
    pub fn cast_shape<'s>(&self, s: impl Into<Inst<'s>>, pose: &Iso, disp: V3, tmax: f64, target: f64, f: &Filter) -> Option<(u32, Toi)> {
        let s = s.into();
        let b0 = s.aabb(pose);
        let sweep = b0.union(Aabb::new(b0.min + disp * tmax, b0.max + disp * tmax)).grow(target);
        let mut cands: Vec<u32> = Vec::new();
        let mut visit = |idx: u32| -> bool {
            if self.admits(idx, f) && self.cols[idx as usize].tight.overlaps(&sweep) { cands.push(idx); }
            true
        };
        self.dynm.query_aabb(&sweep, &mut visit);
        self.stat.query_aabb(&sweep, &mut visit);
        let mut best: Option<(u32, Toi)> = None;
        let mut tm = tmax;
        for idx in cands {
            let c = &self.cols[idx as usize];
            let Some(cs) = self.inst(idx) else { continue };
            if let Some(h) = gjk::cast(s, pose, disp, cs, &c.pose, V3::ZERO, tm, target) {
                if best.map_or(true, |b| h.t < b.1.t) { tm = h.t; best = Some((idx, h)); }
            }
        }
        best
    }

    /// Closest point on any collider to p within `maxd`. Distance is negative inside a solid
    /// convex collider when `solid` is false (the point is then on its boundary).
    pub fn project_point(&self, p: V3, maxd: f64, solid: bool, f: &Filter) -> Option<(u32, Projection, f64)> {
        let mut best: Option<(u32, Projection, f64)> = None;
        let best_key = std::cell::Cell::new(None::<f64>);
        let mut test = |idx: u32, _md: f64| -> Option<f64> {
            if !self.admits(idx, f) { return None; }
            let c = &self.cols[idx as usize];
            let s = self.inst(idx)?;
            let pr = s.project(c.pose.inv_point(p), solid);
            let w = c.pose.point(pr.point);
            let d = (w - p).len();
            let sd = if pr.inside && !solid { -d } else if pr.inside { 0.0 } else { d };
            // The union's signed distance is the least sd, but only a shape with a true inside may
            // win by its sign: behind an open mesh (a cut chunk) is not inside the solid, so it ranks
            // by its distance. Height fields are half-spaces, so their "behind" counts.
            let trusted = match s.s { Shape::TriMesh(m) => m.closed, _ => true };
            let key = if trusted { sd } else { d };
            if best_key.get().map_or(true, |b| key < b) {
                best_key.set(Some(key));
                best = Some((idx, Projection { point: w, ..pr }, sd));
            }
            Some(if trusted { sd.max(0.0) } else { d })
        };
        let r = self.dynm.nearest(p, maxd, &mut test);
        self.stat.nearest(p, fmin(r, maxd), &mut test);
        best.filter(|b| b.2.abs() <= maxd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{v3, Quat};

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn brute_pairs(w: &World) -> Vec<(u32, u32)> {
        let mut v = Vec::new();
        for a in 0..w.cols.len() as u32 {
            for b in a + 1..w.cols.len() as u32 {
                let (ca, cb) = (&w.cols[a as usize], &w.cols[b as usize]);
                if !ca.active() || !cb.active() || !may_pair(ca.flags, cb.flags) || !ca.groups.test(cb.groups) { continue; }
                if ca.fat.overlaps(&cb.fat) { v.push((a, b)); }
            }
        }
        v
    }

    #[test]
    fn pairs_track_brute_force_through_motion_and_removal() {
        let far = v3(950_000.0, 0.0, -950_000.0);
        let mut w = World::new(far);
        let mut r = Lcg(5);
        let ball = w.add_shape(Shape::Ball { r: 0.5 });
        let bx = w.add_shape(Shape::Cuboid { h: v3(1.0, 0.5, 2.0) });
        let mut hs = Vec::new();
        for i in 0..400 {
            let p = far + v3(r.f() * 60.0, r.f() * 4.0, r.f() * 60.0);
            let st = i % 3 == 0;
            let extra = if i % 5 == 1 { F_QUERY_ONLY } else if i % 13 == 0 { F_SENSOR } else { 0 };
            let g = if i % 7 == 0 { Groups { mem: 2, filter: 2 } } else { Groups { mem: 1, filter: 1 } };
            hs.push(w.add(if st { bx } else { ball }, Iso::at(p), g, extra | if st { F_STATIC } else { 0 }, i).unwrap());
        }
        for step in 0..30 {
            for (k, &(i, g)) in hs.iter().enumerate() {
                if k % 3 == 0 || !w.get(i, g).is_some() { continue; }
                let c = w.cols[i as usize].pose.p;
                let np = c + v3(r.f() - 0.5, 0.0, r.f() - 0.5) * 0.6;
                w.set_pose(i, g, Iso::new(np, Quat::IDENTITY), V3::ZERO);
            }
            if step == 10 { for &(i, g) in hs.iter().step_by(11) { w.remove(i, g); } }
            w.update();
            let mut got: Vec<(u32, u32)> = w.pairs().map(|(a, b, _)| (a, b)).collect();
            got.sort();
            assert_eq!(got, brute_pairs(&w), "step {step}");
        }
        // an idle step: every pair's manifold is reused
        w.update();
        assert!(w.stats.pairs > 0 && w.stats.narrow_reused == w.stats.pairs && w.stats.narrow_run == 0);
    }

    #[test]
    fn pairs_within_prediction_survive_drift_and_speculation_widens() {
        // two boxes each drifted to the far edge of its fat box, facing: 0.0102 m apart (< prediction)
        let mut w = World::new(V3::ZERO);
        let bx = w.add_shape(Shape::Cuboid { h: v3(0.5, 0.5, 0.5) });
        let (a, ga) = w.add(bx, Iso::at(v3(0.0, 0.605, 0.0)), Groups::ALL, 0, 0).unwrap();
        let (b, gb) = w.add(bx, Iso::at(v3(0.0, -0.605, 0.0)), Groups::ALL, 0, 1).unwrap();
        w.update();
        assert_eq!(w.stats.contacts, 0);
        w.set_pose(a, ga, Iso::at(v3(0.0, 0.5051, 0.0)), V3::ZERO);
        w.set_pose(b, gb, Iso::at(v3(0.0, -0.5051, 0.0)), V3::ZERO);
        w.update();
        assert!(w.stats.pairs == 1 && w.stats.contacts == 4, "{:?}", w.stats);
        assert!(w.contacts_flat.chunks(CONTACT_STRIDE).all(|c| (c[3] - 0.0102).abs() < 1e-12));

        // speculative: balls 0.3 apart closing at 0.2 m per step each make contact now
        let mut w = World::new(V3::ZERO);
        w.speculative = true;
        let ball = w.add_shape(Shape::Ball { r: 0.5 });
        let (a, ga) = w.add(ball, Iso::at(v3(0.0, 0.0, 0.0)), Groups::ALL, 0, 0).unwrap();
        let (b, gb) = w.add(ball, Iso::at(v3(1.3, 0.0, 0.0)), Groups::ALL, 0, 1).unwrap();
        w.update();
        assert_eq!(w.stats.contacts, 0);
        w.set_pose(a, ga, Iso::at(v3(0.0, 0.0, 0.0)), v3(0.2, 0.0, 0.0));
        w.set_pose(b, gb, Iso::at(v3(1.3, 0.0, 0.0)), v3(-0.2, 0.0, 0.0));
        w.update();
        assert_eq!(w.stats.contacts, 1);
        assert!((w.contacts_flat[3] - 0.3).abs() < 1e-12);
        assert_eq!(w.pairs_flat_fill(), 1);
        assert_eq!(&w.pairs_flat[..], &[0, 1, 0]);
    }

    #[test]
    fn rays_match_brute_force() {
        let far = v3(950_000.0, 30.0, -950_000.0);
        let mut w = World::new(far);
        let mut r = Lcg(9);
        let shapes = [
            w.add_shape(Shape::Ball { r: 0.7 }),
            w.add_shape(Shape::Cuboid { h: v3(1.0, 0.3, 0.6) }),
            w.add_shape(Shape::Capsule { hh: 0.8, r: 0.3 }),
        ];
        for i in 0..600 {
            let q = Quat { x: r.f() - 0.5, y: r.f() - 0.5, z: r.f() - 0.5, w: r.f() - 0.5 }.normalized();
            let p = far + v3(r.f() * 80.0, r.f() * 10.0, r.f() * 80.0);
            w.add(shapes[i % 3], Iso::new(p, q), Groups::ALL, if i % 2 == 0 { F_STATIC } else { 0 }, 0).unwrap();
        }
        w.update();
        for _ in 0..500 {
            let o = far + v3(-5.0, r.f() * 10.0, r.f() * 80.0);
            let d = v3(1.0, r.f() * 0.2 - 0.1, r.f() * 0.4 - 0.2).norm_or(V3::X);
            let got = w.cast_ray(o, d, 200.0, true, &Filter::default());
            let mut want: Option<(u32, f64)> = None;
            for (i, c) in w.cols.iter().enumerate() {
                let s = w.shape(c.shape).unwrap();
                if let Some(h) = s.ray(c.pose.inv_point(o), c.pose.inv_dir(d), 200.0, true) {
                    if want.map_or(true, |b| h.t < b.1) { want = Some((i as u32, h.t)); }
                }
            }
            assert_eq!(got.map(|g| (g.0, g.1.t)), want);
            assert_eq!(w.ray_blocked(o, d, 200.0, &Filter::default()), want.is_some());
        }
    }

    #[test]
    fn height_field_rays_and_projection() {
        let (nx, nz) = (65u32, 49u32);
        let mut h = Vec::new();
        for j in 0..nz { for i in 0..nx { h.push(((i as f32) * 0.3).sin() * 2.0 + (j as f32 * 0.2).cos()); } }
        h[(10 * nx + 10) as usize] = f32::NAN; // a hole
        let hf = crate::shape::HeightField::new(nx, nz, 1.0, 1.5, h);
        let far = v3(950_000.0, 0.0, -950_000.0);
        let mut w = World::new(far);
        let s = w.add_shape(Shape::HeightField(Box::new(hf)));
        w.add(s, Iso::at(far), Groups::ALL, F_STATIC, 0).unwrap();
        w.update();
        let mut r = Lcg(1);
        let mut hits = 0;
        for _ in 0..300 {
            let x = r.f() * 60.0 + 1.0;
            let z = r.f() * 70.0 + 1.0;
            let o = far + v3(x, 20.0, z);
            let d = v3(r.f() * 0.6 - 0.3, -1.0, r.f() * 0.6 - 0.3);
            if let Some((_, hit)) = w.cast_ray(o, d, 100.0, true, &Filter::default()) {
                hits += 1;
                let p = o + d * hit.t - far;
                let Shape::HeightField(f) = w.shape(s).unwrap() else { unreachable!() };
                let y = f.height(p.x, p.z);
                if y.is_finite() { assert!((y - p.y).abs() < 1e-6, "{y} vs {}", p.y); }
                assert!(hit.n.y > 0.0);
                // projecting the hit point lands on it
                let (_, pr, dist) = w.project_point(o + d * hit.t + v3(0.0, 0.25, 0.0), 10.0, false, &Filter::default()).unwrap();
                assert!(dist <= 0.25 + 1e-9 && (pr.point - (o + d * hit.t)).len() <= 0.5);
            }
        }
        assert!(hits > 250);
        // straight down through the hole's cells misses
        let o = far + v3(10.2, 20.0, 15.2);
        assert!(w.cast_ray(o, v3(0.0, -1.0, 0.0), 100.0, true, &Filter::default()).is_none());
    }

    #[test]
    fn trimesh_shared_by_instances() {
        // a unit-quad floor mesh shared by 50 colliders
        let v = vec![v3(-1.0, 0.0, -1.0), v3(1.0, 0.0, -1.0), v3(1.0, 0.0, 1.0), v3(-1.0, 0.0, 1.0)];
        let m = crate::shape::TriMesh::new(v, vec![[0, 2, 1], [0, 3, 2]]);
        let mut w = World::new(V3::ZERO);
        let s = w.add_shape(Shape::TriMesh(Box::new(m)));
        for i in 0..50 { w.add(s, Iso::at(v3(i as f64 * 3.0, i as f64 * 0.1, 0.0)), Groups::ALL, F_STATIC, 0).unwrap(); }
        w.update();
        for i in 0..50 {
            let (idx, h) = w.cast_ray(v3(i as f64 * 3.0 + 0.3, 50.0, 0.2), v3(0.0, -1.0, 0.0), 100.0, true, &Filter::default()).unwrap();
            assert_eq!(idx, i);
            assert!((h.t - (50.0 - i as f64 * 0.1)).abs() < 1e-9 && h.n.y == 1.0);
        }
        assert!(!w.remove_shape(s));
    }
}
