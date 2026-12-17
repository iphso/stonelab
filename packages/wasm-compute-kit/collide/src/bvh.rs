//! A 4-wide bounding volume hierarchy (parry's QBVH idea): every node holds four child boxes
//! as structure-of-arrays f32 lanes, so one simd128 compare tests all four. Bounds are f32
//! *relative to the tree's f64 origin*, rounded outward: a 100 km region keeps ~6 mm of box
//! precision while the boxes cost half of f64 and test four at a time. Exact tests happen in f64
//! at the leaves (the caller's callback).
//!
//! Dynamic use without rebuilding every frame:
//! - `set` on an item already in the tree writes its slot and marks the node dirty; `refit`
//!   propagates dirty boxes to the root in one reverse pass (nodes are laid out in preorder, so
//!   children always come after their parent).
//! - New items wait in a small `pending` list that queries scan linearly. `refit` inserts them
//!   into the tree one by one (down the least-area-growth child, into a free slot or a new node
//!   split off a leaf) once there are more than `insert_at` of them, and rebuilds (binned SAH)
//!   when a batch is large next to the tree (> live / pending_div), the tree is empty, or the
//!   SAH cost has degraded past `cost_ratio`. `rebuild` forces it.
//! - `remove` empties a slot (an inverted box no query ever overlaps); inserts reuse empty slots.
//! - `freeze` drops the bookkeeping a static tree (a mesh's triangles, a hull's faces) never
//!   needs again, keeping only the nodes.

use crate::math::{f32_down, f32_up, safe_inv, Aabb, V3};

pub const EMPTY: u32 = u32::MAX;
const LEAF: u32 = 0x8000_0000;
const PENDING: u32 = 0x4000_0000;
const BINS: usize = 16;

/// One node: four children's boxes, lanes = children. `child[i]` is a node index, `LEAF | item`, or EMPTY.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Node {
    pub lo: [[f32; 4]; 3],
    pub hi: [[f32; 4]; 3],
    pub child: [u32; 4],
}

impl Node {
    const BLANK: Node = Node {
        lo: [[f32::INFINITY; 4]; 3],
        hi: [[f32::NEG_INFINITY; 4]; 3],
        child: [EMPTY; 4],
    };
    #[inline(always)]
    fn set_slot(&mut self, s: usize, b: &[f32; 6]) {
        self.lo[0][s] = b[0]; self.lo[1][s] = b[1]; self.lo[2][s] = b[2];
        self.hi[0][s] = b[3]; self.hi[1][s] = b[4]; self.hi[2][s] = b[5];
    }
    #[inline(always)]
    fn slot(&self, s: usize) -> [f32; 6] {
        [self.lo[0][s], self.lo[1][s], self.lo[2][s], self.hi[0][s], self.hi[1][s], self.hi[2][s]]
    }
    #[inline]
    fn union(&self) -> [f32; 6] {
        let mut u = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for s in 0..4 {
            for a in 0..3 {
                if self.lo[a][s] < u[a] { u[a] = self.lo[a][s]; }
                if self.hi[a][s] > u[3 + a] { u[3 + a] = self.hi[a][s]; }
            }
        }
        u
    }
}

#[inline(always)]
fn area32(b: &[f32; 6]) -> f64 {
    let (dx, dy, dz) = ((b[3] - b[0]) as f64, (b[4] - b[1]) as f64, (b[5] - b[2]) as f64);
    if !(dx >= 0.0) { 0.0 } else { 2.0 * (dx * dy + dy * dz + dz * dx) }
}
#[inline(always)]
fn union32(a: &[f32; 6], b: &[f32; 6]) -> [f32; 6] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2]), a[3].max(b[3]), a[4].max(b[4]), a[5].max(b[5])]
}
#[inline(always)]
fn overlap32(a: &[f32; 6], b: &[f32; 6]) -> bool {
    a[0] <= b[3] && b[0] <= a[3] && a[1] <= b[4] && b[1] <= a[4] && a[2] <= b[5] && b[2] <= a[5]
}
const INVERTED: [f32; 6] = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];

/// A ray prepared for the f32 lanes.
#[derive(Clone, Copy)]
pub struct Ray32 {
    o: [f32; 3],
    inv: [f32; 3],
    /// Absolute slack (m) for the origin's rounding to f32.
    slack: f32,
}

pub struct Bvh {
    pub origin: V3,
    pub nodes: Vec<Node>,
    /// Per node: parent * 4 + slot (EMPTY at the root).
    parent: Vec<u32>,
    dirty: Vec<u8>,
    any_dirty: bool,
    /// Per item id: node * 4 + slot, PENDING | index into `pending`, or EMPTY.
    loc: Vec<u32>,
    /// Per item id: its box in tree coordinates.
    boxes: Vec<[f32; 6]>,
    pending: Vec<u32>,
    live: usize,
    /// SAH-style cost: sum of the areas of internal children's slots; at the last build.
    cost: f64,
    built_cost: f64,
    pub rebuilds: u32,
    /// Incremental inserts so far (diagnostic).
    pub inserts: u32,
    /// Insert pending items into the tree once more than this many wait.
    pub insert_at: usize,
    /// Rebuild instead when pending exceeds max(min_pending, live / pending_div); and whenever
    /// cost > built * cost_ratio.
    pub min_pending: usize,
    pub pending_div: usize,
    pub cost_ratio: f64,
}

/// A traversal stack on the call's own stack, spilling to the heap only past 64 entries.
pub struct Stack<T: Copy + Default> {
    a: [T; 64],
    n: usize,
    spill: Vec<T>,
}
impl<T: Copy + Default> Stack<T> {
    #[inline(always)]
    pub fn new() -> Self { Stack { a: [T::default(); 64], n: 0, spill: Vec::new() } }
    #[inline(always)]
    pub fn push(&mut self, v: T) {
        if self.n < 64 && self.spill.is_empty() { self.a[self.n] = v; self.n += 1; } else { self.spill.push(v); }
    }
    #[inline(always)]
    pub fn pop(&mut self) -> Option<T> {
        if let Some(v) = self.spill.pop() { return Some(v); }
        if self.n == 0 { return None; }
        self.n -= 1;
        Some(self.a[self.n])
    }
}

impl Bvh {
    pub fn new(origin: V3) -> Bvh {
        Bvh {
            origin, nodes: Vec::new(), parent: Vec::new(), dirty: Vec::new(), any_dirty: false,
            loc: Vec::new(), boxes: Vec::new(), pending: Vec::new(), live: 0, cost: 0.0, built_cost: 0.0,
            rebuilds: 0, inserts: 0, insert_at: 32, min_pending: 64, pending_div: 8, cost_ratio: 1.6,
        }
    }

    pub fn len(&self) -> usize { self.live }
    pub fn pending_len(&self) -> usize { self.pending.len() }
    pub fn contains(&self, id: u32) -> bool { (id as usize) < self.loc.len() && self.loc[id as usize] != EMPTY }

    /// A world box in tree coordinates, rounded outward.
    #[inline]
    pub fn local(&self, b: &Aabb) -> [f32; 6] {
        let o = self.origin;
        [
            f32_down(b.min.x - o.x), f32_down(b.min.y - o.y), f32_down(b.min.z - o.z),
            f32_up(b.max.x - o.x), f32_up(b.max.y - o.y), f32_up(b.max.z - o.z),
        ]
    }
    pub fn item_box(&self, id: u32) -> Aabb {
        let b = &self.boxes[id as usize];
        let o = self.origin;
        Aabb::new(
            V3 { x: b[0] as f64 + o.x, y: b[1] as f64 + o.y, z: b[2] as f64 + o.z },
            V3 { x: b[3] as f64 + o.x, y: b[4] as f64 + o.y, z: b[5] as f64 + o.z },
        )
    }

    /// Insert or move item `id` to world box `b`.
    pub fn set(&mut self, id: u32, b: &Aabb) {
        let lb = self.local(b);
        self.set_local(id, lb);
    }

    pub fn set_local(&mut self, id: u32, lb: [f32; 6]) {
        let i = id as usize;
        if i >= self.loc.len() {
            self.loc.resize(i + 1, EMPTY);
            self.boxes.resize(i + 1, INVERTED);
        }
        self.boxes[i] = lb;
        let l = self.loc[i];
        if l == EMPTY {
            self.loc[i] = PENDING | self.pending.len() as u32;
            self.pending.push(id);
            self.live += 1;
        } else if l & PENDING == 0 {
            let (n, s) = ((l >> 2) as usize, (l & 3) as usize);
            self.nodes[n].set_slot(s, &lb);
            self.dirty[n] = 1;
            self.any_dirty = true;
        }
    }

    pub fn remove(&mut self, id: u32) {
        let i = id as usize;
        if i >= self.loc.len() { return; }
        let l = self.loc[i];
        if l == EMPTY { return; }
        if l & PENDING != 0 {
            let k = (l & !PENDING) as usize;
            self.pending.swap_remove(k);
            if k < self.pending.len() { self.loc[self.pending[k] as usize] = PENDING | k as u32; }
        } else {
            let (n, s) = ((l >> 2) as usize, (l & 3) as usize);
            self.nodes[n].set_slot(s, &INVERTED);
            self.nodes[n].child[s] = EMPTY;
            self.dirty[n] = 1;
            self.any_dirty = true;
        }
        self.loc[i] = EMPTY;
        self.boxes[i] = INVERTED;
        self.live -= 1;
    }

    /// Propagate moved boxes to the root; rebuild if pending items or degradation call for it.
    /// Returns true when it rebuilt.
    pub fn refit(&mut self) -> bool {
        let np = self.pending.len();
        let limit = self.min_pending.max(self.live / self.pending_div.max(1));
        if (np > self.insert_at && self.nodes.is_empty()) || np > limit
            || (self.built_cost > 0.0 && self.cost > self.built_cost * self.cost_ratio) {
            self.rebuild();
            return true;
        }
        if np > self.insert_at { self.insert_pending(); }
        if !self.any_dirty { return false; }
        for n in (0..self.nodes.len()).rev() {
            if self.dirty[n] == 0 { continue; }
            self.dirty[n] = 0;
            let p = self.parent[n];
            if p == EMPTY { continue; }
            let u = self.nodes[n].union();
            let (pn, ps) = ((p >> 2) as usize, (p & 3) as usize);
            let old = self.nodes[pn].slot(ps);
            self.cost += area32(&u) - area32(&old);
            self.nodes[pn].set_slot(ps, &u);
            self.dirty[pn] = 1;
        }
        self.any_dirty = false;
        false
    }

    /// Move every pending item into the tree (incrementally; the tree must not be empty). The
    /// boxes above each insert are made current by the next refit's reverse pass.
    pub fn insert_pending(&mut self) {
        if self.nodes.is_empty() { self.rebuild(); return; }
        let pending = core::mem::take(&mut self.pending);
        for &id in &pending { self.insert(id); }
        self.pending = pending;
        self.pending.clear();
    }

    /// One item into the tree: down the child whose box grows least (smaller box, then lower
    /// slot on ties), into the first empty slot met, else a new node holding the leaf it lands
    /// on and the item. New nodes go at the end, so children still come after their parents.
    fn insert(&mut self, id: u32) {
        self.inserts += 1;
        let b = self.boxes[id as usize];
        let mut n = 0usize;
        loop {
            if let Some(s) = (0..4).find(|&s| self.nodes[n].child[s] == EMPTY) {
                self.nodes[n].set_slot(s, &b);
                self.nodes[n].child[s] = LEAF | id;
                self.loc[id as usize] = (n * 4 + s) as u32;
                self.dirty[n] = 1;
                self.any_dirty = true;
                return;
            }
            let node = &self.nodes[n];
            let (mut bs, mut bg, mut ba) = (0usize, f64::INFINITY, f64::INFINITY);
            for s in 0..4 {
                let sb = node.slot(s);
                let a = area32(&sb);
                let g = area32(&union32(&sb, &b)) - a;
                if g < bg || (g == bg && a < ba) { bs = s; bg = g; ba = a; }
            }
            let c = node.child[bs];
            if c & LEAF == 0 { n = c as usize; continue; }
            // split the leaf: a new node with the old item and the new one
            let m = self.nodes.len();
            let old = c & !LEAF;
            let ob = self.nodes[n].slot(bs);
            let mut nn = Node::BLANK;
            nn.set_slot(0, &ob);
            nn.child[0] = c;
            nn.set_slot(1, &b);
            nn.child[1] = LEAF | id;
            self.nodes.push(nn);
            self.parent.push((n * 4 + bs) as u32);
            self.dirty.push(1);
            self.loc[old as usize] = (m * 4) as u32;
            self.loc[id as usize] = (m * 4 + 1) as u32;
            let u = union32(&ob, &b);
            self.nodes[n].set_slot(bs, &u);
            self.nodes[n].child[bs] = m as u32;
            self.cost += area32(&u);
            self.dirty[n] = 1;
            self.any_dirty = true;
            return;
        }
    }

    /// Drop what only edits need (per-item locations and boxes, parents, dirty flags): for a tree
    /// built once and never changed. Queries keep working; `set` / `remove` must not follow.
    pub fn freeze(&mut self) {
        debug_assert!(self.pending.is_empty());
        self.loc = Vec::new();
        self.boxes = Vec::new();
        self.parent = Vec::new();
        self.dirty = Vec::new();
        self.pending = Vec::new();
        self.nodes.shrink_to_fit();
    }

    /// Heap bytes held (capacities).
    pub fn heap_bytes(&self) -> usize {
        self.nodes.capacity() * core::mem::size_of::<Node>() + self.parent.capacity() * 4 + self.dirty.capacity()
            + self.loc.capacity() * 4 + self.boxes.capacity() * 24 + self.pending.capacity() * 4
    }

    /// Rebuild from scratch (binned SAH, top down, four-way).
    pub fn rebuild(&mut self) {
        self.rebuilds += 1;
        let mut ids: Vec<u32> = Vec::with_capacity(self.live);
        for (i, &l) in self.loc.iter().enumerate() {
            if l != EMPTY { ids.push(i as u32); }
        }
        self.pending.clear();
        self.nodes.clear();
        self.parent.clear();
        self.cost = 0.0;
        if !ids.is_empty() {
            let cent: Vec<[f32; 3]> = self.boxes.iter().map(|b| [(b[0] + b[3]) * 0.5, (b[1] + b[4]) * 0.5, (b[2] + b[5]) * 0.5]).collect();
            self.build(&mut ids, &cent, EMPTY);
        }
        self.dirty.clear();
        self.dirty.resize(self.nodes.len(), 0);
        self.any_dirty = false;
        self.built_cost = self.cost;
    }

    fn bounds_of(&self, ids: &[u32]) -> [f32; 6] {
        let mut u = INVERTED;
        for &i in ids { u = union32(&u, &self.boxes[i as usize]); }
        u
    }

    /// Build the subtree for `ids` as one node; returns its index.
    fn build(&mut self, ids: &mut [u32], cent: &[[f32; 3]], parent: u32) -> u32 {
        let n = self.nodes.len() as u32;
        self.nodes.push(Node::BLANK);
        self.parent.push(parent);
        // up to four groups by repeatedly splitting the largest-area group with > 1 item
        let mut groups: [(usize, usize); 4] = [(0, ids.len()), (0, 0), (0, 0), (0, 0)];
        let mut ng = 1;
        if ids.len() > 4 {
            while ng < 4 {
                let mut best = usize::MAX;
                let mut best_a = -1.0;
                for g in 0..ng {
                    let (a, b) = groups[g];
                    if b - a < 2 { continue; }
                    let ar = area32(&self.bounds_of(&ids[a..b]));
                    if ar > best_a { best_a = ar; best = g; }
                }
                if best == usize::MAX { break; }
                let (a, b) = groups[best];
                let m = a + split(&mut ids[a..b], &self.boxes, cent);
                groups[best] = (a, m);
                groups[ng] = (m, b);
                ng += 1;
            }
        } else {
            ng = ids.len();
            for g in 0..ng { groups[g] = (g, g + 1); }
        }
        for s in 0..ng {
            let (a, b) = groups[s];
            if b - a == 1 {
                let id = ids[a];
                let bx = self.boxes[id as usize];
                self.nodes[n as usize].set_slot(s, &bx);
                self.nodes[n as usize].child[s] = LEAF | id;
                self.loc[id as usize] = n * 4 + s as u32;
            } else {
                let u = self.bounds_of(&ids[a..b]);
                let c = self.build(&mut ids[a..b], cent, n * 4 + s as u32);
                self.nodes[n as usize].set_slot(s, &u);
                self.nodes[n as usize].child[s] = c;
                self.cost += area32(&u);
            }
        }
        n
    }

    // ------------------------------------------------------------------------------------------
    // queries

    /// Every item whose box overlaps world box `q`; `f` returns false to stop.
    pub fn query_aabb(&self, q: &Aabb, mut f: impl FnMut(u32) -> bool) -> bool {
        let lq = self.local(q);
        self.query_local(&lq, &mut f)
    }

    pub fn query_local(&self, lq: &[f32; 6], f: &mut impl FnMut(u32) -> bool) -> bool {
        for k in 0..self.pending.len() {
            let id = self.pending[k];
            if overlap32(&self.boxes[id as usize], lq) && !f(id) { return false; }
        }
        if self.nodes.is_empty() { return true; }
        let mut stack: Stack<u32> = Stack::new();
        stack.push(0);
        let mut go = true;
        'outer: while let Some(n) = stack.pop() {
            let node = &self.nodes[n as usize];
            let mut m = overlap4(node, lq);
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let c = node.child[s];
                if c & LEAF != 0 {
                    if !f(c & !LEAF) { go = false; break 'outer; }
                } else {
                    stack.push(c);
                }
            }
        }
        go
    }

    pub fn ray32(&self, o: V3, d: V3) -> Ray32 {
        let lo = o - self.origin;
        let inv = safe_inv(d);
        let c = |x: f64| -> f32 { (x as f32).clamp(-1e30, 1e30) };
        let m = lo.abs().max_elem();
        Ray32 { o: [lo.x as f32, lo.y as f32, lo.z as f32], inv: [c(inv.x), c(inv.y), c(inv.z)], slack: (m * 2.4e-7 + 1e-6) as f32 }
    }

    /// Closest-first ray traversal of o + t d, t in [0, tmax]. `f(item, tmax)` returns the item's
    /// hit t (which shrinks the search) or None. Returns the final tmax.
    pub fn ray(&self, o: V3, d: V3, mut tmax: f64, mut f: impl FnMut(u32, f64) -> Option<f64>) -> f64 {
        let r = self.ray32(o, d);
        let inv = safe_inv(d);
        for k in 0..self.pending.len() {
            let id = self.pending[k];
            let b = self.item_box(id).grow(r.slack as f64);
            if b.ray(o, inv, tmax).is_some() {
                if let Some(t) = f(id, tmax) { if t < tmax { tmax = t; } }
            }
        }
        if self.nodes.is_empty() { return tmax; }
        let mut stack: Stack<(u32, f32)> = Stack::new();
        stack.push((0, 0.0));
        while let Some((n, tn)) = stack.pop() {
            if (tn as f64) > tmax { continue; }
            let node = &self.nodes[n as usize];
            let (mut m, t) = ray4(node, &r, tmax as f32 * (1.0 + 1e-6) + r.slack);
            // leaves now (they can shrink tmax), internal children sorted far to near
            let mut kids: [(u32, f32); 4] = [(0, 0.0); 4];
            let mut nk = 0;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let c = node.child[s];
                if c == EMPTY { continue; }
                if c & LEAF != 0 {
                    if let Some(h) = f(c & !LEAF, tmax) { if h < tmax { tmax = h; } }
                } else {
                    kids[nk] = (c, t[s]);
                    nk += 1;
                }
            }
            // insertion sort descending by t, push so the nearest pops first
            for i in 1..nk {
                let mut j = i;
                while j > 0 && kids[j - 1].1 < kids[j].1 { kids.swap(j - 1, j); j -= 1; }
            }
            for k in &kids[..nk] { stack.push(*k); }
        }
        tmax
    }

    /// Best-first nearest search from world point p: `f(item, best)` returns the item's distance
    /// (which shrinks the search radius) or None. Returns the final radius.
    pub fn nearest(&self, p: V3, mut maxd: f64, mut f: impl FnMut(u32, f64) -> Option<f64>) -> f64 {
        let lp = p - self.origin;
        let slack = lp.abs().max_elem() * 2.4e-7 + 1e-6;
        let q = [lp.x as f32, lp.y as f32, lp.z as f32];
        let bd = |b: &[f32; 6]| -> f64 {
            let mut d2 = 0.0f64;
            for a in 0..3 {
                let e = if q[a] < b[a] { b[a] - q[a] } else if q[a] > b[3 + a] { q[a] - b[3 + a] } else { 0.0 };
                d2 += (e as f64) * (e as f64);
            }
            d2.sqrt() - slack
        };
        for k in 0..self.pending.len() {
            let id = self.pending[k];
            if bd(&self.boxes[id as usize]) <= maxd {
                if let Some(d) = f(id, maxd) { if d < maxd { maxd = d; } }
            }
        }
        if self.nodes.is_empty() { return maxd; }
        let mut stack: Stack<(u32, f32)> = Stack::new();
        stack.push((0, 0.0));
        while let Some((n, dn)) = stack.pop() {
            if (dn as f64) > maxd { continue; }
            let node = &self.nodes[n as usize];
            let mut kids: [(u32, f32); 4] = [(0, 0.0); 4];
            let mut nk = 0;
            for s in 0..4 {
                let c = node.child[s];
                if c == EMPTY { continue; }
                let d = bd(&node.slot(s));
                if d > maxd { continue; }
                if c & LEAF != 0 {
                    if let Some(h) = f(c & !LEAF, maxd) { if h < maxd { maxd = h; } }
                } else {
                    kids[nk] = (c, d as f32);
                    nk += 1;
                }
            }
            for i in 1..nk {
                let mut j = i;
                while j > 0 && kids[j - 1].1 < kids[j].1 { kids.swap(j - 1, j); j -= 1; }
            }
            for k in &kids[..nk] { stack.push(*k); }
        }
        maxd
    }

    /// Sum of internal slot areas (diagnostic).
    pub fn sah_cost(&self) -> f64 { self.cost }
    pub fn depth(&self) -> usize {
        fn d(t: &Bvh, n: u32) -> usize {
            let node = &t.nodes[n as usize];
            1 + node.child.iter().filter(|&&c| c != EMPTY && c & LEAF == 0).map(|&c| d(t, c)).max().unwrap_or(0)
        }
        if self.nodes.is_empty() { 0 } else { d(self, 0) }
    }
}

/// Partition ids by a binned SAH split along the widest centroid axis; returns the split point (1..len-1).
fn split(ids: &mut [u32], boxes: &[[f32; 6]], cent: &[[f32; 3]]) -> usize {
    let n = ids.len();
    let mut cl = [f32::INFINITY; 3];
    let mut ch = [f32::NEG_INFINITY; 3];
    for &i in ids.iter() {
        let c = &cent[i as usize];
        for a in 0..3 { cl[a] = cl[a].min(c[a]); ch[a] = ch[a].max(c[a]); }
    }
    let ext = [ch[0] - cl[0], ch[1] - cl[1], ch[2] - cl[2]];
    let ax = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 } else if ext[1] >= ext[2] { 1 } else { 2 };
    if !(ext[ax] > 0.0) {
        return n / 2;
    }
    let scale = BINS as f32 / ext[ax];
    let bin = |i: u32| -> usize { (((cent[i as usize][ax] - cl[ax]) * scale) as usize).min(BINS - 1) };
    let mut cnt = [0usize; BINS];
    let mut bb = [INVERTED; BINS];
    for &i in ids.iter() {
        let b = bin(i);
        cnt[b] += 1;
        bb[b] = union32(&bb[b], &boxes[i as usize]);
    }
    // sweep: cost(k) = A(left of k) * N_left + A(right) * N_right, split after bin k
    let mut right_a = [0.0f64; BINS];
    let mut right_n = [0usize; BINS];
    let mut acc = INVERTED;
    let mut an = 0;
    for k in (1..BINS).rev() {
        acc = union32(&acc, &bb[k]);
        an += cnt[k];
        right_a[k] = area32(&acc);
        right_n[k] = an;
    }
    let mut best = f64::INFINITY;
    let mut best_k = 0;
    let mut acc = INVERTED;
    let mut ln = 0;
    for k in 0..BINS - 1 {
        acc = union32(&acc, &bb[k]);
        ln += cnt[k];
        if ln == 0 || right_n[k + 1] == 0 { continue; }
        let c = area32(&acc) * ln as f64 + right_a[k + 1] * right_n[k + 1] as f64;
        if c < best { best = c; best_k = k; }
    }
    if !best.is_finite() { return n / 2; }
    // partition: bins <= best_k to the left
    let mut l = 0;
    for j in 0..n {
        if bin(ids[j]) <= best_k { ids.swap(l, j); l += 1; }
    }
    if l == 0 || l == n { n / 2 } else { l }
}

// ---------------------------------------------------------------------------------------------
// the four-lane tests: simd128 on wasm, the same per-lane IEEE ops in scalar elsewhere

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn overlap4(n: &Node, q: &[f32; 6]) -> u32 {
    use core::arch::wasm32::*;
    unsafe {
        let l = |a: usize| v128_load(n.lo[a].as_ptr() as *const v128);
        let h = |a: usize| v128_load(n.hi[a].as_ptr() as *const v128);
        let mut m = v128_and(f32x4_le(l(0), f32x4_splat(q[3])), f32x4_ge(h(0), f32x4_splat(q[0])));
        m = v128_and(m, v128_and(f32x4_le(l(1), f32x4_splat(q[4])), f32x4_ge(h(1), f32x4_splat(q[1]))));
        m = v128_and(m, v128_and(f32x4_le(l(2), f32x4_splat(q[5])), f32x4_ge(h(2), f32x4_splat(q[2]))));
        i32x4_bitmask(m) as u32
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn overlap4(n: &Node, q: &[f32; 6]) -> u32 {
    let mut m = 0;
    for s in 0..4 {
        let hit = n.lo[0][s] <= q[3] && n.hi[0][s] >= q[0] && n.lo[1][s] <= q[4] && n.hi[1][s] >= q[1]
            && n.lo[2][s] <= q[5] && n.hi[2][s] >= q[2];
        m |= (hit as u32) << s;
    }
    m
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn ray4(n: &Node, r: &Ray32, tmax: f32) -> (u32, [f32; 4]) {
    use core::arch::wasm32::*;
    unsafe {
        let s = f32x4_splat(r.slack);
        let mut tn = f32x4_splat(0.0);
        let mut tf = f32x4_splat(tmax);
        for a in 0..3 {
            let o = f32x4_splat(r.o[a]);
            let iv = f32x4_splat(r.inv[a]);
            let lo = f32x4_sub(f32x4_sub(v128_load(n.lo[a].as_ptr() as *const v128), o), s);
            let hi = f32x4_add(f32x4_sub(v128_load(n.hi[a].as_ptr() as *const v128), o), s);
            let t1 = f32x4_mul(lo, iv);
            let t2 = f32x4_mul(hi, iv);
            tn = f32x4_pmax(tn, f32x4_pmin(t1, t2));
            tf = f32x4_pmin(tf, f32x4_pmax(t1, t2));
        }
        let m = i32x4_bitmask(f32x4_le(tn, tf)) as u32;
        let mut out = [0.0f32; 4];
        v128_store(out.as_mut_ptr() as *mut v128, tn);
        (m, out)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn ray4(n: &Node, r: &Ray32, tmax: f32) -> (u32, [f32; 4]) {
    #[inline(always)]
    fn pmin(a: f32, b: f32) -> f32 { if b < a { b } else { a } }
    #[inline(always)]
    fn pmax(a: f32, b: f32) -> f32 { if a < b { b } else { a } }
    let mut m = 0;
    let mut out = [0.0f32; 4];
    for s in 0..4 {
        let mut tn = 0.0f32;
        let mut tf = tmax;
        for a in 0..3 {
            let lo = (n.lo[a][s] - r.o[a]) - r.slack;
            let hi = (n.hi[a][s] - r.o[a]) + r.slack;
            let t1 = lo * r.inv[a];
            let t2 = hi * r.inv[a];
            tn = pmax(tn, pmin(t1, t2));
            tf = pmin(tf, pmax(t1, t2));
        }
        out[s] = tn;
        m |= ((tn <= tf) as u32) << s;
    }
    (m, out)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{fmin, v3};

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn boxes(n: usize, r: &mut Lcg, far: f64) -> Vec<Aabb> {
        (0..n).map(|_| {
            let c = v3(far + r.f() * 200.0, r.f() * 20.0, -far + r.f() * 200.0);
            Aabb::around(c, v3(0.1 + r.f(), 0.1 + r.f(), 0.1 + r.f()))
        }).collect()
    }

    #[test]
    fn aabb_query_matches_brute_force() {
        for &far in &[0.0, 950_000.0] {
            let mut r = Lcg(7);
            let bx = boxes(3000, &mut r, far);
            let mut t = Bvh::new(v3(far, 0.0, -far));
            for (i, b) in bx.iter().enumerate() { t.set(i as u32, b); }
            t.rebuild();
            // moves, removals and inserts after the build
            for i in 0..500 { let b = bx[i].grow(0.0); let c = b.center() + v3(r.f() * 5.0, 0.0, 0.0); t.set(i as u32, &Aabb::around(c, b.half())); }
            for i in 500..600 { t.remove(i as u32); }
            for i in 3000..3050u32 { t.set(i, &Aabb::around(v3(far + 50.0, 5.0, -far + 50.0), v3(1.0, 1.0, 1.0))); }
            t.refit();
            for _ in 0..200 {
                let q = Aabb::around(v3(far + r.f() * 200.0, r.f() * 20.0, -far + r.f() * 200.0), v3(3.0, 3.0, 3.0));
                let mut got = Vec::new();
                t.query_aabb(&q, |id| { got.push(id); true });
                got.sort();
                let mut want: Vec<u32> = (0..3050u32).filter(|&i| t.contains(i) && t.item_box(i).overlaps(&q)).collect();
                want.sort();
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn ray_finds_the_closest_box() {
        let mut r = Lcg(3);
        let far = 950_000.0;
        let bx = boxes(2000, &mut r, far);
        let mut t = Bvh::new(v3(far, 0.0, -far));
        for (i, b) in bx.iter().enumerate() { t.set(i as u32, b); }
        t.rebuild();
        for _ in 0..300 {
            let o = v3(far - 10.0, r.f() * 20.0, -far + r.f() * 200.0);
            let d = v3(1.0, r.f() * 0.2 - 0.1, r.f() * 0.2 - 0.1).norm_or(V3::X);
            let inv = safe_inv(d);
            let best = t.ray(o, d, 1000.0, |id, tm| t_box(&bx[id as usize], o, inv, tm));
            let want = bx.iter().filter_map(|b| b.ray(o, inv, 1000.0).map(|x| x.0)).fold(1000.0, fmin);
            assert_eq!(best, want);
        }
        fn t_box(b: &Aabb, o: V3, inv: V3, tm: f64) -> Option<f64> { b.ray(o, inv, tm).map(|x| x.0) }
    }

    #[test]
    fn incremental_inserts_match_brute_force() {
        // a built tree, then inserts in batches past insert_at (not a rebuild: under live / 8),
        // interleaved with removals that free slots: queries and rays agree with brute force
        let far = 950_000.0;
        let mut r = Lcg(17);
        let bx = boxes(4000, &mut r, far);
        let mut t = Bvh::new(v3(far, 0.0, -far));
        for i in 0..3000 { t.set(i as u32, &bx[i]); }
        t.rebuild();
        let r0 = t.rebuilds;
        let mut next = 3000u32;
        for round in 0..20 {
            for _ in 0..40 { t.set(next, &bx[next as usize]); next += 1; }
            for k in 0..10u32 { t.remove(round * 37 + k * 3); }
            t.refit();
            assert_eq!(t.pending_len(), 0, "round {round}");
            for _ in 0..30 {
                let q = Aabb::around(v3(far + r.f() * 200.0, r.f() * 20.0, -far + r.f() * 200.0), v3(4.0, 4.0, 4.0));
                let mut got = Vec::new();
                t.query_aabb(&q, |id| { got.push(id); true });
                got.sort();
                let want: Vec<u32> = (0..next).filter(|&i| t.contains(i) && t.item_box(i).overlaps(&q)).collect();
                assert_eq!(got, want, "round {round}");
                let o = v3(far - 10.0, r.f() * 20.0, -far + r.f() * 200.0);
                let d = v3(1.0, r.f() * 0.2 - 0.1, r.f() * 0.2 - 0.1).norm_or(V3::X);
                let inv = safe_inv(d);
                let best = t.ray(o, d, 1000.0, |id, tm| t.item_box(id).ray(o, inv, tm).map(|x| x.0));
                let want = (0..next).filter(|&i| t.contains(i)).filter_map(|i| t.item_box(i).ray(o, inv, 1000.0).map(|x| x.0)).fold(1000.0, fmin);
                assert_eq!(best, want);
            }
        }
        assert!(t.inserts >= 800);
        // the SAH guard may rebuild once the inserts degrade it; never per batch
        assert!(t.rebuilds - r0 <= 3, "{}", t.rebuilds - r0);
        // a few pending items stay pending (scanned) until insert_at
        for _ in 0..5 { t.set(next, &bx[(next as usize) % 4000]); next += 1; }
        t.refit();
        assert_eq!(t.pending_len(), 5);
    }

    #[test]
    fn refit_triggers_rebuild_on_degradation() {
        let mut r = Lcg(11);
        let bx = boxes(1000, &mut r, 0.0);
        let mut t = Bvh::new(V3::ZERO);
        for (i, b) in bx.iter().enumerate() { t.set(i as u32, b); }
        t.rebuild();
        let r0 = t.rebuilds;
        // scatter everything: the tree's boxes balloon
        for (i, b) in bx.iter().enumerate() { t.set(i as u32, &Aabb::around(v3(r.f() * 5000.0, 0.0, r.f() * 5000.0), b.half())); }
        t.refit();
        t.refit();
        assert!(t.rebuilds > r0);
    }
}
