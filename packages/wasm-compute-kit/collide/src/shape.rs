//! Collision shapes, in their own frame. Convex shapes are a *core* (a point, a segment, a box, a
//! hull) plus a rounding radius -- support(d) = core(d) + r d/|d| -- which is how GJK treats balls
//! and capsules exactly and cheaply. Composite shapes (height fields, triangle meshes) are
//! surfaces: queries and contacts go through their triangles.
//!
//! Shapes live in a world's shape table and colliders refer to them by id, so a thousand
//! instances of one rock or one building mesh share one copy (and one triangle BVH).

use crate::bvh::Bvh;
use crate::math::{angle, clamp, fmax, fmin, safe_inv, v3, Aabb, Iso, V3};
use crate::{gjk, hull::ConvexHull, tri};

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub t: f64,
    /// Unit normal at the hit, in the frame the ray was given in.
    pub n: V3,
    /// Shape-specific feature (a triangle index for composite shapes, else 0).
    pub feature: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub point: V3,
    pub inside: bool,
    pub feature: u32,
}

/// A regular grid of heights over local x (columns) and z (rows), from (0, 0). Cell (i, j) is
/// two triangles split along its (i, j)-(i+1, j+1) diagonal. A NaN height makes a hole: every
/// cell touching it has no triangles (caves, tunnels, a building's footprint cut out).
pub struct HeightField {
    pub nx: u32,
    pub nz: u32,
    pub dx: f64,
    pub dz: f64,
    pub h: Vec<f32>,
    pub lo: f64,
    pub hi: f64,
}

pub struct TriMesh {
    pub v: Vec<V3>,
    pub t: Vec<[u32; 3]>,
    pub bvh: Bvh,
    pub bounds: Aabb,
    /// Per triangle: the triangle across each edge (v0 v1, v1 v2, v2 v0); NONE on a border or a
    /// non-manifold edge. Vertices are welded by position for this (UV seams don't open a mesh).
    pub adj: Vec<[u32; 3]>,
    /// Every edge has exactly one twin, oriented the opposite way: inside / outside is exact.
    pub closed: bool,
}

pub enum Shape {
    Ball { r: f64 },
    Cuboid { h: V3 },
    /// Segment from (0, -hh, 0) to (0, hh, 0), radius r.
    Capsule { hh: f64, r: f64 },
    Convex(Box<ConvexHull>),
    HeightField(Box<HeightField>),
    TriMesh(Box<TriMesh>),
}

/// A shape at a scale: what a collider is (its shape id plus a per-collider scale), so one
/// library mesh or hull serves every placed copy at its own size. `k` is the scale along the
/// shape's local axes, every component > 0 (`Shape::scale_ok` says which shapes take which):
/// uniform for balls and rounded hulls, x = z for capsules, any for boxes, sharp hulls, height
/// fields and meshes. Scale 1 is bit-for-bit the unscaled shape.
#[derive(Clone, Copy)]
pub struct Inst<'a> {
    pub s: &'a Shape,
    pub k: V3,
}

impl<'a> From<&'a Shape> for Inst<'a> {
    #[inline(always)]
    fn from(s: &'a Shape) -> Inst<'a> { Inst { s, k: V3::ONE } }
}

impl<'a> Inst<'a> {
    #[inline(always)]
    pub fn new(s: &'a Shape, k: V3) -> Inst<'a> { Inst { s, k } }
    #[inline(always)]
    pub fn is_convex(&self) -> bool { self.s.is_convex() }

    pub fn aabb(&self, iso: &Iso) -> Aabb {
        let k = self.k;
        match self.s {
            Shape::Ball { r } => Aabb::around(iso.p, V3::splat(r * k.x)),
            Shape::Capsule { hh, r } => {
                let a = iso.dir(v3(0.0, hh * k.y, 0.0)).abs();
                Aabb::around(iso.p, a + V3::splat(r * k.x))
            }
            _ => self.s.local_aabb().scaled(k).transformed(iso),
        }
    }

    /// Ray o + t d (local frame), t in [0, tmax]. `solid`: an origin inside a convex shape hits at
    /// t = 0; otherwise the ray exits through the boundary. t is the same in the scaled frame
    /// (the ray is divided by k, origin and direction both).
    pub fn ray(&self, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> {
        let k = self.k;
        match self.s {
            Shape::Ball { r } => ray_sphere(o, d, V3::ZERO, r * k.x, tmax, solid),
            Shape::Cuboid { h } => ray_box(o, d, h.mul_elem(k), tmax, solid),
            Shape::Capsule { hh, r } => ray_capsule(o, d, hh * k.y, r * k.x, tmax, solid),
            Shape::Convex(c) => {
                if c.radius == 0.0 && !c.faces.is_empty() { scaled_ray(k, o, d, |o, d| c.ray(o, d, tmax, solid)) } else { gjk::ray_convex(*self, o, d, tmax, solid) }
            }
            Shape::HeightField(f) => scaled_ray(k, o, d, |o, d| f.ray(o, d, tmax)),
            Shape::TriMesh(m) => scaled_ray(k, o, d, |o, d| m.ray(o, d, tmax)),
        }
    }

    /// Closest point on the shape to local p (on the surface for composite shapes; p itself
    /// when `solid` and p is inside). `inside`: within a convex shape; below a height field;
    /// behind a mesh's surface by its angle-weighted pseudo-normals (exact for closed meshes).
    pub fn project(&self, p: V3, solid: bool) -> Projection {
        let k = self.k;
        let pr = match self.s {
            Shape::Ball { r } => {
                let r = r * k.x;
                let l = p.len();
                let inside = l <= r;
                Projection { point: if l > 0.0 { p * (r / l) } else { v3(0.0, r, 0.0) }, inside, feature: 0 }
            }
            Shape::Cuboid { h } => project_box(p, h.mul_elem(k)),
            Shape::Capsule { hh, r } => {
                let (hh, r) = (hh * k.y, r * k.x);
                let c = v3(0.0, clamp(p.y, -hh, hh), 0.0);
                let d = p - c;
                let l = d.len();
                Projection { point: c + if l > 0.0 { d * (r / l) } else { v3(r, 0.0, 0.0) }, inside: l <= r, feature: 0 }
            }
            Shape::Convex(_) => gjk::project_convex(*self, p),
            Shape::HeightField(f) => f.project_k(p, k),
            Shape::TriMesh(m) => m.project_k(p, k),
        };
        if solid && pr.inside { Projection { point: p, ..pr } } else { pr }
    }

    /// Volume and principal inertia per unit density at this scale.
    pub fn mass_props(&self) -> (f64, V3) {
        let k = self.k;
        match self.s {
            Shape::Ball { r } => Shape::Ball { r: r * k.x }.mass_props(),
            Shape::Cuboid { h } => Shape::Cuboid { h: h.mul_elem(k) }.mass_props(),
            Shape::Capsule { hh, r } => Shape::Capsule { hh: hh * k.y, r: r * k.x }.mass_props(),
            Shape::Convex(c) => {
                if k == V3::ONE { return c.mass_props(); }
                // second moments C = tr(I)/2 - I scale as det(K) K C K; I = tr(C) - C
                let i = c.inertia_tensor();
                let tr = (i[0] + i[4] + i[8]) * 0.5;
                let det = k.x * k.y * k.z;
                let kk = [k.x, k.y, k.z];
                let mut cm = [0.0f64; 9];
                for r in 0..3 { for q in 0..3 { cm[r * 3 + q] = ((if r == q { tr } else { 0.0 }) - i[r * 3 + q]) * kk[r] * kk[q] * det; } }
                let t2 = cm[0] + cm[4] + cm[8];
                (c.mass_props().0 * det, v3(t2 - cm[0], t2 - cm[4], t2 - cm[8]))
            }
            _ => (0.0, V3::ZERO),
        }
    }
}

/// A ray in a scaled frame through the unscaled shape: o / k, d / k (the same t), the normal back
/// by the inverse transpose (n / k, renormalized; untouched for a uniform scale).
#[inline]
fn scaled_ray(k: V3, o: V3, d: V3, f: impl FnOnce(V3, V3) -> Option<RayHit>) -> Option<RayHit> {
    // (x / 1 is exact: scale 1 is the unscaled ray bit for bit)
    let mut h = f(o.div_elem(k), d.div_elem(k))?;
    if !k.is_uniform() { h.n = h.n.div_elem(k).norm_or(h.n); }
    Some(h)
}

impl Shape {
    pub fn is_convex(&self) -> bool { !matches!(self, Shape::HeightField(_) | Shape::TriMesh(_)) }

    /// Can a collider carry this scale? Every component finite and > 0; balls and rounded hulls
    /// uniform only, capsules x = z (the radius scales with x, the segment with y).
    pub fn scale_ok(&self, k: V3) -> bool {
        let pos = |x: f64| x > 0.0 && x.is_finite();
        if !(pos(k.x) && pos(k.y) && pos(k.z)) { return false; }
        match self {
            Shape::Ball { .. } => k.is_uniform(),
            Shape::Capsule { .. } => k.x == k.z,
            Shape::Convex(c) => c.radius == 0.0 || k.is_uniform(),
            _ => true,
        }
    }

    /// Heap bytes held by the shape (capacities; the enum itself not counted).
    pub fn heap_bytes(&self) -> usize {
        match self {
            Shape::Convex(c) => c.heap_bytes(),
            Shape::HeightField(f) => core::mem::size_of::<HeightField>() + f.h.capacity() * 4,
            Shape::TriMesh(m) => m.heap_bytes(),
            _ => 0,
        }
    }

    /// The rounding radius of a convex shape (0 for boxes and hulls without one).
    pub fn margin(&self) -> f64 {
        match self {
            Shape::Ball { r } | Shape::Capsule { r, .. } => *r,
            Shape::Convex(c) => c.radius,
            _ => 0.0,
        }
    }

    /// Support point of the core along d (local frame).
    #[inline]
    pub fn core_support(&self, d: V3) -> V3 {
        match self {
            Shape::Ball { .. } => V3::ZERO,
            Shape::Cuboid { h } => v3(sgn(d.x) * h.x, sgn(d.y) * h.y, sgn(d.z) * h.z),
            Shape::Capsule { hh, .. } => v3(0.0, sgn(d.y) * hh, 0.0),
            Shape::Convex(c) => c.support(d),
            _ => V3::ZERO,
        }
    }

    pub fn local_aabb(&self) -> Aabb {
        match self {
            Shape::Ball { r } => Aabb::around(V3::ZERO, V3::splat(*r)),
            Shape::Cuboid { h } => Aabb::around(V3::ZERO, *h),
            Shape::Capsule { hh, r } => Aabb::around(V3::ZERO, v3(*r, hh + r, *r)),
            Shape::Convex(c) => c.bounds.grow(c.radius),
            Shape::HeightField(f) => Aabb::new(v3(0.0, f.lo, 0.0), v3(f.dx * (f.nx - 1) as f64, f.hi, f.dz * (f.nz - 1) as f64)),
            Shape::TriMesh(m) => m.bounds,
        }
    }

    pub fn aabb(&self, iso: &Iso) -> Aabb { Inst::from(self).aabb(iso) }
    pub fn ray(&self, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> { Inst::from(self).ray(o, d, tmax, solid) }
    pub fn project(&self, p: V3, solid: bool) -> Projection { Inst::from(self).project(p, solid) }

    /// Volume and the principal inertia per unit density (for bodies built on a collider).
    pub fn mass_props(&self) -> (f64, V3) {
        use core::f64::consts::PI;
        match self {
            Shape::Ball { r } => {
                let v = 4.0 / 3.0 * PI * r * r * r;
                (v, V3::splat(0.4 * v * r * r))
            }
            Shape::Cuboid { h } => {
                let v = 8.0 * h.x * h.y * h.z;
                (v, v3(v / 3.0 * (h.y * h.y + h.z * h.z), v / 3.0 * (h.x * h.x + h.z * h.z), v / 3.0 * (h.x * h.x + h.y * h.y)))
            }
            Shape::Capsule { hh, r } => {
                let cyl = PI * r * r * 2.0 * hh;
                let sph = 4.0 / 3.0 * PI * r * r * r;
                let iy = cyl * r * r / 2.0 + sph * 0.4 * r * r;
                let cap = sph * (83.0 / 320.0 * r * r + (hh + 3.0 * r / 8.0) * (hh + 3.0 * r / 8.0));
                let ix = cyl * (3.0 * r * r + 4.0 * hh * hh) / 12.0 + cap;
                (cyl + sph, v3(ix, iy, ix))
            }
            Shape::Convex(c) => c.mass_props(),
            _ => (0.0, V3::ZERO),
        }
    }
}

#[inline(always)]
fn sgn(x: f64) -> f64 { if x < 0.0 { -1.0 } else { 1.0 } }

pub fn ray_sphere(o: V3, d: V3, c: V3, r: f64, tmax: f64, solid: bool) -> Option<RayHit> {
    let m = o - c;
    let a = d.len2();
    if a == 0.0 { return None; }
    let b = m.dot(d);
    let cc = m.len2() - r * r;
    if cc <= 0.0 && solid { return Some(RayHit { t: 0.0, n: m.norm_or(-d.norm_or(V3::Y)), feature: 0 }); }
    if cc > 0.0 && b > 0.0 { return None; }
    let disc = b * b - a * cc;
    if disc < 0.0 { return None; }
    let s = disc.sqrt();
    let t = if cc > 0.0 { (-b - s) / a } else { (-b + s) / a };
    if t < 0.0 || t > tmax { return None; }
    let p = m + d * t;
    Some(RayHit { t, n: p.norm_or(V3::Y), feature: 0 })
}

pub fn ray_box(o: V3, d: V3, h: V3, tmax: f64, solid: bool) -> Option<RayHit> {
    let inv = safe_inv(d);
    let mut tn = f64::NEG_INFINITY;
    let mut tf = f64::INFINITY;
    let mut an = 0;
    let mut af = 0;
    for a in 0..3 {
        let t1 = (-h[a] - o[a]) * inv[a];
        let t2 = (h[a] - o[a]) * inv[a];
        let (lo, hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
        if lo > tn { tn = lo; an = a; }
        if hi < tf { tf = hi; af = a; }
    }
    if tn > tf || tf < 0.0 { return None; }
    let axis_n = |a: usize, sgnd: f64| -> V3 { let mut n = [0.0; 3]; n[a] = sgnd; v3(n[0], n[1], n[2]) };
    if tn >= 0.0 {
        if tn > tmax { return None; }
        return Some(RayHit { t: tn, n: axis_n(an, -sgn(d[an])), feature: 0 });
    }
    // origin inside
    if solid { return Some(RayHit { t: 0.0, n: project_box(o, h).point.norm_or(V3::Y), feature: 0 }); }
    if tf > tmax { return None; }
    Some(RayHit { t: tf, n: axis_n(af, sgn(d[af])), feature: 0 })
}

pub fn ray_capsule(o: V3, d: V3, hh: f64, r: f64, tmax: f64, solid: bool) -> Option<RayHit> {
    // inside: the segment's distance
    let c0 = v3(0.0, clamp(o.y, -hh, hh), 0.0);
    if (o - c0).len2() <= r * r {
        if solid { return Some(RayHit { t: 0.0, n: (o - c0).norm_or(V3::X), feature: 0 }); }
        // exit: the farthest of the cylinder exit and the caps' exits, along the ray
        let mut best: Option<RayHit> = None;
        for &cy in &[-hh, hh] {
            if let Some(h) = ray_sphere(o, d, v3(0.0, cy, 0.0), r, tmax, false) {
                let py = o.y + d.y * h.t;
                if (cy < 0.0 && py <= -hh) || (cy > 0.0 && py >= hh) {
                    if best.map_or(true, |b| h.t > b.t) { best = Some(h); }
                }
            }
        }
        if let Some(h) = ray_cylinder(o, d, hh, r, tmax, true) { if best.map_or(true, |b| h.t > b.t) { best = Some(h); } }
        return best;
    }
    let mut best: Option<RayHit> = ray_cylinder(o, d, hh, r, tmax, false);
    for &cy in &[-hh, hh] {
        if let Some(h) = ray_sphere(o, d, v3(0.0, cy, 0.0), r, tmax, false) {
            if best.map_or(true, |b| h.t < b.t) { best = Some(h); }
        }
    }
    best
}

/// Ray against the side of the cylinder |xz| = r, |y| <= hh: entry (or exit).
fn ray_cylinder(o: V3, d: V3, hh: f64, r: f64, tmax: f64, exit: bool) -> Option<RayHit> {
    let a = d.x * d.x + d.z * d.z;
    if a == 0.0 { return None; }
    let b = o.x * d.x + o.z * d.z;
    let c = o.x * o.x + o.z * o.z - r * r;
    let disc = b * b - a * c;
    if disc < 0.0 { return None; }
    let s = disc.sqrt();
    let t = if exit { (-b + s) / a } else { (-b - s) / a };
    if t < 0.0 || t > tmax { return None; }
    let p = o + d * t;
    if p.y < -hh || p.y > hh { return None; }
    Some(RayHit { t, n: v3(p.x, 0.0, p.z).norm_or(V3::X), feature: 0 })
}

pub fn project_box(p: V3, h: V3) -> Projection {
    let q = v3(clamp(p.x, -h.x, h.x), clamp(p.y, -h.y, h.y), clamp(p.z, -h.z, h.z));
    let inside = q == p;
    if !inside { return Projection { point: q, inside, feature: 0 }; }
    // inside: push to the nearest face
    let gap = h - p.abs();
    let a = if gap.x <= gap.y && gap.x <= gap.z { 0 } else if gap.y <= gap.z { 1 } else { 2 };
    let mut out = [p.x, p.y, p.z];
    out[a] = if p[a] < 0.0 { -h[a] } else { h[a] };
    Projection { point: v3(out[0], out[1], out[2]), inside, feature: 0 }
}

// ---------------------------------------------------------------------------------------------
// height field

impl HeightField {
    pub fn new(nx: u32, nz: u32, dx: f64, dz: f64, h: Vec<f32>) -> HeightField {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &y in &h { if y.is_finite() { lo = fmin(lo, y as f64); hi = fmax(hi, y as f64); } }
        if lo > hi { lo = 0.0; hi = 0.0; }
        HeightField { nx: nx.max(2), nz: nz.max(2), dx, dz, h, lo, hi }
    }
    #[inline(always)]
    pub fn at(&self, i: u32, j: u32) -> V3 {
        v3(i as f64 * self.dx, self.h[(j * self.nx + i) as usize] as f64, j as f64 * self.dz)
    }
    /// The two triangles of cell (i, j), None for a hole. Feature ids: (j * (nx-1) + i) * 2 + k.
    #[inline]
    pub fn cell(&self, i: u32, j: u32) -> Option<[[V3; 3]; 2]> {
        let (p00, p10, p01, p11) = (self.at(i, j), self.at(i + 1, j), self.at(i, j + 1), self.at(i + 1, j + 1));
        if !(p00.y.is_finite() && p10.y.is_finite() && p01.y.is_finite() && p11.y.is_finite()) { return None; }
        Some([[p00, p01, p11], [p00, p11, p10]])
    }
    #[inline]
    pub fn feature(&self, i: u32, j: u32, k: u32) -> u32 { (j * (self.nx - 1) + i) * 2 + k }
    pub fn tri(&self, feature: u32) -> Option<[V3; 3]> {
        let c = feature / 2;
        let (i, j) = (c % (self.nx - 1), c / (self.nx - 1));
        if j >= self.nz - 1 { return None; }
        self.cell(i, j).map(|t| t[(feature & 1) as usize])
    }
    /// Cells whose columns overlap the local box (inclusive index ranges), or None outside.
    pub fn cells_in(&self, b: &Aabb) -> Option<(u32, u32, u32, u32)> {
        if b.max.y < self.lo || b.min.y > self.hi { return None; }
        let fx = |x: f64| (x / self.dx).floor();
        let fz = |z: f64| (z / self.dz).floor();
        let (cx, cz) = ((self.nx - 2) as f64, (self.nz - 2) as f64);
        let (i0, i1, j0, j1) = (fx(b.min.x), fx(b.max.x), fz(b.min.z), fz(b.max.z));
        if i1 < 0.0 || j1 < 0.0 || i0 > cx || j0 > cz { return None; }
        Some((clamp(i0, 0.0, cx) as u32, clamp(i1, 0.0, cx) as u32, clamp(j0, 0.0, cz) as u32, clamp(j1, 0.0, cz) as u32))
    }
    /// Every triangle (feature, corners) under a local box.
    pub fn for_tris(&self, b: &Aabb, mut f: impl FnMut(u32, &[V3; 3]) -> bool) -> bool {
        let Some((i0, i1, j0, j1)) = self.cells_in(b) else { return true };
        for j in j0..=j1 {
            for i in i0..=i1 {
                if let Some(t) = self.cell(i, j) {
                    for k in 0..2 {
                        let tr = &t[k];
                        let lo = tr[0].min(tr[1]).min(tr[2]).y;
                        let hi = tr[0].max(tr[1]).max(tr[2]).y;
                        if hi < b.min.y || lo > b.max.y { continue; }
                        if !f(self.feature(i, j, k as u32), tr) { return false; }
                    }
                }
            }
        }
        true
    }

    /// First hit along the ray: a 2D DDA over the cells the ray's column crosses, near to far.
    pub fn ray(&self, o: V3, d: V3, tmax: f64) -> Option<RayHit> {
        let bounds = Aabb::new(v3(0.0, self.lo, 0.0), v3(self.dx * (self.nx - 1) as f64, self.hi, self.dz * (self.nz - 1) as f64));
        let inv = safe_inv(d);
        let (t0, t1) = bounds.grow(1e-9).ray(o, inv, tmax)?;
        let p = o + d * t0;
        let (cx, cz) = (self.nx as i64 - 2, self.nz as i64 - 2);
        let mut i = ((p.x / self.dx).floor() as i64).clamp(0, cx);
        let mut j = ((p.z / self.dz).floor() as i64).clamp(0, cz);
        let (si, sj) = (if d.x > 0.0 { 1 } else { -1 }, if d.z > 0.0 { 1 } else { -1 });
        // t at which the ray crosses the next column boundary in x and z
        let next = |k: i64, s: i64, cell: f64, oc: f64, ic: f64| -> f64 {
            let b = if s > 0 { (k + 1) as f64 * cell } else { k as f64 * cell };
            let t = (b - oc) * ic;
            if t.is_finite() { t } else { f64::INFINITY }
        };
        let (dtx, dtz) = ((self.dx * inv.x).abs(), (self.dz * inv.z).abs());
        let mut tx = if d.x.abs() < 1e-300 { f64::INFINITY } else { next(i, si, self.dx, o.x, inv.x) };
        let mut tz = if d.z.abs() < 1e-300 { f64::INFINITY } else { next(j, sj, self.dz, o.z, inv.z) };
        loop {
            if let Some(t) = self.cell(i as u32, j as u32) {
                let mut best: Option<RayHit> = None;
                for k in 0..2 {
                    if let Some((th, n)) = tri::ray(o, d, t[k][0], t[k][1], t[k][2], tmax) {
                        if best.map_or(true, |b| th < b.t) { best = Some(RayHit { t: th, n, feature: self.feature(i as u32, j as u32, k as u32) }); }
                    }
                }
                if best.is_some() { return best; }
            }
            let tn = fmin(tx, tz);
            if tn > t1 { return None; }
            if tx <= tz {
                i += si;
                if i < 0 || i > cx { return None; }
                tx += dtx;
            } else {
                j += sj;
                if j < 0 || j > cz { return None; }
                tz += dtz;
            }
        }
    }

    /// Height of the surface at local (x, z), NaN over holes or outside.
    pub fn height(&self, x: f64, z: f64) -> f64 {
        let (fx, fz) = (x / self.dx, z / self.dz);
        if !(fx >= 0.0 && fz >= 0.0 && fx <= (self.nx - 1) as f64 && fz <= (self.nz - 1) as f64) { return f64::NAN; }
        let i = (fx.floor() as u32).min(self.nx - 2);
        let j = (fz.floor() as u32).min(self.nz - 2);
        let (u, w) = (fx - i as f64, fz - j as f64);
        let (h00, h10, h01, h11) = (self.at(i, j).y, self.at(i + 1, j).y, self.at(i, j + 1).y, self.at(i + 1, j + 1).y);
        if w >= u { h00 + (h11 - h01) * u + (h01 - h00) * w } else { h00 + (h10 - h00) * u + (h11 - h10) * w }
    }

    /// Closest surface point to p in a frame scaled by k (1 for the field's own).
    pub fn project_k(&self, p: V3, k: V3) -> Projection {
        let h = self.height(p.x / k.x, p.z / k.z) * k.y;
        // a first bound: straight down (or up) to the surface, else to the box
        let r = if h.is_finite() { (p.y - h).abs() } else {
            let b = Aabb::new(v3(0.0, self.lo, 0.0), v3(self.dx * (self.nx - 1) as f64, self.hi, self.dz * (self.nz - 1) as f64)).scaled(k);
            (p - p.max(b.min).min(b.max)).len() + self.dx * k.x + self.dz * k.z + (self.hi - self.lo) * k.y
        };
        let mut best = Projection { point: if h.is_finite() { v3(p.x, h, p.z) } else { p }, inside: h.is_finite() && p.y < h, feature: u32::MAX };
        // nearest triangle within r (shrinking as we go)
        let b = Aabb::around(p, V3::splat(r)).unscaled(k);
        let mut best_d2 = if h.is_finite() { r * r } else { f64::INFINITY };
        self.for_tris(&b, |f, t| {
            let (q, _) = tri::closest_point(p, t[0].mul_elem(k), t[1].mul_elem(k), t[2].mul_elem(k));
            let d2 = (q - p).len2();
            if d2 <= best_d2 { best_d2 = d2; best.point = q; best.feature = f; }
            true
        });
        best
    }

    pub fn project(&self, p: V3) -> Projection { self.project_k(p, V3::ONE) }
}

// ---------------------------------------------------------------------------------------------
// triangle mesh


const NO_TRI: u32 = u32::MAX;

impl TriMesh {
    pub fn new(v: Vec<V3>, t: Vec<[u32; 3]>) -> TriMesh {
        let mut bvh = Bvh::new(V3::ZERO);
        let mut bounds = Aabb::EMPTY;
        for p in &v { bounds = bounds.include(*p); }
        let nv = v.len() as u32;
        let t: Vec<[u32; 3]> = t.into_iter().filter(|x| x[0] < nv && x[1] < nv && x[2] < nv).collect();
        for (k, x) in t.iter().enumerate() {
            let b = Aabb::EMPTY.include(v[x[0] as usize]).include(v[x[1] as usize]).include(v[x[2] as usize]);
            bvh.set(k as u32, &b);
        }
        bvh.rebuild();
        bvh.freeze();
        if bounds.min.x > bounds.max.x { bounds = Aabb::around(V3::ZERO, V3::ZERO); }
        let (adj, closed) = topology(&v, &t);
        TriMesh { v, t, bvh, bounds, adj, closed }
    }
    #[inline]
    pub fn tri(&self, k: u32) -> [V3; 3] {
        let x = &self.t[k as usize];
        [self.v[x[0] as usize], self.v[x[1] as usize], self.v[x[2] as usize]]
    }
    pub fn heap_bytes(&self) -> usize {
        core::mem::size_of::<TriMesh>() + self.v.capacity() * 24 + self.t.capacity() * 12 + self.bvh.heap_bytes()
            + self.adj.capacity() * 12
    }
    pub fn for_tris(&self, b: &Aabb, mut f: impl FnMut(u32, &[V3; 3]) -> bool) -> bool {
        self.bvh.query_aabb(b, |k| { let t = self.tri(k); f(k, &t) })
    }
    pub fn ray(&self, o: V3, d: V3, tmax: f64) -> Option<RayHit> {
        let mut best: Option<RayHit> = None;
        self.bvh.ray(o, d, tmax, |k, tm| {
            let t = self.tri(k);
            let (th, n) = tri::ray(o, d, t[0], t[1], t[2], tm)?;
            if best.map_or(true, |b| th < b.t) { best = Some(RayHit { t: th, n, feature: k }); }
            Some(th)
        });
        best
    }
    pub fn project(&self, p: V3) -> Projection { self.project_k(p, V3::ONE) }

    /// Closest surface point to p in a frame scaled by k, and whether p is behind the surface
    /// there: by the angle-weighted pseudo-normal (Baerentzen and Aanaes) of the feature it lands
    /// on, face, edge or vertex -- exact inside / outside for a closed mesh, at any scale.
    pub fn project_k(&self, p: V3, k: V3) -> Projection {
        // (x / 1 and x * 1 are exact: scale 1 is the unscaled path bit for bit)
        let pl = p.div_elem(k);
        // the tree is unscaled: a scaled distance d is at least kmin x the unscaled one, so
        // d / kmin bounds what the tree may prune
        let kmin = k.min_elem();
        let mut best = Projection { point: p, inside: false, feature: u32::MAX };
        let mut bd = f64::INFINITY;
        let mut region = 6u8;
        self.bvh.nearest(pl, f64::INFINITY, |tk, _| {
            let t = self.tri(tk);
            let (q, reg) = tri::closest_point(p, t[0].mul_elem(k), t[1].mul_elem(k), t[2].mul_elem(k));
            let d = (q - p).len();
            if d < bd { bd = d; best.point = q; best.feature = tk; region = reg; }
            Some(d / kmin)
        });
        if best.feature != u32::MAX {
            best.inside = (p - best.point).dot(self.pseudo_normal(best.feature, region, k)) < 0.0;
        }
        best
    }

    /// Triangle f's corners in a frame scaled by k.
    #[inline]
    fn tri_k(&self, f: u32, k: V3) -> [V3; 3] {
        let t = self.tri(f);
        [t[0].mul_elem(k), t[1].mul_elem(k), t[2].mul_elem(k)]
    }

    /// The angle-weighted pseudo-normal (not unit) at a closest-point region of triangle f
    /// (tri::closest_point's: 0..2 vertex, 3..5 edge, 6 face), in the frame scaled by k: the
    /// face's normal, the sum of the unit normals of an edge's two faces, or over a vertex's fan
    /// (walked through the edge adjacency) each face's unit normal times its angle there.
    pub fn pseudo_normal(&self, f: u32, region: u8, k: V3) -> V3 {
        let t = self.tri_k(f, k);
        let nf = (t[1] - t[0]).cross(t[2] - t[0]);
        match region {
            0..=2 => self.vertex_normal(f, region as usize, k),
            3..=5 => {
                let o = self.adj[f as usize][(region - 3) as usize];
                let u = nf.norm_or(V3::ZERO);
                if o == NO_TRI { return u; }
                let s = self.tri_k(o, k);
                u + (s[1] - s[0]).cross(s[2] - s[0]).norm_or(V3::ZERO)
            }
            _ => nf,
        }
    }

    /// The corner of triangle g at position p (welded vertices match by position).
    #[inline]
    fn corner_at(&self, g: u32, p: V3) -> Option<usize> { (0..3).find(|&j| self.v[self.t[g as usize][j] as usize] == p) }

    fn vertex_normal(&self, f: u32, c: usize, k: V3) -> V3 {
        let p0 = self.v[self.t[f as usize][c] as usize];
        let mut n = V3::ZERO;
        let mut add = |g: u32, j: usize| {
            let t = self.tri_k(g, k);
            let (e1, e2) = (t[(j + 1) % 3] - t[j], t[(j + 2) % 3] - t[j]);
            let x = e1.cross(e2);
            if let Some(u) = x.try_norm(1e-300) { n += u * angle(x.len(), e1.dot(e2)); }
        };
        add(f, c);
        // around the vertex one way (crossing the edge leaving it), then, if the fan is open, the other
        let (mut g, mut j) = (f, c);
        let mut closed_fan = false;
        for _ in 0..256 {
            let h = self.adj[g as usize][j];
            if h == NO_TRI { break; }
            if h == f { closed_fan = true; break; }
            let Some(jh) = self.corner_at(h, p0) else { break };
            add(h, jh);
            g = h; j = jh;
        }
        if !closed_fan {
            let (mut g, mut j) = (f, c);
            for _ in 0..256 {
                let h = self.adj[g as usize][(j + 2) % 3];
                if h == NO_TRI || h == f { break; }
                let Some(jh) = self.corner_at(h, p0) else { break };
                add(h, jh);
                g = h; j = jh;
            }
        }
        n
    }
}

/// Edge adjacency and closedness, with vertices welded by exact position. Sort-based (no hash
/// iteration): the same result everywhere.
fn topology(v: &[V3], t: &[[u32; 3]]) -> (Vec<[u32; 3]>, bool) {
    // canonical vertex: the lowest index at the same position
    let key = |i: u32| { let p = v[i as usize]; (p.x.to_bits(), p.y.to_bits(), p.z.to_bits()) };
    let mut ord: Vec<u32> = (0..v.len() as u32).collect();
    ord.sort_unstable_by(|&a, &b| key(a).cmp(&key(b)).then(a.cmp(&b)));
    let mut canon = vec![0u32; v.len()];
    let mut i = 0;
    while i < ord.len() {
        let mut j = i;
        while j < ord.len() && key(ord[j]) == key(ord[i]) { canon[ord[j] as usize] = ord[i]; j += 1; }
        i = j;
    }
    // undirected edges (lo, hi, tri, edge, forward)
    let mut es: Vec<(u32, u32, u32, u8, bool)> = Vec::with_capacity(t.len() * 3);
    for (f, x) in t.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (canon[x[e] as usize], canon[x[(e + 1) % 3] as usize]);
            if a == b { continue; }
            es.push((a.min(b), a.max(b), f as u32, e as u8, a < b));
        }
    }
    es.sort_unstable();
    let mut adj = vec![[NO_TRI; 3]; t.len()];
    let mut closed = !t.is_empty();
    let mut i = 0;
    while i < es.len() {
        let mut j = i + 1;
        while j < es.len() && es[j].0 == es[i].0 && es[j].1 == es[i].1 { j += 1; }
        if j - i == 2 && es[i].4 != es[i + 1].4 {
            let (p, q) = (es[i], es[i + 1]);
            adj[p.2 as usize][p.3 as usize] = q.2;
            adj[q.2 as usize][q.3 as usize] = p.2;
        } else {
            closed = false;
        }
        i = j;
    }
    (adj, closed)
}
