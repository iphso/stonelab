//! Convex hulls: points, faces (outward planes with their vertex loops) and a rounding radius.
//! Built by quickhull (farthest point first, conflict lists), then coplanar triangles merged into
//! polygon faces -- the face clipping of the narrow phase wants a box's side as one quad, not two
//! triangles. Support is hill climbing over vertex adjacency past 16 points.
//!
//! Rays: every hull carries a 4-wide BVH over its face polygons. Past `FACE_BVH_MIN` faces a ray
//! walks it front to back (the first face whose polygon holds the ray's crossing is the entry,
//! or the exit when the origin is inside), so a 500-face rock costs a few node visits instead
//! of 500 plane tests. Smaller hulls clip against every plane (Cyrus-Beck), which is cheaper there.

use std::collections::HashMap;

use crate::bvh::Bvh;
use crate::math::{safe_inv, Aabb, V3};
use crate::shape::RayHit;

/// Hulls with more faces than this ray-cast through their face BVH (bench/collide-gaps.ts:
/// the plane test is cheaper below about 40 faces, the BVH above: 2.2 vs 0.39 us at 500).
pub const FACE_BVH_MIN: usize = 40;

/// Ray methods (`ConvexHull::ray_with`, the col_shape_rays bench export).
pub const RAY_AUTO: u32 = 0;
pub const RAY_PLANES: u32 = 1;
pub const RAY_GJK: u32 = 2;
pub const RAY_FACES: u32 = 3;

pub struct HullFace {
    /// Outward unit normal and offset: n . x = d on the face.
    pub n: V3,
    pub d: f64,
    /// Vertex indices, counter-clockwise seen from outside.
    pub verts: Vec<u32>,
}

pub struct ConvexHull {
    /// The hull's vertices only (interior and mid-edge points dropped).
    pub pts: Vec<V3>,
    pub faces: Vec<HullFace>,
    pub radius: f64,
    pub bounds: Aabb,
    /// Centre of volume (local frame).
    pub centroid: V3,
    /// Per vertex: the vertices it shares a face edge with.
    pub adj: Vec<Vec<u32>>,
    volume: f64,
    /// Inertia per unit density about the centroid, row-major.
    inertia: [f64; 9],
    /// The face polygons' boxes (local frame), for rays.
    pub fbvh: Bvh,
}

struct Tri {
    v: [u32; 3],
    n: V3,
    d: f64,
    alive: bool,
    outside: Vec<u32>,
}

fn plane(p: &[V3], v: [u32; 3]) -> (V3, f64) {
    let (a, b, c) = (p[v[0] as usize], p[v[1] as usize], p[v[2] as usize]);
    let n = (b - a).cross(c - a).norm_or(V3::Y);
    (n, n.dot(a))
}

impl ConvexHull {
    pub fn from_points(pts_in: &[V3], radius: f64) -> Option<ConvexHull> {
        let p: Vec<V3> = pts_in.iter().copied().filter(|x| x.is_finite()).collect();
        if p.len() < 4 { return None; }
        let mut bounds = Aabb::EMPTY;
        for x in &p { bounds = bounds.include(*x); }
        let diag = (bounds.max - bounds.min).len();
        if !(diag > 0.0) { return None; }
        let eps = diag * 1e-10;
        let merge_eps = diag * 1e-7;

        // initial tetrahedron: the farthest pair of axis extremes, the farthest from their line,
        // the farthest from their plane
        let mut ext = [0usize; 6];
        for (i, x) in p.iter().enumerate() {
            for a in 0..3 {
                if x[a] < p[ext[a]][a] { ext[a] = i; }
                if x[a] > p[ext[3 + a]][a] { ext[3 + a] = i; }
            }
        }
        let (mut i0, mut i1, mut best) = (0, 0, -1.0);
        for a in 0..6 {
            for b in a + 1..6 {
                let d = (p[ext[a]] - p[ext[b]]).len2();
                if d > best { best = d; i0 = ext[a]; i1 = ext[b]; }
            }
        }
        let dir = p[i1] - p[i0];
        let (mut i2, mut best) = (usize::MAX, 0.0);
        for (i, x) in p.iter().enumerate() {
            let d = dir.cross(*x - p[i0]).len2();
            if d > best { best = d; i2 = i; }
        }
        if i2 == usize::MAX || best.sqrt() / dir.len() <= merge_eps { return None; }
        let nrm = dir.cross(p[i2] - p[i0]).norm_or(V3::Y);
        let (mut i3, mut best) = (usize::MAX, 0.0);
        for (i, x) in p.iter().enumerate() {
            let d = (nrm.dot(*x - p[i0])).abs();
            if d > best { best = d; i3 = i; }
        }
        if i3 == usize::MAX || best <= merge_eps { return None; }

        let mut tris: Vec<Tri> = Vec::new();
        let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
        let ids = [i0 as u32, i1 as u32, i2 as u32, i3 as u32];
        let cen = (p[i0] + p[i1] + p[i2] + p[i3]) * 0.25;
        for f in [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]] {
            let mut v = [ids[f[0]], ids[f[1]], ids[f[2]]];
            let (n, d) = plane(&p, v);
            if n.dot(cen) - d > 0.0 { v.swap(1, 2); }
            let (n, d) = plane(&p, v);
            tris.push(Tri { v, n, d, alive: true, outside: Vec::new() });
        }
        for (k, t) in tris.iter().enumerate() {
            for e in 0..3 { edges.insert((t.v[e], t.v[(e + 1) % 3]), k as u32); }
        }
        for i in 0..p.len() {
            if ids.contains(&(i as u32)) { continue; }
            assign(&mut tris, 0, i as u32, &p, eps);
        }

        // quickhull: the lowest face with outside points, its farthest point
        let mut cursor = 0;
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 4 * p.len() + 16 { break; }
            while cursor < tris.len() && (!tris[cursor].alive || tris[cursor].outside.is_empty()) { cursor += 1; }
            if cursor >= tris.len() { break; }
            let f = cursor;
            let (mut ip, mut bd) = (tris[f].outside[0], f64::NEG_INFINITY);
            for &q in &tris[f].outside {
                let d = tris[f].n.dot(p[q as usize]) - tris[f].d;
                if d > bd { bd = d; ip = q; }
            }
            let pt = p[ip as usize];
            // visible region, connected from f
            let mut vis = vec![f as u32];
            let mut k = 0;
            while k < vis.len() {
                let g = vis[k] as usize;
                k += 1;
                for e in 0..3 {
                    let (a, b) = (tris[g].v[e], tris[g].v[(e + 1) % 3]);
                    if let Some(&h) = edges.get(&(b, a)) {
                        if !vis.contains(&h) && tris[h as usize].n.dot(pt) - tris[h as usize].d > eps { vis.push(h); }
                    }
                }
            }
            let mut horizon: Vec<(u32, u32)> = Vec::new();
            for &g in &vis {
                let t = &tris[g as usize];
                for e in 0..3 {
                    let (a, b) = (t.v[e], t.v[(e + 1) % 3]);
                    match edges.get(&(b, a)) {
                        Some(h) if vis.contains(h) => {}
                        _ => horizon.push((a, b)),
                    }
                }
            }
            let mut orphans: Vec<u32> = Vec::new();
            for &g in &vis {
                let t = &mut tris[g as usize];
                t.alive = false;
                for &q in &t.outside { if q != ip { orphans.push(q); } }
                t.outside = Vec::new();
                for e in 0..3 { edges.remove(&(t.v[e], t.v[(e + 1) % 3])); }
            }
            let first = tris.len();
            for &(a, b) in &horizon {
                let v = [a, b, ip];
                let (n, d) = plane(&p, v);
                let k = tris.len() as u32;
                tris.push(Tri { v, n, d, alive: true, outside: Vec::new() });
                for e in 0..3 { edges.insert((v[e], v[(e + 1) % 3]), k); }
            }
            for q in orphans { assign(&mut tris, first, q, &p, eps); }
            if cursor > first { cursor = first; }
            cursor = cursor.min(f);
        }

        // merge coplanar neighbours into polygons (region growing from the lowest triangle)
        let alive: Vec<usize> = (0..tris.len()).filter(|&k| tris[k].alive).collect();
        let mut group = vec![u32::MAX; tris.len()];
        let mut faces: Vec<HullFace> = Vec::new();
        for &seed in &alive {
            if group[seed] != u32::MAX { continue; }
            let gid = faces.len() as u32;
            let (n0, d0) = (tris[seed].n, tris[seed].d);
            let mut mem = vec![seed];
            group[seed] = gid;
            let mut k = 0;
            while k < mem.len() {
                let g = mem[k];
                k += 1;
                for e in 0..3 {
                    let (a, b) = (tris[g].v[e], tris[g].v[(e + 1) % 3]);
                    let Some(&h) = edges.get(&(b, a)) else { continue };
                    let h = h as usize;
                    if group[h] != u32::MAX { continue; }
                    let t = &tris[h];
                    let flat = t.n.dot(n0) > 1.0 - 1e-6 && t.v.iter().all(|&v| (n0.dot(p[v as usize]) - d0).abs() <= merge_eps);
                    if flat { group[h] = gid; mem.push(h); }
                }
            }
            // boundary loop
            let mut bnd: Vec<(u32, u32)> = Vec::new();
            let mut nsum = V3::ZERO;
            for &g in &mem {
                let t = &tris[g];
                let (a, b, c) = (p[t.v[0] as usize], p[t.v[1] as usize], p[t.v[2] as usize]);
                nsum += (b - a).cross(c - a);
                for e in 0..3 {
                    let (a, b) = (t.v[e], t.v[(e + 1) % 3]);
                    match edges.get(&(b, a)) {
                        Some(&h) if group[h as usize] == gid => {}
                        _ => bnd.push((a, b)),
                    }
                }
            }
            let mut loop_: Vec<u32> = Vec::with_capacity(bnd.len());
            let start = bnd.iter().map(|e| e.0).min().unwrap_or(0);
            let mut cur = start;
            for _ in 0..bnd.len() {
                loop_.push(cur);
                match bnd.iter().find(|e| e.0 == cur) {
                    Some(e) => cur = e.1,
                    None => break,
                }
                if cur == start { break; }
            }
            let n = nsum.norm_or(n0);
            if cur != start || loop_.len() != bnd.len() {
                // not a simple polygon: keep the triangles as faces
                for &g in &mem {
                    faces.push(HullFace { n: tris[g].n, d: tris[g].d, verts: tris[g].v.to_vec() });
                }
                continue;
            }
            // drop collinear (mid-edge) vertices
            let mut changed = true;
            while changed && loop_.len() > 3 {
                changed = false;
                for i in 0..loop_.len() {
                    let m = loop_.len();
                    let (a, b, c) = (p[loop_[(i + m - 1) % m] as usize], p[loop_[i] as usize], p[loop_[(i + 1) % m] as usize]);
                    if (b - a).cross(c - b).len() <= merge_eps * (c - a).len() {
                        loop_.remove(i);
                        changed = true;
                        break;
                    }
                }
            }
            let d = loop_.iter().map(|&v| n.dot(p[v as usize])).fold(f64::NEG_INFINITY, f64::max);
            faces.push(HullFace { n, d, verts: loop_ });
        }
        if faces.len() < 4 { return None; }

        // compact to the vertices the faces use
        let mut remap = vec![u32::MAX; p.len()];
        let mut pts: Vec<V3> = Vec::new();
        for f in &mut faces {
            for v in &mut f.verts {
                if remap[*v as usize] == u32::MAX { remap[*v as usize] = pts.len() as u32; pts.push(p[*v as usize]); }
                *v = remap[*v as usize];
            }
        }
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); pts.len()];
        for f in &faces {
            let m = f.verts.len();
            for i in 0..m {
                let (a, b) = (f.verts[i], f.verts[(i + 1) % m]);
                if !adj[a as usize].contains(&b) { adj[a as usize].push(b); }
                if !adj[b as usize].contains(&a) { adj[b as usize].push(a); }
            }
        }
        let mut bounds = Aabb::EMPTY;
        for x in &pts { bounds = bounds.include(*x); }
        let (volume, centroid, inertia) = mass(&pts, &faces);
        let mut fbvh = Bvh::new(V3::ZERO);
        for (i, f) in faces.iter().enumerate() {
            let mut b = Aabb::EMPTY;
            for &v in &f.verts { b = b.include(pts[v as usize]); }
            fbvh.set(i as u32, &b);
        }
        fbvh.rebuild();
        fbvh.freeze();
        Some(ConvexHull { pts, faces, radius, bounds, centroid, adj, volume, inertia, fbvh })
    }

    pub fn heap_bytes(&self) -> usize {
        core::mem::size_of::<ConvexHull>() + self.pts.capacity() * 24
            + self.faces.iter().map(|f| core::mem::size_of::<HullFace>() + f.verts.capacity() * 4).sum::<usize>()
            + self.adj.iter().map(|a| 24 + a.capacity() * 4).sum::<usize>() + self.fbvh.heap_bytes()
    }

    pub fn support(&self, d: V3) -> V3 { self.pts[self.support_index(d) as usize] }

    pub fn support_index(&self, d: V3) -> u32 {
        let mut best = 0u32;
        let mut bd = self.pts[0].dot(d);
        if self.pts.len() <= 16 || self.adj.len() != self.pts.len() {
            for (i, p) in self.pts.iter().enumerate().skip(1) {
                let x = p.dot(d);
                if x > bd { bd = x; best = i as u32; }
            }
            return best;
        }
        // hill climbing: on a convex hull a local maximum over edges is the global one
        for _ in 0..self.pts.len() {
            let mut moved = false;
            for &q in &self.adj[best as usize] {
                let x = self.pts[q as usize].dot(d);
                if x > bd { bd = x; best = q; moved = true; }
            }
            if !moved { break; }
        }
        best
    }

    /// Ray against the hull (no rounding): through the face BVH past FACE_BVH_MIN faces, else
    /// against every plane.
    #[inline]
    pub fn ray(&self, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> {
        if self.faces.len() > FACE_BVH_MIN { self.ray_faces(o, d, tmax, solid) } else { self.ray_planes(o, d, tmax, solid) }
    }

    /// A chosen ray method (RAY_*), for benchmarks and cross-checks; RAY_GJK ignores the rounding.
    pub fn ray_with(&self, method: u32, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> {
        match method {
            RAY_PLANES => self.ray_planes(o, d, tmax, solid),
            RAY_FACES => self.ray_faces(o, d, tmax, solid),
            RAY_GJK => {
                let c = crate::gjk::Conv { core: crate::gjk::Core::Hull(self, V3::ONE), margin: 0.0 };
                crate::gjk::ray_conv(&c, o, d, tmax, solid)
            }
            _ => self.ray(o, d, tmax, solid),
        }
    }

    /// Ray through the face BVH, nearest face first: the first face whose polygon holds the
    /// ray's crossing of its plane (within 1e-9 of the hull's size) is where the ray enters
    /// (facing it) or, from inside, leaves. t and the normal are the plane test's own (the
    /// entry face's plane gives the largest entering t).
    pub fn ray_faces(&self, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> {
        let diag = (self.bounds.max - self.bounds.min).len();
        let eps = 1e-9 * diag;
        // far enough to see the exit from inside even past tmax: the far side of the bounds
        let (_, tb) = self.bounds.grow(eps).ray(o, safe_inv(d), f64::INFINITY)?;
        let mut best: Option<(f64, u32)> = None;
        self.fbvh.ray(o, d, tb, |fi, tm| {
            let f = &self.faces[fi as usize];
            let den = f.n.dot(d);
            if den == 0.0 { return None; }
            let dist = f.n.dot(o) - f.d;
            let t = -dist / den;
            if !(t >= 0.0 && t <= tm) { return None; }
            if !self.holds(f, o + d * t, eps) { return None; }
            if best.map_or(true, |b| t < b.0 || (t == b.0 && fi < b.1)) { best = Some((t, fi)); }
            Some(t)
        });
        let (t, fi) = best?;
        let f = &self.faces[fi as usize];
        if f.n.dot(d) < 0.0 {
            if t > tmax { return None; }
            return Some(RayHit { t, n: f.n, feature: 0 });
        }
        // the first crossing leaves: the origin is inside
        if solid { return Some(RayHit { t: 0.0, n: (-d).norm_or(V3::Y), feature: 0 }); }
        if t > tmax { return None; }
        Some(RayHit { t, n: f.n, feature: 0 })
    }

    /// Is p (on face f's plane) inside its polygon, within eps of its edges?
    #[inline]
    fn holds(&self, f: &HullFace, p: V3, eps: f64) -> bool {
        let m = f.verts.len();
        let mut a = self.pts[f.verts[m - 1] as usize];
        for i in 0..m {
            let b = self.pts[f.verts[i] as usize];
            let e = b - a;
            let s = e.cross(p - a).dot(f.n);
            if s < 0.0 && s * s > eps * eps * e.len2() { return false; }
            a = b;
        }
        true
    }

    /// Ray against every face plane (Cyrus-Beck), for hulls without rounding.
    pub fn ray_planes(&self, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> {
        let mut tn = 0.0f64;
        let mut tf = tmax;
        let mut nn = V3::ZERO;
        let mut nf = V3::ZERO;
        let mut inside = true;
        for f in &self.faces {
            let dist = f.n.dot(o) - f.d;
            let den = f.n.dot(d);
            if dist > 0.0 { inside = false; }
            if den == 0.0 {
                if dist > 0.0 { return None; }
                continue;
            }
            let t = -dist / den;
            if den < 0.0 {
                if t > tn { tn = t; nn = f.n; }
            } else if t < tf { tf = t; nf = f.n; }
            if tn > tf { return None; }
        }
        if inside {
            if solid { return Some(RayHit { t: 0.0, n: (-d).norm_or(V3::Y), feature: 0 }); }
            // no exit plane before tmax: no hit (not one at tmax)
            if nf == V3::ZERO { return None; }
            return Some(RayHit { t: tf, n: nf, feature: 0 });
        }
        Some(RayHit { t: tn, n: nn, feature: 0 })
    }

    /// Volume and the principal-axis-free inertia diagonal per unit density, about the centroid
    /// in the hull's local axes (the full tensor: `inertia_tensor`).
    pub fn mass_props(&self) -> (f64, V3) {
        (self.volume, V3 { x: self.inertia[0], y: self.inertia[4], z: self.inertia[8] })
    }

    /// Inertia per unit density about the centroid, row-major 3x3.
    pub fn inertia_tensor(&self) -> [f64; 9] { self.inertia }
}

fn assign(tris: &mut [Tri], from: usize, q: u32, p: &[V3], eps: f64) {
    let x = p[q as usize];
    let (mut bf, mut bd) = (usize::MAX, eps);
    for k in from..tris.len() {
        if !tris[k].alive { continue; }
        let d = tris[k].n.dot(x) - tris[k].d;
        if d > bd { bd = d; bf = k; }
    }
    if bf != usize::MAX { tris[bf].outside.push(q); }
}

/// Volume, centroid and inertia about the centroid (unit density) by tetrahedra from the
/// vertices' mean to each face's fan.
fn mass(pts: &[V3], faces: &[HullFace]) -> (f64, V3, [f64; 9]) {
    let mut r = V3::ZERO;
    for p in pts { r += *p; }
    r = r * (1.0 / pts.len() as f64);
    let mut vol = 0.0;
    let mut cacc = V3::ZERO;
    let mut c = [0.0f64; 9];
    for f in faces {
        let a = pts[f.verts[0] as usize] - r;
        for i in 1..f.verts.len().saturating_sub(1) {
            let b = pts[f.verts[i] as usize] - r;
            let d = pts[f.verts[i + 1] as usize] - r;
            let det = a.dot(b.cross(d));
            vol += det / 6.0;
            let s = a + b + d;
            cacc += s * (det / 24.0);
            let k = det / 120.0;
            for (ri, ci) in [(0usize, 0usize), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)] {
                c[ri * 3 + ci] += k * (a[ri] * a[ci] + b[ri] * b[ci] + d[ri] * d[ci] + s[ri] * s[ci]);
            }
        }
    }
    if !(vol > 0.0) { return (0.0, r, [0.0; 9]); }
    let cc = cacc * (1.0 / vol);
    for (ri, ci) in [(0usize, 0usize), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)] {
        c[ri * 3 + ci] -= vol * cc[ri] * cc[ci];
    }
    c[3] = c[1]; c[6] = c[2]; c[7] = c[5];
    let tr = c[0] + c[4] + c[8];
    let mut i = [0.0f64; 9];
    for k in 0..9 { i[k] = -c[k]; }
    i[0] += tr; i[4] += tr; i[8] += tr;
    (vol, r + cc, i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::v3;

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn cube_with_interior_and_coplanar_points() {
        let mut r = Lcg(5);
        let h = v3(1.0, 0.5, 2.0);
        let mut pts = Vec::new();
        for i in 0..8 { pts.push(v3(if i & 1 != 0 { h.x } else { -h.x }, if i & 2 != 0 { h.y } else { -h.y }, if i & 4 != 0 { h.z } else { -h.z })); }
        for _ in 0..200 { pts.push(v3((r.f() * 2.0 - 1.0) * h.x, (r.f() * 2.0 - 1.0) * h.y, (r.f() * 2.0 - 1.0) * h.z)); }
        for _ in 0..100 {
            // on faces and edges
            let mut q = [(r.f() * 2.0 - 1.0) * h.x, (r.f() * 2.0 - 1.0) * h.y, (r.f() * 2.0 - 1.0) * h.z];
            let a = (r.f() * 3.0) as usize % 3;
            q[a] = if r.f() < 0.5 { -h[a] } else { h[a] };
            if r.f() < 0.3 { let b = (a + 1) % 3; q[b] = if r.f() < 0.5 { -h[b] } else { h[b] }; }
            pts.push(v3(q[0], q[1], q[2]));
        }
        pts.push(pts[3]); // duplicate
        let c = ConvexHull::from_points(&pts, 0.0).unwrap();
        assert_eq!(c.faces.len(), 6);
        assert_eq!(c.pts.len(), 8);
        for f in &c.faces {
            assert_eq!(f.verts.len(), 4);
            for p in &c.pts { assert!(f.n.dot(*p) - f.d <= 1e-12); }
            // CCW from outside
            let (a, b, d) = (c.pts[f.verts[0] as usize], c.pts[f.verts[1] as usize], c.pts[f.verts[2] as usize]);
            assert!((b - a).cross(d - b).dot(f.n) > 0.0);
        }
        let (v, i) = c.mass_props();
        let vw = 8.0 * h.x * h.y * h.z;
        assert!((v - vw).abs() < 1e-12 * vw);
        let iw = v3(vw / 3.0 * (h.y * h.y + h.z * h.z), vw / 3.0 * (h.x * h.x + h.z * h.z), vw / 3.0 * (h.x * h.x + h.y * h.y));
        assert!((i - iw).len() < 1e-10 * iw.len(), "{i:?} {iw:?}");
        assert!(c.centroid.len() < 1e-12);
        let t = c.inertia_tensor();
        assert!(t[1].abs() < 1e-10 && t[2].abs() < 1e-10 && t[5].abs() < 1e-10);
    }

    #[test]
    fn sphere_cloud_support_matches_brute_force() {
        let mut r = Lcg(9);
        let pts: Vec<V3> = (0..400).map(|_| v3(r.f() - 0.5, r.f() - 0.5, r.f() - 0.5).norm_or(V3::Y) * 2.0 + v3(3.0, 0.0, 0.0)).collect();
        let c = ConvexHull::from_points(&pts, 0.0).unwrap();
        assert!(c.pts.len() > 16);
        for _ in 0..500 {
            let d = v3(r.f() - 0.5, r.f() - 0.5, r.f() - 0.5);
            let s = c.support(d).dot(d);
            let b = pts.iter().map(|p| p.dot(d)).fold(f64::NEG_INFINITY, f64::max);
            assert!((s - b).abs() < 1e-12, "{s} {b}");
        }
        // every input point is inside every face
        for f in &c.faces { for p in &pts { assert!(f.n.dot(*p) - f.d <= 1e-9); } }
        let (v, _) = c.mass_props();
        let vs = 4.0 / 3.0 * core::f64::consts::PI * 8.0;
        assert!(v < vs && v > 0.85 * vs, "{v} {vs}");
        assert!((c.centroid - v3(3.0, 0.0, 0.0)).len() < 0.05);
    }

    #[test]
    fn flat_input_is_refused() {
        let pts = [v3(0.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0), v3(1.0, 0.0, 1.0)];
        assert!(ConvexHull::from_points(&pts, 0.0).is_none());
    }
}
