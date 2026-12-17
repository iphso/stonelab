//! GJK / EPA over shape cores with rounding (distance, penetration, shape casts, point projection).
//!
//! Every convex shape is a core (point, segment, box, hull, triangle) plus a margin; GJK runs on
//! the cores and the margins come off the distance at the end, so balls and capsules are exact
//! and penetrations shallower than the margins never need EPA. Pairs are solved in a's frame with
//! b placed by `Iso::inv_mul` (translation subtracted in f64 first): two bodies 950 km from the
//! origin meet with the precision of two at the origin.

use crate::hull::ConvexHull;
use crate::math::{Iso, V3};
use crate::shape::{Inst, Projection, RayHit, Shape};

/// Closest points between two shapes, world frame. `dist` is signed (negative: penetration
/// depth); `n` is the unit normal from b toward a, so pa - pb = n * dist.
#[derive(Clone, Copy, Debug)]
pub struct Closest {
    pub dist: f64,
    pub pa: V3,
    pub pb: V3,
    pub n: V3,
    /// Feature of a composite shape (triangle id) the points came from, else 0.
    pub feature: u32,
}

/// Time of impact of a sweep: at `t` (fraction of the motion, 0..tmax), points and normal (b toward a) at contact.
#[derive(Clone, Copy, Debug)]
pub struct Toi {
    pub t: f64,
    pub pa: V3,
    pub pb: V3,
    pub n: V3,
    pub feature: u32,
}

/// A convex core, in its own frame.
#[derive(Clone, Copy)]
pub enum Core<'a> {
    Point(V3),
    Segment(V3, V3),
    Box(V3),
    /// A hull at a per-axis scale (> 0): support(d) = K support(K d).
    Hull(&'a ConvexHull, V3),
    Tri([V3; 3]),
}

#[derive(Clone, Copy)]
pub struct Conv<'a> {
    pub core: Core<'a>,
    pub margin: f64,
}

#[inline(always)]
fn sgn(x: f64) -> f64 { if x < 0.0 { -1.0 } else { 1.0 } }

impl<'a> Conv<'a> {
    /// The core and margin of a convex shape at its scale; None for composites.
    pub fn of(i: impl Into<Inst<'a>>) -> Option<Conv<'a>> {
        let i = i.into();
        let k = i.k;
        Some(match i.s {
            Shape::Ball { r } => Conv { core: Core::Point(V3::ZERO), margin: r * k.x },
            Shape::Capsule { hh, r } => {
                let h = hh * k.y;
                Conv { core: Core::Segment(V3 { x: 0.0, y: -h, z: 0.0 }, V3 { x: 0.0, y: h, z: 0.0 }), margin: r * k.x }
            }
            Shape::Cuboid { h } => Conv { core: Core::Box(h.mul_elem(k)), margin: 0.0 },
            Shape::Convex(c) => Conv { core: Core::Hull(c, k), margin: c.radius * k.x },
            _ => return None,
        })
    }
    pub fn tri(t: [V3; 3]) -> Conv<'static> { Conv { core: Core::Tri(t), margin: 0.0 } }

    #[inline]
    pub fn support(&self, d: V3) -> V3 {
        match self.core {
            Core::Point(p) => p,
            Core::Segment(a, b) => if (b - a).dot(d) > 0.0 { b } else { a },
            Core::Box(h) => V3 { x: sgn(d.x) * h.x, y: sgn(d.y) * h.y, z: sgn(d.z) * h.z },
            Core::Hull(c, k) => k.mul_elem(c.support(d.mul_elem(k))),
            Core::Tri(t) => {
                let (x, y, z) = (t[0].dot(d), t[1].dot(d), t[2].dot(d));
                if x >= y && x >= z { t[0] } else if y >= z { t[1] } else { t[2] }
            }
        }
    }
    /// A point inside the core.
    pub fn center(&self) -> V3 {
        match self.core {
            Core::Point(p) => p,
            Core::Segment(a, b) => (a + b) * 0.5,
            Core::Box(_) => V3::ZERO,
            Core::Hull(c, k) => c.centroid.mul_elem(k),
            Core::Tri(t) => (t[0] + t[1] + t[2]) * (1.0 / 3.0),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Sv {
    w: V3,
    a: V3,
    b: V3,
}

/// Closest points of the cores (a frame, b placed by `t`), margins applied. None past `max_dist`.
pub(crate) struct Local {
    pub dist: f64,
    pub pa: V3,
    pub pb: V3,
    pub n: V3,
}

#[inline]
fn sup(ca: &Conv, cb: &Conv, t: &Iso, d: V3) -> Sv {
    let a = ca.support(d);
    let b = t.point(cb.support(t.inv_dir(-d)));
    Sv { w: a - b, a, b }
}

/// The closest point of a simplex to the origin, reducing the simplex to the face holding it.
/// Returns (v, weights) with the simplex rewritten in place; n = 4 left means the origin is inside.
fn reduce(s: &mut [Sv; 4], n: &mut usize, l: &mut [f64; 4]) -> V3 {
    match *n {
        1 => { l[0] = 1.0; s[0].w }
        2 => {
            let (a, b) = (s[0].w, s[1].w);
            let ab = b - a;
            let den = ab.len2();
            let t = if den > 0.0 { -a.dot(ab) / den } else { 0.0 };
            if t <= 0.0 { *n = 1; l[0] = 1.0; a } else if t >= 1.0 { s[0] = s[1]; *n = 1; l[0] = 1.0; b } else {
                l[0] = 1.0 - t; l[1] = t; a + ab * t
            }
        }
        3 => tri_reduce(s, n, l),
        _ => {
            // tetrahedron: faces whose plane separates the origin from the opposite vertex
            let w = [s[0].w, s[1].w, s[2].w, s[3].w];
            let faces = [[0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 3, 1], [1, 2, 3, 0]];
            let vol = (w[1] - w[0]).dot((w[2] - w[0]).cross(w[3] - w[0]));
            let l2 = (w[1] - w[0]).len2() + (w[2] - w[0]).len2() + (w[3] - w[0]).len2();
            // l2^1.5 as l2 * sqrt(l2): sqrt is correctly rounded everywhere, powf is the platform's libm
            let flat = vol.abs() <= 1e-14 * (l2 * l2.sqrt()).max(1e-300);
            let mut best: Option<([Sv; 4], usize, [f64; 4], V3)> = None;
            for f in faces {
                let (a, b, c, d) = (w[f[0]], w[f[1]], w[f[2]], w[f[3]]);
                let nn = (b - a).cross(c - a);
                let so = -a.dot(nn);
                let sd = (d - a).dot(nn);
                if !(flat || so * sd < 0.0 || sd == 0.0) { continue; }
                let mut ts = [s[f[0]], s[f[1]], s[f[2]], Sv::default()];
                let mut tn = 3;
                let mut tl = [0.0; 4];
                let v = tri_reduce(&mut ts, &mut tn, &mut tl);
                if best.as_ref().map_or(true, |b| v.len2() < b.3.len2()) { best = Some((ts, tn, tl, v)); }
            }
            match best {
                Some((ts, tn, tl, v)) => { *s = ts; *n = tn; *l = tl; v }
                None => { *n = 4; V3::ZERO }
            }
        }
    }
}

/// Triangle case (Ericson's regions with the origin as the query point).
fn tri_reduce(s: &mut [Sv; 4], n: &mut usize, l: &mut [f64; 4]) -> V3 {
    let (a, b, c) = (s[0].w, s[1].w, s[2].w);
    let ab = b - a;
    let ac = c - a;
    let ap = -a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { *n = 1; l[0] = 1.0; return a; }
    let bp = -b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { s[0] = s[1]; *n = 1; l[0] = 1.0; return b; }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        *n = 2; l[0] = 1.0 - v; l[1] = v;
        return a + ab * v;
    }
    let cp = -c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { s[0] = s[2]; *n = 1; l[0] = 1.0; return c; }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        s[1] = s[2]; *n = 2; l[0] = 1.0 - w; l[1] = w;
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        s[0] = s[1]; s[1] = s[2]; *n = 2; l[0] = 1.0 - w; l[1] = w;
        return b + (c - b) * w;
    }
    let den = va + vb + vc;
    if !(den != 0.0) { *n = 1; l[0] = 1.0; return a; }
    let inv = 1.0 / den;
    let (v, w) = (vb * inv, vc * inv);
    *n = 3; l[0] = 1.0 - v - w; l[1] = v; l[2] = w;
    a + ab * v + ac * w
}

enum Gjk {
    Far,
    Sep { d: f64, pa: V3, pb: V3 },
    Overlap { s: [Sv; 4], n: usize, prev: V3 },
}

fn gjk(ca: &Conv, cb: &Conv, t: &Iso, max_core: f64) -> Gjk {
    let mut s = [Sv::default(); 4];
    let mut l = [0.0f64; 4];
    let d0 = t.point(cb.center()) - ca.center();
    let d0 = if d0.len2() > 0.0 { -d0 } else { V3::X };
    s[0] = sup(ca, cb, t, d0);
    let mut n = 1;
    l[0] = 1.0;
    let mut v = s[0].w;
    let mut prev = v;
    let scale = 1.0 + v.len2();
    for _ in 0..64 {
        let vv = v.len2();
        if vv <= 1e-28 * scale { return Gjk::Overlap { s, n, prev }; }
        let w = sup(ca, cb, t, -v);
        let vw = v.dot(w.w);
        if vw > 0.0 && max_core.is_finite() && vw * vw > max_core * max_core * vv { return Gjk::Far; }
        if vv - vw <= 1e-12 * vv { break; }
        if (0..n).any(|k| s[k].w == w.w) { break; }
        let (bs, bn, bl) = (s, n, l);
        s[n] = w;
        n += 1;
        prev = v;
        let nv = reduce(&mut s, &mut n, &mut l);
        if n == 4 { return Gjk::Overlap { s, n, prev }; }
        if nv.len2() >= vv {
            s = bs; n = bn; l = bl;
            break;
        }
        v = nv;
    }
    let (mut pa, mut pb) = (V3::ZERO, V3::ZERO);
    for k in 0..n { pa += s[k].a * l[k]; pb += s[k].b * l[k]; }
    let d = v.len();
    if !(d > 1e-14 * scale.sqrt()) { return Gjk::Overlap { s, n, prev }; }
    Gjk::Sep { d, pa, pb }
}

/// Expanding polytope from GJK's enclosing tetrahedron: penetration depth, outward normal of the
/// Minkowski difference at the origin's exit (a frame), witnesses.
fn epa(ca: &Conv, cb: &Conv, t: &Iso, s: &[Sv; 4]) -> Option<(f64, V3, V3, V3)> {
    struct F { i: [u32; 3], n: V3, d: f64, alive: bool }
    let mut vs: Vec<Sv> = s.to_vec();
    let mut fs: Vec<F> = Vec::new();
    let cen = (s[0].w + s[1].w + s[2].w + s[3].w) * 0.25;
    let mk = |vs: &[Sv], i: [u32; 3]| -> Option<F> {
        let (a, b, c) = (vs[i[0] as usize].w, vs[i[1] as usize].w, vs[i[2] as usize].w);
        let n = (b - a).cross(c - a).try_norm(1e-300)?;
        Some(F { i, n, d: n.dot(a), alive: true })
    };
    for f in [[0u32, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]] {
        let mut f = mk(&vs, f)?;
        if f.n.dot(cen) > f.d { f = mk(&vs, [f.i[0], f.i[2], f.i[1]])?; }
        fs.push(f);
    }
    let mut best = 0usize;
    for _ in 0..96 {
        best = usize::MAX;
        let mut bd = f64::INFINITY;
        for (k, f) in fs.iter().enumerate() { if f.alive && f.d < bd { bd = f.d; best = k; } }
        if best == usize::MAX { return None; }
        let (n, d) = (fs[best].n, fs[best].d);
        let w = sup(ca, cb, t, n);
        if w.w.dot(n) - d <= 1e-10 * (1.0 + d.abs()) { break; }
        let ni = vs.len() as u32;
        vs.push(w);
        let vis: Vec<usize> = (0..fs.len()).filter(|&k| fs[k].alive && fs[k].n.dot(w.w) - fs[k].d > 1e-12 * (1.0 + d.abs())).collect();
        if vis.is_empty() { break; }
        let mut hz: Vec<(u32, u32)> = Vec::new();
        for &k in &vis {
            for e in 0..3 {
                let (a, b) = (fs[k].i[e], fs[k].i[(e + 1) % 3]);
                let twin = vis.iter().any(|&j| (0..3).any(|q| fs[j].i[q] == b && fs[j].i[(q + 1) % 3] == a));
                if !twin { hz.push((a, b)); }
            }
        }
        for &k in &vis { fs[k].alive = false; }
        for (a, b) in hz {
            if let Some(f) = mk(&vs, [a, b, ni]) { fs.push(f); }
        }
        if fs.len() > 512 { break; }
    }
    if best == usize::MAX { return None; }
    let f = &fs[best];
    let (a, b, c) = (vs[f.i[0] as usize], vs[f.i[1] as usize], vs[f.i[2] as usize]);
    let p = f.n * f.d;
    let (u, v, w) = bary(p, a.w, b.w, c.w);
    Some((f.d, f.n, a.a * u + b.a * v + c.a * w, a.b * u + b.b * v + c.b * w))
}

/// Grow a simplex GJK stopped on (the origin on a vertex, edge or triangle of it) into a
/// tetrahedron of Minkowski points, for EPA; None when the difference is flat (point, segment
/// or triangle cores), where the cores' penetration is 0.
fn blowup(ca: &Conv, cb: &Conv, t: &Iso, s: &[Sv; 4], n: usize) -> Option<[Sv; 4]> {
    let mut o = *s;
    let mut n = n.max(1);
    let scale = (0..n).map(|k| s[k].w.len2()).fold(0.0, f64::max).sqrt() + 1e-300;
    if n == 1 {
        let mut best = (0.0, Sv::default());
        for d in [V3::X, -V3::X, V3::Y, -V3::Y, V3::Z, -V3::Z] {
            let w = sup(ca, cb, t, d);
            let l = (w.w - o[0].w).len2();
            if l > best.0 { best = (l, w); }
        }
        if !(best.0 > 0.0) { return None; }
        o[1] = best.1;
        n = 2;
    }
    if n == 2 {
        let d = (o[1].w - o[0].w).norm_or(V3::X);
        let (e1, e2) = d.basis();
        let mut best = (0.0, Sv::default());
        for e in [e1, -e1, e2, -e2] {
            let w = sup(ca, cb, t, e);
            let l = d.cross(w.w - o[0].w).len2();
            if l > best.0 { best = (l, w); }
        }
        if !(best.0.sqrt() > 1e-12 * scale.max(best.0.sqrt())) { return None; }
        o[2] = best.1;
        n = 3;
    }
    let _ = n;
    let nr = (o[1].w - o[0].w).cross(o[2].w - o[0].w).try_norm(1e-300)?;
    let (wp, wm) = (sup(ca, cb, t, nr), sup(ca, cb, t, -nr));
    let (hp, hm) = ((wp.w - o[0].w).dot(nr), -(wm.w - o[0].w).dot(nr));
    let (w, h) = if hp >= hm { (wp, hp) } else { (wm, hm) };
    let ext = (o[1].w - o[0].w).len() + (o[2].w - o[0].w).len() + h.abs();
    if !(h > 1e-10 * ext) { return None; }
    o[3] = w;
    Some(o)
}

/// Barycentric coordinates of p (in the plane) in triangle abc.
pub(crate) fn bary(p: V3, a: V3, b: V3, c: V3) -> (f64, f64, f64) {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let (d00, d01, d11, d20, d21) = (v0.dot(v0), v0.dot(v1), v1.dot(v1), v2.dot(v0), v2.dot(v1));
    let den = d00 * d11 - d01 * d01;
    if !(den.abs() > 0.0) { return (1.0, 0.0, 0.0); }
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    (1.0 - v - w, v, w)
}

/// Closest points of two convex shapes, a frame (b placed by `t`), margins applied.
pub(crate) fn pair(ca: &Conv, cb: &Conv, t: &Iso, max_dist: f64) -> Option<Local> {
    let m = ca.margin + cb.margin;
    let (core_d, pa, pb, n) = match gjk(ca, cb, t, max_dist + m) {
        Gjk::Far => return None,
        Gjk::Sep { d, pa, pb } => (d, pa, pb, (pa - pb) * (1.0 / d)),
        Gjk::Overlap { s, n, prev } => {
            let e = if n == 4 { epa(ca, cb, t, &s) } else { blowup(ca, cb, t, &s, n).and_then(|s4| epa(ca, cb, t, &s4)) };
            match e {
                Some((depth, mo, pa, pb)) => (-depth, pa, pb, -mo),
                None => {
                    // touching cores, or flat ones (points, segments, triangles): depth 0, normal from
                    // the last separating direction, else the centres
                    let mut l = [0.0; 4];
                    let mut ss = s;
                    let mut nn = n.min(3);
                    let _ = reduce(&mut ss, &mut nn, &mut l);
                    let (mut pa, mut pb) = (V3::ZERO, V3::ZERO);
                    let lsum: f64 = l[..nn].iter().sum();
                    if lsum > 0.0 { for k in 0..nn { pa += ss[k].a * (l[k] / lsum); pb += ss[k].b * (l[k] / lsum); } } else { pa = s[0].a; pb = s[0].b; }
                    let dir = prev.try_norm(1e-300)
                        .or_else(|| (ca.center() - t.point(cb.center())).try_norm(1e-300))
                        .unwrap_or(V3::Y);
                    (0.0, pa, pb, dir)
                }
            }
        }
    };
    let dist = core_d - m;
    if dist > max_dist { return None; }
    Some(Local { dist, pa: pa - n * ca.margin, pb: pb + n * cb.margin, n })
}

fn to_world(l: Local, f: &Iso, feature: u32) -> Closest {
    Closest { dist: l.dist, pa: f.point(l.pa), pb: f.point(l.pb), n: f.dir(l.n), feature }
}

fn flip(c: Closest) -> Closest { Closest { dist: c.dist, pa: c.pb, pb: c.pa, n: -c.n, feature: c.feature } }

/// Every triangle of a composite shape under a local box (both in the scaled frame).
pub(crate) fn for_tris<'a>(s: impl Into<Inst<'a>>, b: &crate::math::Aabb, mut f: impl FnMut(u32, &[V3; 3]) -> bool) -> bool {
    let i = s.into();
    let k = i.k;
    // (x / 1 and x * 1 are exact: scale 1 is the unscaled path bit for bit, one copy of the code)
    let bl = b.unscaled(k);
    let mut g = |id: u32, t: &[V3; 3]| f(id, &[t[0].mul_elem(k), t[1].mul_elem(k), t[2].mul_elem(k)]);
    match i.s {
        Shape::HeightField(h) => h.for_tris(&bl, &mut g),
        Shape::TriMesh(m) => m.for_tris(&bl, &mut g),
        _ => true,
    }
}

/// Closest points of a and b if they are within `max_dist` (penetrating pairs always).
/// Either shape may be composite (height field / trimesh) if the other is convex.
pub fn closest<'a, 'b>(sa: impl Into<Inst<'a>>, ia: &Iso, sb: impl Into<Inst<'b>>, ib: &Iso, max_dist: f64) -> Option<Closest> {
    let (sa, sb) = (sa.into(), sb.into());
    match (Conv::of(sa), Conv::of(sb)) {
        (Some(ca), Some(cb)) => pair(&ca, &cb, &ia.inv_mul(ib), max_dist).map(|l| to_world(l, ia, 0)),
        (Some(ca), None) => {
            let rel = ib.inv_mul(ia);
            let tri_in_a = rel.inverse();
            let bx = sa.aabb(&rel).grow(max_dist.max(0.0));
            let mut best: Option<(Local, u32)> = None;
            for_tris(sb, &bx, |id, t| {
                let lim = best.as_ref().map_or(max_dist, |b| b.0.dist.min(max_dist));
                if let Some(l) = pair(&ca, &Conv::tri(*t), &tri_in_a, lim) {
                    if best.as_ref().map_or(true, |b| l.dist < b.0.dist) { best = Some((l, id)); }
                }
                true
            });
            best.map(|(l, id)| to_world(l, ia, id))
        }
        (None, Some(_)) => closest(sb, ib, sa, ia, max_dist).map(flip),
        _ => None,
    }
}

/// Do a and b overlap?
pub fn intersects<'a, 'b>(sa: impl Into<Inst<'a>>, ia: &Iso, sb: impl Into<Inst<'b>>, ib: &Iso) -> bool {
    closest(sa, ia, sb, ib, 0.0).map_or(false, |c| c.dist <= 0.0)
}

/// Conservative advancement of a (at ta, moving va) against b (at tb, moving vb), all in one
/// frame C. For translating convex shapes the distance is convex in t, so Newton steps from the
/// left never pass the root. Returns t and the contact in a's frame at t.
fn cast_local(ca: &Conv, ta: &Iso, va: V3, cb: &Conv, tb: &Iso, vb: V3, tmax: f64, target: f64) -> Option<(f64, Local)> {
    let rel = ta.inv_mul(tb);
    let vr = ta.inv_dir(vb - va);
    let mut t = 0.0;
    for _ in 0..100 {
        let cur = Iso { p: rel.p + vr * t, q: rel.q };
        let c = pair(ca, cb, &cur, f64::INFINITY)?;
        let gap = c.dist - target;
        let closing = vr.dot(c.n);
        if gap <= 1e-9 {
            // already within target at the start: a hit only if the motion approaches; resting
            // contact slid along (or pulled away from) never comes closer for a convex pair
            if t == 0.0 && !(closing > 1e-12 * vr.len()) { return None; }
            return Some((t, c));
        }
        if !(closing > 1e-300) { return None; }
        let dt = gap / closing;
        t += dt;
        if t > tmax { return None; }
        if dt <= 1e-14 * (1.0 + t) {
            let cur = Iso { p: rel.p + vr * t, q: rel.q };
            return pair(ca, cb, &cur, f64::INFINITY).map(|c| (t, c));
        }
    }
    None
}

/// Sweep a by `va` and b by `vb` (world displacements over t in [0, 1]) up to `tmax`: the first t
/// at which they come within `target` (>= 0) of each other. A pair already within `target` at
/// t = 0 counts only if the motion approaches ((vb - va) . n > 0, n from b toward a); otherwise it
/// is skipped -- per triangle for composites, so a capsule resting on ground triangles and walking
/// into a wall gets the wall's time of impact, not t = 0 from the floor. Triangles whose plane the
/// motion does not approach are skipped too (no catching on the edges of coplanar ground).
pub fn cast<'a, 'b>(sa: impl Into<Inst<'a>>, ia: &Iso, va: V3, sb: impl Into<Inst<'b>>, ib: &Iso, vb: V3, tmax: f64, target: f64) -> Option<Toi> {
    let (sa, sb) = (sa.into(), sb.into());
    match (Conv::of(sa), Conv::of(sb)) {
        (Some(ca), Some(cb)) => {
            let (t, l) = cast_local(&ca, ia, va, &cb, ib, vb, tmax, target)?;
            let f = Iso { p: ia.p + va * t, q: ia.q };
            let w = to_world(l, &f, 0);
            Some(Toi { t, pa: w.pa, pb: w.pb, n: w.n, feature: 0 })
        }
        (Some(ca), None) => {
            // in b's frame, b still
            let ta = ib.inv_mul(ia);
            let v = ib.inv_dir(va - vb);
            let a0 = sa.aabb(&ta);
            let a1 = sa.aabb(&Iso { p: ta.p + v * tmax, q: ta.q });
            let bx = a0.union(a1).grow(target.max(0.0));
            let mut best: Option<(f64, Local, u32)> = None;
            let ac = ta.point(ca.center());
            for_tris(sb, &bx, |id, tr| {
                // only triangles whose plane the motion approaches: sliding along coplanar ground
                // never catches the next triangle's edge
                let nf = (tr[1] - tr[0]).cross(tr[2] - tr[0]);
                let side = (ac - tr[0]).dot(nf);
                if !(v.dot(nf) * side < 0.0) { return true; }
                let lim = best.as_ref().map_or(tmax, |b| b.0);
                if let Some((t, l)) = cast_local(&ca, &ta, v, &Conv::tri(*tr), &Iso::IDENTITY, V3::ZERO, lim, target) {
                    if best.as_ref().map_or(true, |b| t < b.0) { best = Some((t, l, id)); }
                }
                true
            });
            let (t, l, id) = best?;
            // a's frame at t, in world: b's frame moved by vb t, then a's local pose at t
            let fb = Iso { p: ib.p + vb * t, q: ib.q };
            let fa = fb.mul(&Iso { p: ta.p + v * t, q: ta.q });
            let w = to_world(l, &fa, id);
            Some(Toi { t, pa: w.pa, pb: w.pb, n: w.n, feature: id })
        }
        (None, Some(_)) => {
            let c = cast(sb, ib, vb, sa, ia, va, tmax, target)?;
            Some(Toi { t: c.t, pa: c.pb, pb: c.pa, n: -c.n, feature: c.feature })
        }
        _ => None,
    }
}

/// Ray against a convex shape (local frame) by conservative advancement of a point.
pub fn ray_convex<'a>(s: impl Into<Inst<'a>>, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> {
    ray_conv(&Conv::of(s)?, o, d, tmax, solid)
}

/// Ray against a convex core (local frame): GJK distance from the ray's point, advanced by it
/// (conservative advancement), each step one GJK run on the support function.
pub fn ray_conv(cs: &Conv, o: V3, d: V3, tmax: f64, solid: bool) -> Option<RayHit> {
    let cs = *cs;
    let pt = Conv { core: Core::Point(V3::ZERO), margin: 0.0 };
    let start = pair(&pt, &cs, &Iso::at(o).inv_mul(&Iso::IDENTITY), f64::INFINITY)?;
    if start.dist <= 0.0 {
        if solid { return Some(RayHit { t: 0.0, n: start.n, feature: 0 }); }
        let o2 = o + d * tmax;
        let (t2, l) = cast_local(&pt, &Iso::at(o2), -d, &cs, &Iso::IDENTITY, V3::ZERO, tmax, 0.0)?;
        if t2 <= 0.0 { return None; }
        return Some(RayHit { t: tmax - t2, n: l.n, feature: 0 });
    }
    let (t, l) = cast_local(&pt, &Iso::at(o), d, &cs, &Iso::IDENTITY, V3::ZERO, tmax, 0.0)?;
    Some(RayHit { t, n: l.n, feature: 0 })
}

/// Closest point of a convex shape to local p.
pub fn project_convex<'a>(s: impl Into<Inst<'a>>, p: V3) -> Projection {
    let Some(cs) = Conv::of(s) else { return Projection { point: p, inside: false, feature: 0 } };
    let pt = Conv { core: Core::Point(V3::ZERO), margin: 0.0 };
    match pair(&pt, &cs, &Iso::at(p).inv_mul(&Iso::IDENTITY), f64::INFINITY) {
        Some(l) => Projection { point: l.pb + p, inside: l.dist <= 0.0, feature: 0 },
        None => Projection { point: p, inside: false, feature: 0 },
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::math::{v3, Quat};
    use crate::shape::{HeightField, TriMesh};

    pub(crate) struct Lcg(pub u64);
    impl Lcg {
        pub fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        pub fn s(&mut self) -> f64 { self.f() * 2.0 - 1.0 }
        pub fn quat(&mut self) -> Quat { Quat { x: self.s(), y: self.s(), z: self.s(), w: self.s() }.normalized() }
    }

    fn random_shape(r: &mut Lcg) -> Shape {
        match (r.f() * 4.0) as u32 {
            0 => Shape::Ball { r: 0.2 + r.f() },
            1 => Shape::Cuboid { h: v3(0.2 + r.f(), 0.2 + r.f(), 0.2 + r.f()) },
            2 => Shape::Capsule { hh: 0.1 + r.f(), r: 0.1 + 0.5 * r.f() },
            _ => {
                let pts: Vec<V3> = (0..20).map(|_| v3(r.s(), r.s() * 0.6, r.s() * 0.8)).collect();
                Shape::Convex(Box::new(ConvexHull::from_points(&pts, if r.f() < 0.5 { 0.0 } else { 0.1 }).unwrap()))
            }
        }
    }

    /// The core's vertices, edges and triangles in world space (exact polytope distance reference).
    fn feats(s: &Shape, iso: &Iso) -> (Vec<V3>, Vec<[V3; 2]>, Vec<[V3; 3]>, f64) {
        let c = Conv::of(s).unwrap();
        let hull = |h: &ConvexHull| {
            let v: Vec<V3> = h.pts.iter().map(|p| iso.point(*p)).collect();
            let mut e = Vec::new();
            let mut t = Vec::new();
            for f in &h.faces {
                let m = f.verts.len();
                for i in 0..m { e.push([v[f.verts[i] as usize], v[f.verts[(i + 1) % m] as usize]]); }
                for i in 1..m - 1 { t.push([v[f.verts[0] as usize], v[f.verts[i] as usize], v[f.verts[i + 1] as usize]]); }
            }
            (v, e, t)
        };
        let (v, e, t) = match c.core {
            Core::Point(p) => (vec![iso.point(p)], vec![], vec![]),
            Core::Segment(a, b) => (vec![iso.point(a), iso.point(b)], vec![[iso.point(a), iso.point(b)]], vec![]),
            Core::Box(h) => {
                let pts: Vec<V3> = (0..8).map(|i| v3(if i & 1 != 0 { h.x } else { -h.x }, if i & 2 != 0 { h.y } else { -h.y }, if i & 4 != 0 { h.z } else { -h.z })).collect();
                hull(&ConvexHull::from_points(&pts, 0.0).unwrap())
            }
            Core::Hull(h, _) => hull(h),
            Core::Tri(_) => unreachable!(),
        };
        (v, e, t, c.margin)
    }

    fn brute(sa: &Shape, ia: &Iso, sb: &Shape, ib: &Iso) -> f64 {
        let (va, ea, ta, ma) = feats(sa, ia);
        let (vb, eb, tb, mb) = feats(sb, ib);
        let mut d = f64::INFINITY;
        for p in &va { for q in &vb { d = d.min((*p - *q).len()); } }
        for p in &va { for t in &tb { d = d.min((crate::tri::closest_point(*p, t[0], t[1], t[2]).0 - *p).len()); } }
        for p in &vb { for t in &ta { d = d.min((crate::tri::closest_point(*p, t[0], t[1], t[2]).0 - *p).len()); } }
        for p in &va { for e in &eb { d = d.min(crate::tri::closest_segments(*p, *p, e[0], e[1]).4.sqrt()); } }
        for p in &vb { for e in &ea { d = d.min(crate::tri::closest_segments(*p, *p, e[0], e[1]).4.sqrt()); } }
        for e in &ea { for f in &eb { d = d.min(crate::tri::closest_segments(e[0], e[1], f[0], f[1]).4.sqrt()); } }
        d - ma - mb
    }

    #[test]
    fn distance_matches_sampling() {
        let mut r = Lcg(1);
        for &far in &[0.0, 950_000.0] {
            for _ in 0..60 {
                let (sa, sb) = (random_shape(&mut r), random_shape(&mut r));
                let base = v3(far, 30.0, -far);
                let ia = Iso::new(base + v3(r.s(), r.s(), r.s()) * 0.5, r.quat());
                let ib = Iso::new(base + v3(2.5 + r.f(), r.s(), r.s()), r.quat());
                let c = closest(&sa, &ia, &sb, &ib, f64::INFINITY).unwrap();
                if c.dist <= 0.0 { continue; }
                let s = brute(&sa, &ia, &sb, &ib);
                if s <= 0.0 { continue; }
                assert!((c.dist - s).abs() < 1e-9, "gjk {} brute {}", c.dist, s);
                assert!(((c.pa - c.pb) - c.n * c.dist).len() < 1e-6, "witness");
                assert!((c.n.len() - 1.0).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn epa_depths() {
        // box over box, offset down by 0.1
        let b = Shape::Cuboid { h: v3(1.0, 1.0, 1.0) };
        let far = v3(950_000.0, 0.0, 0.0);
        let c = closest(&b, &Iso::at(far + v3(0.3, 1.9, 0.2)), &b, &Iso::at(far), 1.0).unwrap();
        assert!((c.dist + 0.1).abs() < 1e-9, "{c:?}");
        assert!((c.n - V3::Y).len() < 1e-9);
        // sphere inside a box, 0.3 below the top face
        let s = Shape::Ball { r: 0.5 };
        let c = closest(&s, &Iso::at(v3(0.1, 0.7, 0.0)), &b, &Iso::IDENTITY, 1.0).unwrap();
        assert!((c.dist + 0.8).abs() < 1e-9, "{c:?}");
        assert!((c.n - V3::Y).len() < 1e-9);
        // sphere centre deep inside: depth from EPA on point vs box
        let c = closest(&s, &Iso::at(v3(0.0, 0.0, 0.8)), &b, &Iso::IDENTITY, 1.0).unwrap();
        assert!((c.dist + 0.7).abs() < 1e-9 && (c.n - V3::Z).len() < 1e-9, "{c:?}");
        // ball-ball concentric: depth = sum of radii
        let c = closest(&s, &Iso::IDENTITY, &s, &Iso::IDENTITY, 1.0).unwrap();
        assert!((c.dist + 1.0).abs() < 1e-12);
    }

    #[test]
    fn cast_matches_bisection() {
        let mut r = Lcg(4);
        for _ in 0..80 {
            let (sa, sb) = (random_shape(&mut r), random_shape(&mut r));
            let ia = Iso::new(v3(r.s(), r.s(), r.s()), r.quat());
            let ib = Iso::new(v3(6.0, r.s(), r.s()), r.quat());
            let va = v3(8.0, r.s(), r.s());
            let vb = v3(r.s(), r.s(), r.s());
            let target = if r.f() < 0.5 { 0.0 } else { 0.05 };
            let toi = cast(&sa, &ia, va, &sb, &ib, vb, 1.0, target);
            let at = |t: f64| closest(&sa, &Iso { p: ia.p + va * t, ..ia }, &sb, &Iso { p: ib.p + vb * t, ..ib }, f64::INFINITY).unwrap().dist - target;
            // reference: first sign change on a fine grid, then bisection
            let mut want = None;
            let steps = 2000;
            for k in 1..=steps {
                let (t0, t1) = ((k - 1) as f64 / steps as f64, k as f64 / steps as f64);
                if at(t1) <= 0.0 {
                    let (mut lo, mut hi) = (t0, t1);
                    for _ in 0..60 { let m = 0.5 * (lo + hi); if at(m) <= 0.0 { hi = m } else { lo = m } }
                    want = Some(hi);
                    break;
                }
            }
            match (toi, want) {
                (Some(a), Some(b)) => assert!((a.t - b).abs() < 1e-6, "{} {}", a.t, b),
                (None, None) => {}
                (a, b) => panic!("{:?} {:?}", a.map(|x| x.t), b),
            }
        }
    }

    #[test]
    fn cast_ignores_resting_contact_unless_approaching() {
        let cap = Shape::Capsule { hh: 0.5, r: 0.3 };
        let g = Shape::Cuboid { h: v3(5.0, 1.0, 5.0) };
        let ia = Iso::at(v3(0.0, 1.0 + 0.8 + 0.005, 0.0));
        assert!(cast(&cap, &ia, v3(2.0, 0.0, 0.0), &g, &Iso::IDENTITY, V3::ZERO, 1.0, 0.01).is_none());
        assert!(cast(&cap, &ia, v3(0.0, 0.5, 0.0), &g, &Iso::IDENTITY, V3::ZERO, 1.0, 0.01).is_none());
        let t = cast(&cap, &ia, v3(0.0, -1.0, 0.0), &g, &Iso::IDENTITY, V3::ZERO, 1.0, 0.01).unwrap();
        assert_eq!(t.t, 0.0);
        // floor: a height field; wall: a mesh at x = 3; and both in one mesh
        let hf = Shape::HeightField(Box::new(HeightField::new(11, 11, 1.0, 1.0, vec![0.0; 121])));
        let wall_v = vec![v3(3.0, 0.0, -5.0), v3(3.0, 0.0, 5.0), v3(3.0, 3.0, 5.0), v3(3.0, 3.0, -5.0)];
        let wall = Shape::TriMesh(Box::new(TriMesh::new(wall_v.clone(), vec![[0, 1, 2], [0, 2, 3]])));
        let mut both_v = wall_v.clone();
        both_v.extend([v3(-5.0, 0.0, -5.0), v3(5.0, 0.0, -5.0), v3(5.0, 0.0, 5.0), v3(-5.0, 0.0, 5.0)]);
        let both = Shape::TriMesh(Box::new(TriMesh::new(both_v, vec![[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]])));
        let hf_pose = Iso::at(v3(-5.0, 0.0, -5.0));
        let ia = Iso::at(v3(0.0, 0.8 + 0.005, 0.0));
        let mv = v3(5.0, 0.0, 0.0);
        assert!(cast(&cap, &ia, mv, &hf, &hf_pose, V3::ZERO, 1.0, 0.01).is_none());
        let want = (3.0 - 0.3 - 0.01) / 5.0;
        let t = cast(&cap, &ia, mv, &wall, &Iso::IDENTITY, V3::ZERO, 1.0, 0.01).unwrap();
        assert!((t.t - want).abs() < 1e-9, "{t:?}");
        let t = cast(&cap, &ia, mv, &both, &Iso::IDENTITY, V3::ZERO, 1.0, 0.01).unwrap();
        assert!((t.t - want).abs() < 1e-9 && (t.n + V3::X).len() < 1e-9, "{t:?}");
        // composite first: same t, roles swapped
        let t = cast(&both, &Iso::IDENTITY, V3::ZERO, &cap, &ia, mv, 1.0, 0.01).unwrap();
        assert!((t.t - want).abs() < 1e-9 && (t.n - V3::X).len() < 1e-9, "{t:?}");
    }

    #[test]
    fn rays_and_projection_on_hulls() {
        let pts: Vec<V3> = (0..8).map(|i| v3(if i & 1 != 0 { 1.0 } else { -1.0 }, if i & 2 != 0 { 0.5 } else { -0.5 }, if i & 4 != 0 { 2.0 } else { -2.0 })).collect();
        let h = Shape::Convex(Box::new(ConvexHull::from_points(&pts, 0.0).unwrap()));
        let rh = Shape::Convex(Box::new(ConvexHull::from_points(&pts, 0.25).unwrap()));
        let hit = ray_convex(&h, v3(-5.0, 0.1, 0.3), v3(1.0, 0.0, 0.0), 100.0, true).unwrap();
        assert!((hit.t - 4.0).abs() < 1e-8 && (hit.n + V3::X).len() < 1e-8);
        let hit = ray_convex(&rh, v3(-5.0, 0.1, 0.3), v3(1.0, 0.0, 0.0), 100.0, true).unwrap();
        assert!((hit.t - 3.75).abs() < 1e-8);
        let hit = ray_convex(&h, v3(0.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), 100.0, false).unwrap();
        assert!((hit.t - 0.5).abs() < 1e-8 && (hit.n - V3::Y).len() < 1e-8, "{hit:?}");
        let p = project_convex(&h, v3(3.0, 0.2, 0.0));
        assert!((p.point - v3(1.0, 0.2, 0.0)).len() < 1e-9 && !p.inside);
        let p = project_convex(&h, v3(0.9, 0.0, 0.0));
        assert!((p.point - v3(1.0, 0.0, 0.0)).len() < 1e-9 && p.inside);
    }

    #[test]
    fn composites() {
        let hf = Shape::HeightField(Box::new(HeightField::new(11, 11, 1.0, 1.0, vec![0.0; 121])));
        let b = Shape::Ball { r: 0.5 };
        let c = closest(&b, &Iso::at(v3(3.3, 0.4, 4.6)), &hf, &Iso::IDENTITY, 1.0).unwrap();
        assert!((c.dist + 0.1).abs() < 1e-12 && (c.n - V3::Y).len() < 1e-12);
        let c = closest(&hf, &Iso::IDENTITY, &b, &Iso::at(v3(3.3, 0.4, 4.6)), 1.0).unwrap();
        assert!((c.dist + 0.1).abs() < 1e-12 && (c.n + V3::Y).len() < 1e-12);
        let mesh = Shape::TriMesh(Box::new(TriMesh::new(
            vec![v3(-5.0, 0.0, -5.0), v3(5.0, 0.0, -5.0), v3(5.0, 0.0, 5.0), v3(-5.0, 0.0, 5.0)],
            vec![[0, 2, 1], [0, 3, 2]],
        )));
        let t = cast(&b, &Iso::at(v3(0.3, 3.0, 0.2)), v3(0.0, -10.0, 0.0), &mesh, &Iso::at(v3(0.0, 1.0, 0.0)), V3::ZERO, 1.0, 0.0).unwrap();
        assert!((t.t - 0.15).abs() < 1e-9, "{t:?}");
        assert!((t.n - V3::Y).len() < 1e-9);
    }
}
