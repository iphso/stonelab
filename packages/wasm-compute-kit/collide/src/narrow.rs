//! Contact manifolds: up to four points per convex pair (per triangle against composites).
//!
//! One path for most pairs: GJK/EPA gives the normal, each shape offers the feature it presents
//! along it (a face polygon, an edge, or a vertex), and a face clips the other feature
//! (Sutherland-Hodgman) into points. Box-box gets the normal from SAT over the 15 axes instead
//! (with a preference for faces, so stacks keep their face contacts), then the same clipping.
//! Ball pairs are a single point. Margins (ball and capsule radii) come off at the end.
//!
//! Feature ids come from what generated each point -- the reference and incident faces, the
//! incident vertex or the clip plane -- so they stay the same while the same features touch.
//! Known follow-up: internal-edge ("ghost") contacts on meshes and height fields, where a convex
//! sliding across a shared triangle edge can pick up an edge normal.

use crate::gjk::{self, pair, Conv, Core};
use crate::math::{Iso, V3};
use crate::shape::Inst;

/// One contact point, world frame. `n` is the unit normal from b toward a; `dist` is signed
/// (negative: penetration), pa - pb = n * dist. `feature` is stable while the same features
/// touch (warm starting keys on it).
#[derive(Clone, Copy, Debug, Default)]
pub struct ContactPoint {
    pub pa: V3,
    pub pb: V3,
    pub n: V3,
    pub dist: f64,
    pub feature: u32,
}

/// A feature presents as a face when its normal is within ~10 degrees of the contact normal,
/// as an edge when the edge is within ~10 degrees of perpendicular to it.
const FACE_COS: f64 = 0.985;
const EDGE_SIN: f64 = 0.17;
const MAXP: usize = 64;

#[derive(Clone, Copy)]
struct Poly {
    p: [V3; MAXP],
    id: [u32; MAXP],
    n: usize,
}
impl Poly {
    fn new() -> Poly { Poly { p: [V3::ZERO; MAXP], id: [0; MAXP], n: 0 } }
    #[inline]
    fn push(&mut self, p: V3, id: u32) { if self.n < MAXP { self.p[self.n] = p; self.id[self.n] = id; self.n += 1; } }
}

enum Feat {
    V,
    E([V3; 2], [u32; 2]),
    /// Polygon (CCW about its outward normal), normal, face id.
    F(Poly, V3, u32),
}

/// A contact in a's frame; `local` is the 4-bit id kept per triangle against composites.
#[derive(Clone, Copy, Default)]
struct Lc {
    pa: V3,
    pb: V3,
    n: V3,
    dist: f64,
    feature: u32,
    local: u32,
}

struct Buf {
    c: [Lc; MAXP],
    n: usize,
}
impl Buf {
    fn new() -> Buf { Buf { c: [Lc::default(); MAXP], n: 0 } }
    #[inline]
    fn push(&mut self, c: Lc) { if self.n < MAXP { self.c[self.n] = c; self.n += 1; } }
}

#[inline(always)]
fn mix(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E37_79B1);
    h = (h ^ b).wrapping_mul(0x85EB_CA77);
    h = (h ^ c).wrapping_mul(0xC2B2_AE3D);
    (h ^ d).wrapping_mul(0x27D4_EB2F) ^ (h >> 15)
}

#[inline(always)]
fn sgn(x: f64) -> f64 { if x < 0.0 { -1.0 } else { 1.0 } }

fn axis(k: usize, s: f64) -> V3 {
    match k { 0 => V3 { x: s, y: 0.0, z: 0.0 }, 1 => V3 { x: 0.0, y: s, z: 0.0 }, _ => V3 { x: 0.0, y: 0.0, z: s } }
}

#[inline]
fn corner(h: V3, bits: u32) -> V3 {
    V3 {
        x: if bits & 1 != 0 { h.x } else { -h.x },
        y: if bits & 2 != 0 { h.y } else { -h.y },
        z: if bits & 4 != 0 { h.z } else { -h.z },
    }
}

/// The face of a box on axis k, side s: CCW about its outward normal; ids are corner bits.
fn box_face(h: V3, k: usize, s: f64) -> Feat {
    let (u, v) = ((k + 1) % 3, (k + 2) % 3);
    let kb = if s > 0.0 { 1u32 << k } else { 0 };
    let mut order = [(1u32, 1u32), (0, 1), (0, 0), (1, 0)];
    if s < 0.0 { order.reverse(); }
    let mut p = Poly::new();
    for (bu, bv) in order {
        let bits = kb | (bu << u) | (bv << v);
        p.push(corner(h, bits), bits);
    }
    Feat::F(p, axis(k, s), (k as u32) * 2 + (s > 0.0) as u32)
}

/// The feature a convex core presents along unit direction `d` (its own frame).
fn feature(c: &Conv, d: V3) -> Feat {
    match c.core {
        Core::Point(_) => Feat::V,
        Core::Segment(a, b) => {
            let e = (b - a).norm_or(V3::Y);
            if e.dot(d).abs() < EDGE_SIN { Feat::E([a, b], [0, 1]) } else { Feat::V }
        }
        Core::Box(h) => {
            let k = d.abs().argmax();
            if d[k].abs() >= FACE_COS { return box_face(h, k, sgn(d[k])); }
            let bits = (d.x >= 0.0) as u32 | ((d.y >= 0.0) as u32) << 1 | ((d.z >= 0.0) as u32) << 2;
            let a = d.abs();
            let j = if a.x <= a.y && a.x <= a.z { 0 } else if a.y <= a.z { 1 } else { 2 };
            if a[j] < EDGE_SIN { Feat::E([corner(h, bits), corner(h, bits ^ (1 << j))], [bits, bits ^ (1 << j)]) } else { Feat::V }
        }
        Core::Hull(hl, k) => {
            // scaled: vertices K p, face normals K^-1 n (renormalized), support along K d
            let uni = k.is_uniform();
            let fnorm = |f: &crate::hull::HullFace| if uni { f.n } else { f.n.div_elem(k).norm_or(f.n) };
            let mut bf = 0usize;
            let mut bd = f64::NEG_INFINITY;
            for (i, f) in hl.faces.iter().enumerate() {
                let x = fnorm(f).dot(d);
                if x > bd { bd = x; bf = i; }
            }
            let f = &hl.faces[bf];
            if bd >= FACE_COS && f.verts.len() <= MAXP {
                let mut p = Poly::new();
                for &v in &f.verts { p.push(hl.pts[v as usize].mul_elem(k), v); }
                return Feat::F(p, fnorm(f), bf as u32);
            }
            let v = hl.support_index(d.mul_elem(k));
            let pv = hl.pts[v as usize].mul_elem(k);
            let mut best = (f64::INFINITY, u32::MAX);
            if let Some(adj) = hl.adj.get(v as usize) {
                for &q in adj {
                    let e = hl.pts[q as usize].mul_elem(k) - pv;
                    let l = e.len();
                    if l > 0.0 {
                        let s = (e.dot(d) / l).abs();
                        if s < best.0 { best = (s, q); }
                    }
                }
            }
            if best.0 < EDGE_SIN { Feat::E([pv, hl.pts[best.1 as usize].mul_elem(k)], [v, best.1]) } else { Feat::V }
        }
        Core::Tri(t) => {
            let nt = (t[1] - t[0]).cross(t[2] - t[0]).norm_or(V3::Y);
            let s = nt.dot(d);
            if s.abs() >= FACE_COS {
                let mut p = Poly::new();
                if s > 0.0 { p.push(t[0], 0); p.push(t[1], 1); p.push(t[2], 2); } else { p.push(t[0], 0); p.push(t[2], 2); p.push(t[1], 1); }
                return Feat::F(p, nt * sgn(s), (s > 0.0) as u32);
            }
            let (x, y, z) = (t[0].dot(d), t[1].dot(d), t[2].dot(d));
            let i = if x >= y && x >= z { 0 } else if y >= z { 1 } else { 2 };
            let mut best = (f64::INFINITY, 0usize);
            for j in [(i + 1) % 3, (i + 2) % 3] {
                let e = t[j] - t[i];
                let l = e.len();
                if l > 0.0 { let s = (e.dot(d) / l).abs(); if s < best.0 { best = (s, j); } }
            }
            if best.0 < EDGE_SIN { Feat::E([t[i], t[best.1]], [i as u32, best.1 as u32]) } else { Feat::V }
        }
    }
}

fn xform(f: Feat, t: &Iso) -> Feat {
    match f {
        Feat::V => Feat::V,
        Feat::E(e, id) => Feat::E([t.point(e[0]), t.point(e[1])], id),
        Feat::F(mut p, n, id) => {
            for k in 0..p.n { p.p[k] = t.point(p.p[k]); }
            Feat::F(p, t.dir(n), id)
        }
    }
}

/// Face on face (box on box, hull on hull or box), parallel within FACE_COS: the side planes sit this share of their edge's
/// length outside the reference face, so an incident corner at the face's edge (equal boxes
/// stacked, a few mm of jitter) stays a corner -- with its own feature id -- instead of flipping
/// between kept and clipped every step, which costs a solver its warm start. (Parallel faces
/// only: the depth a kept corner reads off the reference plane is then off by under 0.2% of the
/// edge.)
const CLIP_SLOP: f64 = 0.01;

/// Clip the incident polygon (or edge) against the reference face's side planes; every clipped
/// point within `pred` of the reference plane is a contact.
#[allow(clippy::too_many_arguments)]
fn clip(r: &Poly, nr: V3, rfid: u32, inc: &Poly, ifid: u32, ref_is_a: bool, ma: f64, mb: f64, pred: f64, slop: f64, buf: &mut Buf) {
    let mut cur = *inc;
    let mut nxt = Poly::new();
    for i in 0..r.n {
        let (a, b) = (r.p[i], r.p[(i + 1) % r.n]);
        let side = (b - a).cross(nr);
        // |side| = |b - a| (nr is unit and normal to the edge): vertices within slop x |b - a| outside
        // are kept; a crossing from a vertex truly inside is cut at the true plane
        let sl = slop * side.len2();
        let off = side.dot(a) + sl;
        nxt.n = 0;
        if cur.n == 0 { break; }
        if cur.n == 1 {
            if side.dot(cur.p[0]) <= off { nxt.push(cur.p[0], cur.id[0]); }
        } else {
            let m = if cur.n == 2 { 1 } else { cur.n };
            for k in 0..m {
                let (p, q) = (cur.p[k], cur.p[(k + 1) % cur.n]);
                let (dp, dq) = (side.dot(p) - off, side.dot(q) - off);
                if cur.n == 2 && k == 0 && dp <= 0.0 { nxt.push(p, cur.id[k]); }
                if cur.n > 2 && dp <= 0.0 { nxt.push(p, cur.id[k]); }
                if (dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0) {
                    let (ip, iq) = (dp + sl, dq + sl);
                    let s = if sl > 0.0 && ip.min(iq) <= 0.0 { ip / (ip - iq) } else { dp / (dp - dq) };
                    let enter = (dp > 0.0) as u32;
                    nxt.push(p + (q - p) * s, 0x8000_0000 | ((i as u32) << 1) | enter);
                }
                if cur.n == 2 && dq <= 0.0 { nxt.push(q, cur.id[(k + 1) % cur.n]); }
            }
        }
        core::mem::swap(&mut cur, &mut nxt);
    }
    let r0 = r.p[0];
    let n = if ref_is_a { -nr } else { nr };
    for k in 0..cur.n {
        let p = cur.p[k];
        let depth = (p - r0).dot(nr);
        let dist = depth - ma - mb;
        if dist > pred { continue; }
        let q = p - nr * depth;
        let (pa_c, pb_c) = if ref_is_a { (q, p) } else { (p, q) };
        let id = cur.id[k];
        let local = if id & 0x8000_0000 != 0 { 8 | ((id & 0xff) & 7) } else { id & 7 };
        buf.push(Lc { pa: pa_c - n * ma, pb: pb_c + n * mb, n, dist, feature: mix(ref_is_a as u32, rfid, ifid, id), local });
    }
}

fn single(c: &gjk::Local, buf: &mut Buf) {
    buf.push(Lc { pa: c.pa, pb: c.pb, n: c.n, dist: c.dist, feature: 0x7fff_ffff, local: 15 });
}

/// Parallel edges: the overlap of b's edge with a's, two points.
fn edge_pair(ea: [V3; 2], ia: [u32; 2], eb: [V3; 2], ib: [u32; 2], n: V3, ma: f64, mb: f64, pred: f64, c: &gjk::Local, buf: &mut Buf) {
    let d = ea[1] - ea[0];
    let la = d.len();
    if !(la > 0.0) { return single(c, buf); }
    let e = d * (1.0 / la);
    let (s0, s1) = ((eb[0] - ea[0]).dot(e), (eb[1] - ea[0]).dot(e));
    let (lo, hi) = (s0.min(s1).max(0.0), s0.max(s1).min(la));
    if !(hi > lo + 1e-9 * la) { return single(c, buf); }
    let ends = [(lo, if lo == 0.0 { ia[0] } else if s0 <= s1 { 0x100 | ib[0] } else { 0x100 | ib[1] }),
                (hi, if hi == la { ia[1] } else if s0 <= s1 { 0x100 | ib[1] } else { 0x100 | ib[0] })];
    for (k, (s, id)) in ends.into_iter().enumerate() {
        let pa_c = ea[0] + e * s;
        let (_, _, _, pb_c, _) = crate::tri::closest_segments(pa_c, pa_c, eb[0], eb[1]);
        let dist = (pa_c - pb_c).dot(n) - ma - mb;
        if dist > pred { continue; }
        buf.push(Lc { pa: pa_c - n * ma, pb: pb_c + n * mb, n, dist, feature: mix(2, ia[0] ^ (ia[1] << 8), ib[0] ^ (ib[1] << 8), id), local: k as u32 });
    }
}

/// Combine the two features along n (a frame).
fn combine(fa: Feat, fb: Feat, n: V3, ma: f64, mb: f64, pred: f64, c: &gjk::Local, buf: &mut Buf) {
    match (fa, fb) {
        (Feat::F(pa, na, ia), Feat::F(pb, nb, ib)) => {
            // parallel faces (hull on hull, hull on box): the same clip slop as box on box
            let slop = if -na.dot(nb) >= FACE_COS { CLIP_SLOP } else { 0.0 };
            if (-na.dot(n)) + 1e-3 >= nb.dot(n) { clip(&pa, na, ia, &pb, ib, true, ma, mb, pred, slop, buf) } else { clip(&pb, nb, ib, &pa, ia, false, ma, mb, pred, slop, buf) }
        }
        (Feat::F(pa, na, ia), Feat::E(e, ide)) => {
            let mut p = Poly::new();
            p.push(e[0], ide[0]); p.push(e[1], ide[1]);
            clip(&pa, na, ia, &p, 0x1000 | ide[0] ^ (ide[1] << 8), true, ma, mb, pred, 0.0, buf)
        }
        (Feat::E(e, ide), Feat::F(pb, nb, ib)) => {
            let mut p = Poly::new();
            p.push(e[0], ide[0]); p.push(e[1], ide[1]);
            clip(&pb, nb, ib, &p, 0x1000 | ide[0] ^ (ide[1] << 8), false, ma, mb, pred, 0.0, buf)
        }
        (Feat::E(ea, ia), Feat::E(eb, ib)) => {
            let (da, db) = ((ea[1] - ea[0]).norm_or(V3::X), (eb[1] - eb[0]).norm_or(V3::X));
            if da.cross(db).len() < EDGE_SIN { edge_pair(ea, ia, eb, ib, n, ma, mb, pred, c, buf) } else { single(c, buf) }
        }
        _ => single(c, buf),
    }
}

/// Box-box: SAT over the 15 axes (faces preferred within a tolerance), then face clipping or the
/// closest points of the two support edges.
fn boxes(ha: V3, hb: V3, t: &Iso, pred: f64, buf: &mut Buf) {
    let c = t.p;
    let b = t.q.mat();
    let mut r = [[0.0f64; 3]; 3];
    for i in 0..3 { for j in 0..3 { r[i][j] = b[j][i]; } }
    let ar = |i: usize, j: usize| r[i][j].abs() + 1e-12;
    let (mut sa, mut ka) = (f64::NEG_INFINITY, 0);
    for i in 0..3 {
        let s = c[i].abs() - (ha[i] + hb.x * ar(i, 0) + hb.y * ar(i, 1) + hb.z * ar(i, 2));
        if s > pred { return; }
        if s > sa { sa = s; ka = i; }
    }
    let (mut sb, mut kb) = (f64::NEG_INFINITY, 0);
    for j in 0..3 {
        let s = c.dot(b[j]).abs() - (ha.x * ar(0, j) + ha.y * ar(1, j) + ha.z * ar(2, j) + hb[j]);
        if s > pred { return; }
        if s > sb { sb = s; kb = j; }
    }
    let (mut se, mut ke, mut le) = (f64::NEG_INFINITY, (0, 0), V3::ZERO);
    for i in 0..3 {
        for j in 0..3 {
            let l = axis(i, 1.0).cross(b[j]);
            let ll = l.len();
            if ll < 1e-6 { continue; }
            let l = l * (1.0 / ll);
            let ra = ha.x * l.x.abs() + ha.y * l.y.abs() + ha.z * l.z.abs();
            let rb = hb.x * b[0].dot(l).abs() + hb.y * b[1].dot(l).abs() + hb.z * b[2].dot(l).abs();
            let s = c.dot(l).abs() - (ra + rb);
            if s > pred { return; }
            if s > se { se = s; ke = (i, j); le = l; }
        }
    }
    let scale = ha.min_elem().min(hb.min_elem());
    let face_b = sb > 0.98 * sa + 1e-3 * scale;
    let sf = if face_b { sb } else { sa };
    if se > 0.98 * sf + 1e-2 * scale {
        // edge-edge: one point between the support edges
        let l = le * sgn(c.dot(le)); // a toward b
        let (i, j) = ke;
        let mut pa = V3::ZERO;
        for k in 0..3 { if k != i { pa += axis(k, sgn(l[k]) * ha[k]); } }
        let ea = [pa - axis(i, ha[i]), pa + axis(i, ha[i])];
        let lb = t.inv_dir(-l);
        let mut pb = V3::ZERO;
        for k in 0..3 { if k != j { pb += axis(k, sgn(lb[k]) * hb[k]); } }
        let eb = [t.point(pb - axis(j, hb[j])), t.point(pb + axis(j, hb[j]))];
        let (_, _, ca, cb, _) = crate::tri::closest_segments(ea[0], ea[1], eb[0], eb[1]);
        let n = -l;
        let dist = (ca - cb).dot(n);
        if dist > pred { return; }
        let ida = (i as u32) << 4 | ((l.x > 0.0) as u32) | ((l.y > 0.0) as u32) << 1 | ((l.z > 0.0) as u32) << 2;
        let idb = (j as u32) << 4 | ((lb.x > 0.0) as u32) | ((lb.y > 0.0) as u32) << 1 | ((lb.z > 0.0) as u32) << 2;
        buf.push(Lc { pa: ca, pb: cb, n, dist, feature: mix(3, ida, idb, 0), local: 14 });
        return;
    }
    if !face_b {
        // reference: a's face toward b; incident: b's face most against it
        let s = sgn(c[ka]);
        let nr = axis(ka, s);
        let Feat::F(rp, rn, rid) = box_face(ha, ka, s) else { return };
        let d = t.inv_dir(-nr);
        let k = d.abs().argmax();
        let Feat::F(ip, inn, iid) = xform(box_face(hb, k, sgn(d[k])), t) else { return };
        let slop = if -inn.dot(rn) >= FACE_COS { CLIP_SLOP } else { 0.0 };
        clip(&rp, rn, rid, &ip, iid, true, 0.0, 0.0, pred, slop, buf);
    } else {
        let s = -sgn(c.dot(b[kb]));
        let Feat::F(rp, rn, rid) = xform(box_face(hb, kb, s), t) else { return };
        let k = rn.abs().argmax();
        let Feat::F(ip, inn, iid) = box_face(ha, k, -sgn(rn[k])) else { return };
        let slop = if -inn.dot(rn) >= FACE_COS { CLIP_SLOP } else { 0.0 };
        clip(&rp, rn, rid, &ip, iid, false, 0.0, 0.0, pred, slop, buf);
    }
}

/// Contacts of two convex cores, a frame (b placed by t).
fn convex(ca: &Conv, cb: &Conv, t: &Iso, pred: f64, buf: &mut Buf) {
    match (ca.core, cb.core) {
        (Core::Point(p), Core::Point(q)) => {
            let qb = t.point(q);
            let d = p - qb;
            let l = d.len();
            let dist = l - ca.margin - cb.margin;
            if dist > pred { return; }
            let n = if l > 0.0 { d * (1.0 / l) } else { V3::Y };
            buf.push(Lc { pa: p - n * ca.margin, pb: qb + n * cb.margin, n, dist, feature: 0, local: 0 });
        }
        (Core::Box(ha), Core::Box(hb)) => {
            boxes(ha, hb, t, pred, buf);
            if buf.n == 0 { if let Some(c) = pair(ca, cb, t, pred) { single(&c, buf); } }
        }
        _ => {
            let Some(c) = pair(ca, cb, t, pred) else { return };
            if matches!(ca.core, Core::Point(_)) || matches!(cb.core, Core::Point(_)) {
                buf.push(Lc { pa: c.pa, pb: c.pb, n: c.n, dist: c.dist, feature: 0, local: 0 });
                return;
            }
            let n = c.n;
            let fa = feature(ca, -n);
            let fb = xform(feature(cb, t.inv_dir(n)), t);
            combine(fa, fb, n, ca.margin, cb.margin, pred, &c, buf);
            // features that don't overlap once clipped (a normal at the edge of the face cone), or a
            // patch measured off a face up to 10 degrees from the true normal that misses the closest
            // points (two rocks 5 mm apart read 49 mm): the GJK pair joins, so the manifold is never
            // shallower than the shapes are
            let best = buf.c[..buf.n].iter().map(|x| x.dist).fold(f64::INFINITY, f64::min);
            if buf.n == 0 || best > c.dist + 1e-4 + 0.05 * c.dist.abs() { single(&c, buf); }
        }
    }
    reduce(buf);
}

/// At most four points: the deepest, the farthest from it, the widest triangle, the point most
/// outside that triangle.
fn reduce(buf: &mut Buf) {
    if buf.n <= 4 { return; }
    let c = &buf.c[..buf.n];
    let n = c[0].n;
    let mut k0 = 0;
    for i in 1..c.len() { if c[i].dist < c[k0].dist { k0 = i; } }
    let p0 = c[k0].pb;
    let mut k1 = k0;
    let mut bd = -1.0;
    for i in 0..c.len() { let d = (c[i].pb - p0).len2(); if d > bd { bd = d; k1 = i; } }
    let p1 = c[k1].pb;
    let mut k2 = k0;
    let mut ba = -1.0;
    for i in 0..c.len() { let a = (p1 - p0).cross(c[i].pb - p0).dot(n).abs(); if a > ba { ba = a; k2 = i; } }
    let p2 = c[k2].pb;
    let orient = sgn((p1 - p0).cross(p2 - p0).dot(n));
    let mut k3 = usize::MAX;
    let mut bo = 0.0;
    for i in 0..c.len() {
        if i == k0 || i == k1 || i == k2 { continue; }
        let q = c[i].pb;
        let o = -[(p0, p1), (p1, p2), (p2, p0)].iter().map(|&(a, b)| (b - a).cross(q - a).dot(n) * orient).fold(f64::INFINITY, f64::min);
        if o > bo { bo = o; k3 = i; }
    }
    let mut keep = [k0, k1, k2, k3];
    keep[..3].sort_unstable();
    let mut out = [Lc::default(); 4];
    let mut m = 0;
    for &k in &keep {
        if k == usize::MAX || out[..m].iter().any(|o: &Lc| o.feature == c[k].feature && o.pb == c[k].pb) { continue; }
        out[m] = c[k];
        m += 1;
    }
    buf.c[..m].copy_from_slice(&out[..m]);
    buf.n = m;
}

#[inline]
fn world(c: &Lc, f: &Iso, feature: u32) -> ContactPoint {
    ContactPoint { pa: f.point(c.pa), pb: f.point(c.pb), n: f.dir(c.n), dist: c.dist, feature }
}

/// Append a's contacts against b within `prediction` to `out`.
pub fn manifold<'a, 'b>(sa: impl Into<Inst<'a>>, ia: &Iso, sb: impl Into<Inst<'b>>, ib: &Iso, prediction: f64, out: &mut Vec<ContactPoint>) {
    let (sa, sb) = (sa.into(), sb.into());
    match (Conv::of(sa), Conv::of(sb)) {
        (Some(ca), Some(cb)) => {
            let mut buf = Buf::new();
            convex(&ca, &cb, &ia.inv_mul(ib), prediction, &mut buf);
            for c in &buf.c[..buf.n] { out.push(world(c, ia, c.feature)); }
        }
        (Some(ca), None) => {
            let rel = ib.inv_mul(ia);
            let tri_in_a = rel.inverse();
            let bx = sa.aabb(&rel).grow(prediction.max(0.0));
            gjk::for_tris(sb, &bx, |id, tr| {
                let mut buf = Buf::new();
                convex(&ca, &Conv::tri(*tr), &tri_in_a, prediction, &mut buf);
                for c in &buf.c[..buf.n] { out.push(world(c, ia, id.wrapping_mul(16) | (c.local & 15))); }
                true
            });
        }
        (None, Some(_)) => {
            let s = out.len();
            manifold(sb, ib, sa, ia, prediction, out);
            for c in &mut out[s..] {
                core::mem::swap(&mut c.pa, &mut c.pb);
                c.n = -c.n;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hull::ConvexHull;
    use crate::math::{v3, Quat};
    use crate::shape::{HeightField, Shape, TriMesh};

    fn check(c: &[ContactPoint]) {
        for p in c {
            assert!(((p.pa - p.pb) - p.n * p.dist).len() < 1e-9, "{p:?}");
            assert!((p.n.len() - 1.0).abs() < 1e-12);
        }
    }

    fn qz(a: f64) -> Quat { Quat { x: 0.0, y: 0.0, z: (a / 2.0).sin(), w: (a / 2.0).cos() } }
    fn qy(a: f64) -> Quat { Quat { x: 0.0, y: (a / 2.0).sin(), z: 0.0, w: (a / 2.0).cos() } }

    #[test]
    fn box_on_box_face() {
        let a = Shape::Cuboid { h: v3(0.5, 0.5, 0.5) };
        let g = Shape::Cuboid { h: v3(5.0, 1.0, 5.0) };
        for &far in &[0.0, 950_000.0] {
            let base = v3(far, 0.0, -far);
            let ia = Iso::new(base + v3(0.3, 1.49, -0.2), qy(0.3));
            let mut out = Vec::new();
            manifold(&a, &ia, &g, &Iso::at(base), 0.02, &mut out);
            check(&out);
            assert_eq!(out.len(), 4, "{out:?}");
            for p in &out {
                assert!((p.dist + 0.01).abs() < 1e-9 && (p.n - V3::Y).len() < 1e-12, "{p:?}");
            }
            // b first: the normal flips, so do the roles
            let mut out2 = Vec::new();
            manifold(&g, &Iso::at(base), &a, &ia, 0.02, &mut out2);
            check(&out2);
            assert_eq!(out2.len(), 4);
            for p in &out2 { assert!((p.n + V3::Y).len() < 1e-12 && (p.dist + 0.01).abs() < 1e-9); }
            // tilted 3 degrees about z: still a face contact, on the low side within prediction
            let mut out3 = Vec::new();
            let ia = Iso::new(base + v3(0.0, 1.5 + 0.5 * (0.0523f64).sin() - 0.01, 0.0), qz(0.0523));
            manifold(&a, &ia, &g, &Iso::at(base), 0.2, &mut out3);
            check(&out3);
            assert_eq!(out3.len(), 4);
        }
    }

    #[test]
    fn box_box_edge() {
        // a box on its edge across another box's edge, crossed: one point
        let a = Shape::Cuboid { h: v3(0.5, 0.5, 0.5) };
        let q = Quat { x: (0.125f64 * core::f64::consts::PI).sin(), y: 0.0, z: 0.0, w: (0.125f64 * core::f64::consts::PI).cos() };
        let qa = qz(core::f64::consts::FRAC_PI_4);
        let s2 = core::f64::consts::SQRT_2 * 0.5;
        let ia = Iso::new(v3(0.0, s2 + s2 - 0.01, 0.0), qa);
        let ib = Iso::new(V3::ZERO, q);
        let mut out = Vec::new();
        manifold(&a, &ia, &a, &ib, 0.02, &mut out);
        check(&out);
        assert_eq!(out.len(), 1, "{out:?}");
        assert!((out[0].dist + 0.01).abs() < 1e-9 && (out[0].n - V3::Y).len() < 1e-9, "{:?}", out[0]);
    }

    #[test]
    fn box_on_height_field_and_mesh() {
        let a = Shape::Cuboid { h: v3(0.6, 0.5, 0.45) };
        let hf = Shape::HeightField(Box::new(HeightField::new(9, 9, 1.0, 1.0, vec![0.0; 81])));
        let ia = Iso::at(v3(3.2, 0.45, 4.1));
        let mut out = Vec::new();
        manifold(&a, &ia, &hf, &Iso::IDENTITY, 0.02, &mut out);
        check(&out);
        assert!(out.len() >= 4);
        let (mut lo, mut hi) = (v3(1e9, 0.0, 1e9), v3(-1e9, 0.0, -1e9));
        for p in &out {
            assert!((p.dist + 0.05).abs() < 1e-9 && (p.n - V3::Y).len() < 1e-12, "{p:?}");
            lo = lo.min(p.pa); hi = hi.max(p.pa);
        }
        assert!((lo.x - 2.6).abs() < 1e-9 && (hi.x - 3.8).abs() < 1e-9 && (lo.z - 3.65).abs() < 1e-9 && (hi.z - 4.55).abs() < 1e-9);
        // the same on a mesh plane, inside one triangle: exactly the four corners
        let m = Shape::TriMesh(Box::new(TriMesh::new(vec![v3(-50.0, 0.0, -50.0), v3(50.0, 0.0, -50.0), v3(0.0, 0.0, 50.0)], vec![[0, 2, 1]])));
        let mut out = Vec::new();
        manifold(&a, &ia, &m, &Iso::IDENTITY, 0.02, &mut out);
        check(&out);
        assert_eq!(out.len(), 4);
        for p in &out { assert!((p.dist + 0.05).abs() < 1e-9 && (p.n - V3::Y).len() < 1e-12); }
        // and from the composite side
        let mut out = Vec::new();
        manifold(&m, &Iso::IDENTITY, &a, &ia, 0.02, &mut out);
        assert_eq!(out.len(), 4);
        for p in &out { assert!((p.n + V3::Y).len() < 1e-12); }
    }

    #[test]
    fn capsules() {
        let cap = Shape::Capsule { hh: 0.8, r: 0.25 };
        let g = Shape::Cuboid { h: v3(5.0, 1.0, 5.0) };
        // lying along x on the box top, 1 cm deep
        let ia = Iso::new(v3(0.2, 1.24, 0.0), qz(core::f64::consts::FRAC_PI_2));
        let mut out = Vec::new();
        manifold(&cap, &ia, &g, &Iso::IDENTITY, 0.02, &mut out);
        check(&out);
        assert_eq!(out.len(), 2, "{out:?}");
        for p in &out { assert!((p.dist + 0.01).abs() < 1e-9 && (p.n - V3::Y).len() < 1e-9); }
        assert!(((out[0].pa.x - out[1].pa.x).abs() - 1.6).abs() < 1e-9);
        // capsule on capsule, parallel, offset along the axis: two points over the overlap
        let ib = Iso::new(v3(0.7, 1.24 - 0.49, 0.0), qz(core::f64::consts::FRAC_PI_2));
        let mut out = Vec::new();
        manifold(&cap, &ia, &cap, &ib, 0.02, &mut out);
        check(&out);
        assert_eq!(out.len(), 2, "{out:?}");
        for p in &out { assert!((p.dist + 0.01).abs() < 1e-9 && (p.n - V3::Y).len() < 1e-9); }
        // crossed: one point
        let ib = Iso::new(v3(0.2, 1.24 - 0.49, 0.0), Quat { x: (0.25f64 * core::f64::consts::PI).sin(), y: 0.0, z: 0.0, w: (0.25f64 * core::f64::consts::PI).cos() });
        let mut out = Vec::new();
        manifold(&cap, &ia, &cap, &ib, 0.02, &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].dist + 0.01).abs() < 1e-9);
        // ball on a hull face
        let pts: Vec<V3> = (0..8).map(|i| corner(v3(1.0, 0.5, 1.0), i)).collect();
        let h = Shape::Convex(Box::new(ConvexHull::from_points(&pts, 0.0).unwrap()));
        let mut out = Vec::new();
        manifold(&Shape::Ball { r: 0.3 }, &Iso::at(v3(0.1, 0.79, 0.2)), &h, &Iso::IDENTITY, 0.02, &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].dist + 0.01).abs() < 1e-9 && (out[0].n - V3::Y).len() < 1e-9);
        // hull box on a hull box: four
        let mut out = Vec::new();
        manifold(&h, &Iso::new(v3(0.2, 0.99, 0.1), qy(0.2)), &h, &Iso::IDENTITY, 0.02, &mut out);
        check(&out);
        assert_eq!(out.len(), 4, "{out:?}");
        for p in &out { assert!((p.dist + 0.01).abs() < 1e-9 && (p.n - V3::Y).len() < 1e-9); }
    }

    #[test]
    fn equal_boxes_stacked_keep_their_ids_through_jitter() {
        // a unit box on a unit box, offset and turned by a few mm / mrad either way: the same four
        // corner ids every time (before the clip slop they flipped between corner and clip-plane ids)
        let a = Shape::Cuboid { h: v3(0.5, 0.5, 0.5) };
        let mut r = crate::gjk::tests::Lcg(3);
        let mut ids: Option<Vec<u32>> = None;
        for _ in 0..200 {
            let ia = Iso::new(v3(r.s() * 0.004, 0.999, r.s() * 0.004), qy(r.s() * 0.004));
            let mut out = Vec::new();
            manifold(&a, &ia, &a, &Iso::IDENTITY, 0.02, &mut out);
            check(&out);
            assert_eq!(out.len(), 4, "{out:?}");
            for p in &out { assert!((p.n - V3::Y).len() < 1e-2 && p.dist < 0.0 && p.dist > -0.006, "{p:?}"); }
            let mut f: Vec<u32> = out.iter().map(|c| c.feature).collect();
            f.sort_unstable();
            if let Some(i) = &ids { assert_eq!(&f, i); } else { ids = Some(f); }
        }
    }

    #[test]
    fn feature_ids_are_stable() {
        let a = Shape::Cuboid { h: v3(0.5, 0.5, 0.5) };
        let g = Shape::Cuboid { h: v3(5.0, 1.0, 5.0) };
        let pts: Vec<V3> = (0..8).map(|i| corner(v3(0.5, 0.5, 0.5), i)).collect();
        let h = Shape::Convex(Box::new(ConvexHull::from_points(&pts, 0.0).unwrap()));
        let hf = Shape::HeightField(Box::new(HeightField::new(9, 9, 1.0, 1.0, vec![1.0; 81])));
        for (sa, sb, ib) in [(&a, &g, Iso::IDENTITY), (&h, &g, Iso::IDENTITY), (&a, &hf, Iso::at(v3(-4.0, 0.0, -4.0)))] {
            let run = |dx: f64, ang: f64| {
                let mut out = Vec::new();
                manifold(sa, &Iso::new(v3(0.3 + dx, 1.49 + dx * 0.1, 0.1), qy(0.2 + ang)), sb, &ib, 0.02, &mut out);
                let mut f: Vec<u32> = out.iter().map(|c| c.feature).collect();
                f.sort_unstable();
                f
            };
            let f0 = run(0.0, 0.0);
            assert!(f0.len() >= 4);
            assert_eq!(f0, run(0.002, 0.003));
            let mut d = f0.clone();
            d.dedup();
            assert_eq!(d.len(), f0.len(), "ids unique");
        }
    }

    #[test]
    fn random_pairs_agree_with_gjk() {
        // every manifold's deepest point is no deeper than GJK/EPA's depth and close to it
        let mut r = crate::gjk::tests::Lcg(21);
        for _ in 0..300 {
            let mk = |r: &mut crate::gjk::tests::Lcg| -> Shape {
                match (r.f() * 3.0) as u32 {
                    0 => Shape::Cuboid { h: v3(0.2 + r.f(), 0.2 + r.f(), 0.2 + r.f()) },
                    1 => Shape::Capsule { hh: 0.1 + r.f(), r: 0.1 + 0.5 * r.f() },
                    _ => Shape::Convex(Box::new(ConvexHull::from_points(&(0..16).map(|_| v3(r.s(), r.s() * 0.6, r.s() * 0.8)).collect::<Vec<_>>(), 0.0).unwrap())),
                }
            };
            let (sa, sb) = (mk(&mut r), mk(&mut r));
            let ia = Iso::new(v3(r.s() * 0.5, r.s() * 0.5, r.s() * 0.5), r.quat());
            let ib = Iso::new(v3(1.0 + r.f(), r.s() * 0.5, r.s() * 0.5), r.quat());
            let g = crate::gjk::closest(&sa, &ia, &sb, &ib, 0.05);
            let mut out = Vec::new();
            manifold(&sa, &ia, &sb, &ib, 0.05, &mut out);
            check(&out);
            assert!(out.len() <= 4);
            match g {
                None => assert!(out.is_empty() || out.iter().all(|c| c.dist > -1e-9), "{out:?}"),
                Some(g) => {
                    assert!(!out.is_empty(), "gjk {g:?}");
                    let deepest = out.iter().map(|c| c.dist).fold(f64::INFINITY, f64::min);
                    assert!(deepest >= g.dist - 1e-6 * (1.0 + g.dist.abs()) - 0.02 * g.dist.abs().max(0.0), "{deepest} vs {}", g.dist);
                    assert!(deepest <= g.dist + 1e-4 + 0.05 * g.dist.abs() + 1e-9, "{deepest} vs {}", g.dist);
                }
            }
        }
    }
}
