//! Triangle primitives: closest point (Ericson, RTCD 5.1.5) and ray intersection (Moller-Trumbore).

use crate::math::{V3};

/// Closest point on triangle abc to p, and its Voronoi region: 0..2 vertex a/b/c, 3..5 edge ab/bc/ca, 6 face.
pub fn closest_point(p: V3, a: V3, b: V3, c: V3) -> (V3, u8) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { return (a, 0); }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { return (b, 1); }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, 3);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { return (c, 2); }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, 5);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, 4);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, 6)
}

/// Ray o + t d against triangle abc (two-sided): t in [0, tmax] and the face normal (unit, facing the ray's origin side).
pub fn ray(o: V3, d: V3, a: V3, b: V3, c: V3, tmax: f64) -> Option<(f64, V3)> {
    let e1 = b - a;
    let e2 = c - a;
    let pv = d.cross(e2);
    let det = e1.dot(pv);
    if det == 0.0 || !det.is_finite() { return None; }
    let inv = 1.0 / det;
    let tv = o - a;
    let u = tv.dot(pv) * inv;
    if !(u >= 0.0 && u <= 1.0) { return None; }
    let qv = tv.cross(e1);
    let v = d.dot(qv) * inv;
    if !(v >= 0.0 && u + v <= 1.0) { return None; }
    let t = e2.dot(qv) * inv;
    if !(t >= 0.0 && t <= tmax) { return None; }
    let mut n = e1.cross(e2).norm_or(V3::Y);
    if n.dot(d) > 0.0 { n = -n; }
    Some((t, n))
}

/// Closest points of segments p1q1 and p2q2 (Ericson, RTCD 5.1.9): (s, t, c1, c2, |c1 - c2|^2).
pub fn closest_segments(p1: V3, q1: V3, p2: V3, q2: V3) -> (f64, f64, V3, V3, f64) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.len2();
    let e = d2.len2();
    let f = d2.dot(r);
    let (s, t);
    if a <= 1e-300 && e <= 1e-300 {
        s = 0.0; t = 0.0;
    } else if a <= 1e-300 {
        s = 0.0; t = clamp01(f / e);
    } else {
        let c = d1.dot(r);
        if e <= 1e-300 {
            t = 0.0; s = clamp01(-c / a);
        } else {
            let b = d1.dot(d2);
            let den = a * e - b * b;
            let mut ss = if den > 0.0 { clamp01((b * f - c * e) / den) } else { 0.0 };
            let mut tt = (b * ss + f) / e;
            if tt < 0.0 { tt = 0.0; ss = clamp01(-c / a); } else if tt > 1.0 { tt = 1.0; ss = clamp01((b - c) / a); }
            s = ss; t = tt;
        }
    }
    let c1 = p1 + d1 * s;
    let c2 = p2 + d2 * t;
    (s, t, c1, c2, (c1 - c2).len2())
}

#[inline(always)]
fn clamp01(x: f64) -> f64 { if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x } }
