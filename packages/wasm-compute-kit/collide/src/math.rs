//! f64 vectors, quaternions, poses and boxes. Plain IEEE arithmetic only (no FMA,
//! no libm transcendentals in the hot paths: sqrt is correctly rounded everywhere),
//! so native and wasm32 produce the same bits for the same inputs.

use core::ops::{Add, AddAssign, Div, Index, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[inline(always)]
pub const fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3 { x, y, z }
}

impl V3 {
    pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
    pub const X: V3 = v3(1.0, 0.0, 0.0);
    pub const Y: V3 = v3(0.0, 1.0, 0.0);
    pub const Z: V3 = v3(0.0, 0.0, 1.0);
    pub const ONE: V3 = v3(1.0, 1.0, 1.0);
    #[inline(always)]
    pub fn splat(s: f64) -> V3 { v3(s, s, s) }
    #[inline(always)]
    pub fn dot(self, o: V3) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline(always)]
    pub fn cross(self, o: V3) -> V3 {
        v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline(always)]
    pub fn len2(self) -> f64 { self.dot(self) }
    #[inline(always)]
    pub fn len(self) -> f64 { self.len2().sqrt() }
    /// Unit vector, or None below `eps` length.
    #[inline]
    pub fn try_norm(self, eps: f64) -> Option<V3> {
        let l = self.len();
        if l > eps { Some(self * (1.0 / l)) } else { None }
    }
    #[inline]
    pub fn norm_or(self, fallback: V3) -> V3 { self.try_norm(1e-300).unwrap_or(fallback) }
    #[inline(always)]
    pub fn min(self, o: V3) -> V3 { v3(fmin(self.x, o.x), fmin(self.y, o.y), fmin(self.z, o.z)) }
    #[inline(always)]
    pub fn max(self, o: V3) -> V3 { v3(fmax(self.x, o.x), fmax(self.y, o.y), fmax(self.z, o.z)) }
    #[inline(always)]
    pub fn abs(self) -> V3 { v3(self.x.abs(), self.y.abs(), self.z.abs()) }
    #[inline(always)]
    pub fn mul_elem(self, o: V3) -> V3 { v3(self.x * o.x, self.y * o.y, self.z * o.z) }
    #[inline(always)]
    pub fn div_elem(self, o: V3) -> V3 { v3(self.x / o.x, self.y / o.y, self.z / o.z) }
    /// All three components equal (a uniform scale).
    #[inline(always)]
    pub fn is_uniform(self) -> bool { self.x == self.y && self.y == self.z }
    #[inline(always)]
    pub fn max_elem(self) -> f64 { fmax(self.x, fmax(self.y, self.z)) }
    #[inline(always)]
    pub fn min_elem(self) -> f64 { fmin(self.x, fmin(self.y, self.z)) }
    /// Index of the largest component (first on ties).
    #[inline]
    pub fn argmax(self) -> usize {
        if self.x >= self.y && self.x >= self.z { 0 } else if self.y >= self.z { 1 } else { 2 }
    }
    /// Two unit vectors completing `self` (unit) to a right-handed frame (Frisvad, with the
    /// Duff et al. 2017 branch-free sign so it holds near -z).
    #[inline]
    pub fn basis(self) -> (V3, V3) {
        let s = if self.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (s + self.z);
        let b = self.x * self.y * a;
        (v3(1.0 + s * self.x * self.x * a, s * b, -s * self.x), v3(b, s + self.y * self.y * a, -self.y))
    }
    #[inline(always)]
    pub fn is_finite(self) -> bool { self.x.is_finite() && self.y.is_finite() && self.z.is_finite() }
}

/// min/max with a fixed rule (the first operand unless the second is strictly
/// less/greater): what the wasm `pmin`/`pmax` lanes do, so scalar and SIMD agree even on NaN.
#[inline(always)]
pub fn fmin(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
#[inline(always)]
pub fn fmax(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
#[inline(always)]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 { fmin(fmax(x, lo), hi) }

impl Index<usize> for V3 {
    type Output = f64;
    #[inline(always)]
    fn index(&self, i: usize) -> &f64 {
        match i { 0 => &self.x, 1 => &self.y, _ => &self.z }
    }
}
impl Add for V3 { type Output = V3; #[inline(always)] fn add(self, o: V3) -> V3 { v3(self.x + o.x, self.y + o.y, self.z + o.z) } }
impl Sub for V3 { type Output = V3; #[inline(always)] fn sub(self, o: V3) -> V3 { v3(self.x - o.x, self.y - o.y, self.z - o.z) } }
impl Neg for V3 { type Output = V3; #[inline(always)] fn neg(self) -> V3 { v3(-self.x, -self.y, -self.z) } }
impl Mul<f64> for V3 { type Output = V3; #[inline(always)] fn mul(self, s: f64) -> V3 { v3(self.x * s, self.y * s, self.z * s) } }
impl Div<f64> for V3 { type Output = V3; #[inline(always)] fn div(self, s: f64) -> V3 { v3(self.x / s, self.y / s, self.z / s) } }
impl AddAssign for V3 { #[inline(always)] fn add_assign(&mut self, o: V3) { *self = *self + o; } }
impl SubAssign for V3 { #[inline(always)] fn sub_assign(&mut self, o: V3) { *self = *self - o; } }

/// Unit quaternion (x, y, z, w), w the scalar part.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Default for Quat { fn default() -> Self { Quat::IDENTITY } }

impl Quat {
    pub const IDENTITY: Quat = Quat { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };
    #[inline(always)]
    pub fn xyz(self) -> V3 { v3(self.x, self.y, self.z) }
    #[inline]
    pub fn normalized(self) -> Quat {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if !(l > 0.0) { return Quat::IDENTITY; }
        let s = 1.0 / l;
        Quat { x: self.x * s, y: self.y * s, z: self.z * s, w: self.w * s }
    }
    #[inline(always)]
    pub fn conj(self) -> Quat { Quat { x: -self.x, y: -self.y, z: -self.z, w: self.w } }
    /// q v q*: v + w t + u x t with t = 2 u x v.
    #[inline(always)]
    pub fn rotate(self, v: V3) -> V3 {
        let u = self.xyz();
        let t = u.cross(v) * 2.0;
        v + t * self.w + u.cross(t)
    }
    #[inline(always)]
    pub fn inv_rotate(self, v: V3) -> V3 { self.conj().rotate(v) }
    #[inline]
    pub fn mul(self, o: Quat) -> Quat {
        Quat {
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        }
    }
    /// The rotation's matrix columns (abs of it bounds a rotated box).
    #[inline]
    pub fn mat(self) -> [V3; 3] { [self.rotate(V3::X), self.rotate(V3::Y), self.rotate(V3::Z)] }
}

/// A pose: world = q * local + p.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Iso {
    pub p: V3,
    pub q: Quat,
}

impl Iso {
    pub const IDENTITY: Iso = Iso { p: V3::ZERO, q: Quat::IDENTITY };
    #[inline(always)]
    pub fn new(p: V3, q: Quat) -> Iso { Iso { p, q } }
    #[inline(always)]
    pub fn at(p: V3) -> Iso { Iso { p, q: Quat::IDENTITY } }
    #[inline(always)]
    pub fn point(&self, v: V3) -> V3 { self.q.rotate(v) + self.p }
    #[inline(always)]
    pub fn inv_point(&self, v: V3) -> V3 { self.q.inv_rotate(v - self.p) }
    #[inline(always)]
    pub fn dir(&self, v: V3) -> V3 { self.q.rotate(v) }
    #[inline(always)]
    pub fn inv_dir(&self, v: V3) -> V3 { self.q.inv_rotate(v) }
    /// self^-1 * o: o's pose in self's frame. Translation subtracted in f64 before rotating,
    /// so two bodies 1000 km from the origin meet with their full relative precision.
    #[inline]
    pub fn inv_mul(&self, o: &Iso) -> Iso {
        Iso { p: self.q.inv_rotate(o.p - self.p), q: self.q.conj().mul(o.q) }
    }
    #[inline]
    pub fn mul(&self, o: &Iso) -> Iso { Iso { p: self.point(o.p), q: self.q.mul(o.q) } }
    #[inline]
    pub fn inverse(&self) -> Iso {
        let qi = self.q.conj();
        Iso { p: -qi.rotate(self.p), q: qi }
    }
    pub fn from_slice(s: &[f64]) -> Iso {
        Iso { p: v3(s[0], s[1], s[2]), q: Quat { x: s[3], y: s[4], z: s[5], w: s[6] }.normalized() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Aabb {
    pub min: V3,
    pub max: V3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb { min: V3::splat_const(f64::INFINITY), max: V3::splat_const(f64::NEG_INFINITY) };
    #[inline(always)]
    pub fn new(min: V3, max: V3) -> Aabb { Aabb { min, max } }
    #[inline(always)]
    pub fn around(c: V3, h: V3) -> Aabb { Aabb { min: c - h, max: c + h } }
    #[inline(always)]
    pub fn union(self, o: Aabb) -> Aabb { Aabb { min: self.min.min(o.min), max: self.max.max(o.max) } }
    #[inline(always)]
    pub fn grow(self, m: f64) -> Aabb { Aabb { min: self.min - V3::splat(m), max: self.max + V3::splat(m) } }
    #[inline(always)]
    pub fn include(self, p: V3) -> Aabb { Aabb { min: self.min.min(p), max: self.max.max(p) } }
    #[inline(always)]
    pub fn overlaps(&self, o: &Aabb) -> bool {
        self.min.x <= o.max.x && o.min.x <= self.max.x && self.min.y <= o.max.y && o.min.y <= self.max.y
            && self.min.z <= o.max.z && o.min.z <= self.max.z
    }
    #[inline(always)]
    pub fn contains(&self, o: &Aabb) -> bool {
        self.min.x <= o.min.x && self.min.y <= o.min.y && self.min.z <= o.min.z
            && o.max.x <= self.max.x && o.max.y <= self.max.y && o.max.z <= self.max.z
    }
    #[inline(always)]
    pub fn center(&self) -> V3 { (self.min + self.max) * 0.5 }
    #[inline(always)]
    pub fn half(&self) -> V3 { (self.max - self.min) * 0.5 }
    #[inline]
    pub fn area(&self) -> f64 {
        let d = self.max - self.min;
        if d.x < 0.0 { return 0.0; }
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }
    /// The box scaled by k (every component > 0).
    #[inline(always)]
    pub fn scaled(&self, k: V3) -> Aabb { Aabb { min: self.min.mul_elem(k), max: self.max.mul_elem(k) } }
    /// The box divided by k (every component > 0): a scaled frame's box in the unscaled frame.
    #[inline(always)]
    pub fn unscaled(&self, k: V3) -> Aabb { Aabb { min: self.min.div_elem(k), max: self.max.div_elem(k) } }
    /// The box of a local box under a pose.
    #[inline]
    pub fn transformed(&self, iso: &Iso) -> Aabb {
        let c = iso.point(self.center());
        let [a, b, d] = iso.q.mat();
        let h = self.half();
        let e = a.abs() * h.x + b.abs() * h.y + d.abs() * h.z;
        Aabb::around(c, e)
    }
    /// Slab test: entry and exit t of o + t d within [0, tmax], or None.
    #[inline]
    pub fn ray(&self, o: V3, inv: V3, tmax: f64) -> Option<(f64, f64)> {
        let t1 = (self.min - o).mul_elem(inv);
        let t2 = (self.max - o).mul_elem(inv);
        let tn = t1.min(t2).max_elem();
        let tf = t1.max(t2).min_elem();
        let tn = fmax(tn, 0.0);
        let tf = fmin(tf, tmax);
        if tn <= tf { Some((tn, tf)) } else { None }
    }
}

impl V3 {
    pub const fn splat_const(s: f64) -> V3 { v3(s, s, s) }
}

/// Reciprocal of a ray direction with zero components nudged to +-1e-300 (finite, huge),
/// so slab tests never form 0 * inf.
#[inline]
pub fn safe_inv(d: V3) -> V3 {
    #[inline(always)]
    fn r(x: f64) -> f64 {
        let x = if x.abs() < 1e-300 { if x.is_sign_negative() { -1e-300 } else { 1e-300 } } else { x };
        1.0 / x
    }
    v3(r(d.x), r(d.y), r(d.z))
}

/// atan2(y, x) for y >= 0 (an angle in [0, pi]) from + - * / only, so every platform gets the same
/// bits (no libm). Absolute error under 1e-12: for weights (pseudo-normals), not for trigonometry.
pub fn angle(y: f64, x: f64) -> f64 {
    const PI: f64 = core::f64::consts::PI;
    const HALF: f64 = core::f64::consts::FRAC_PI_2;
    if !(y >= 0.0) || !(x == x) { return 0.0; }
    if y == 0.0 { return if x < 0.0 { PI } else { 0.0 }; }
    let ax = x.abs();
    let a = if y <= ax { atan01(y / ax) } else { HALF - atan01(ax / y) };
    if x < 0.0 { PI - a } else { a }
}

/// atan(z), z in [0, 1]: reduced by pi/6 past tan(pi/12), then the odd series to z^17.
fn atan01(z: f64) -> f64 {
    const S3: f64 = 1.7320508075688772;
    const T12: f64 = 0.2679491924311227;
    let (base, z) = if z > T12 { (core::f64::consts::FRAC_PI_6, (z * S3 - 1.0) / (z + S3)) } else { (0.0, z) };
    let z2 = z * z;
    let mut s = 1.0 / 17.0;
    for k in [15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        let c = if (k as i32 / 2) % 2 == 0 { 1.0 / k } else { -1.0 / k };
        s = c + z2 * s;
    }
    base + z * (1.0 + z2 * s)
}

// ---------------------------------------------------------------------------------------------
// f32 outward rounding (BVH bounds are f32, relative to a world origin)

#[inline]
pub fn f32_down(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) > x { next_down32(f) } else { f }
}
#[inline]
pub fn f32_up(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) < x { next_up32(f) } else { f }
}
#[inline]
pub fn next_up32(f: f32) -> f32 {
    if f.is_nan() || f == f32::INFINITY { return f; }
    if f == 0.0 { return f32::from_bits(1); }
    let b = f.to_bits();
    f32::from_bits(if f > 0.0 { b + 1 } else { b - 1 })
}
#[inline]
pub fn next_down32(f: f32) -> f32 { -next_up32(-f) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rounding_is_outward() {
        for &x in &[0.1, -0.1, 1e6 + 0.3, -1e6 - 0.3, 0.0, 3.0, 1e-40, -1e-40] {
            assert!((f32_down(x) as f64) <= x && (f32_up(x) as f64) >= x, "{x}");
        }
    }
    #[test]
    fn angle_matches_atan2() {
        let mut x = -1.0f64;
        while x <= 1.0 {
            for &y in &[0.0, 1e-9, 0.01, 0.3, 0.7, 1.0, 5.0] {
                let a = angle(y, x);
                assert!((a - y.atan2(x)).abs() < 1e-11, "{y} {x}: {a} vs {}", y.atan2(x));
            }
            x += 0.0137;
        }
    }
    #[test]
    fn basis_is_orthonormal() {
        for &n in &[V3::Z, -V3::Z, V3::X, v3(0.3, -0.4, -0.866).norm_or(V3::Y)] {
            let (a, b) = n.basis();
            assert!((a.len() - 1.0).abs() < 1e-12 && (b.len() - 1.0).abs() < 1e-12);
            assert!(a.dot(n).abs() < 1e-12 && b.dot(n).abs() < 1e-12 && a.dot(b).abs() < 1e-12);
            assert!((a.cross(b) - n).len() < 1e-12);
        }
    }
}
