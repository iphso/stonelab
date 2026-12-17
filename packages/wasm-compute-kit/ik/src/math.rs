//! Minimal f64 vectors and quaternions (the solver works in f64; callers hand it poses relative
//! to the character, so magnitudes stay small).

use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 { pub x: f64, pub y: f64, pub z: f64 }

#[inline(always)]
pub const fn v3(x: f64, y: f64, z: f64) -> V3 { V3 { x, y, z } }

impl V3 {
    pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
    pub const X: V3 = v3(1.0, 0.0, 0.0);
    pub const Y: V3 = v3(0.0, 1.0, 0.0);
    pub const Z: V3 = v3(0.0, 0.0, 1.0);
    #[inline(always)] pub fn dot(self, o: V3) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline(always)]
    pub fn cross(self, o: V3) -> V3 { v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x) }
    #[inline(always)] pub fn len2(self) -> f64 { self.dot(self) }
    #[inline(always)] pub fn len(self) -> f64 { self.len2().sqrt() }
    #[inline]
    pub fn norm_or(self, f: V3) -> V3 { let l = self.len(); if l > 1e-300 { self * (1.0 / l) } else { f } }
    #[inline(always)] pub fn get(self, i: usize) -> f64 { match i { 0 => self.x, 1 => self.y, _ => self.z } }
    /// Two unit vectors completing self (unit) to an orthonormal basis.
    pub fn basis(self) -> (V3, V3) {
        let a = if self.x.abs() < 0.57 { V3::X } else if self.y.abs() < 0.57 { V3::Y } else { V3::Z };
        let b1 = self.cross(a).norm_or(V3::X);
        (b1, self.cross(b1))
    }
    pub fn from(s: &[f64]) -> V3 { v3(s[0], s[1], s[2]) }
}

impl Add for V3 { type Output = V3; #[inline(always)] fn add(self, o: V3) -> V3 { v3(self.x + o.x, self.y + o.y, self.z + o.z) } }
impl Sub for V3 { type Output = V3; #[inline(always)] fn sub(self, o: V3) -> V3 { v3(self.x - o.x, self.y - o.y, self.z - o.z) } }
impl Neg for V3 { type Output = V3; #[inline(always)] fn neg(self) -> V3 { v3(-self.x, -self.y, -self.z) } }
impl Mul<f64> for V3 { type Output = V3; #[inline(always)] fn mul(self, s: f64) -> V3 { v3(self.x * s, self.y * s, self.z * s) } }
impl AddAssign for V3 { #[inline(always)] fn add_assign(&mut self, o: V3) { *self = *self + o; } }
impl SubAssign for V3 { #[inline(always)] fn sub_assign(&mut self, o: V3) { *self = *self - o; } }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat { pub x: f64, pub y: f64, pub z: f64, pub w: f64 }

impl Default for Quat { fn default() -> Self { Quat::IDENTITY } }

impl Quat {
    pub const IDENTITY: Quat = Quat { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };
    #[inline(always)] pub fn xyz(self) -> V3 { v3(self.x, self.y, self.z) }
    #[inline(always)] pub fn conj(self) -> Quat { Quat { x: -self.x, y: -self.y, z: -self.z, w: self.w } }
    pub fn normalized(self) -> Quat {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if l > 1e-300 { let s = 1.0 / l; Quat { x: self.x * s, y: self.y * s, z: self.z * s, w: self.w * s } } else { Quat::IDENTITY }
    }
    #[inline]
    pub fn mul(self, o: Quat) -> Quat {
        Quat {
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        }
    }
    #[inline]
    pub fn rotate(self, v: V3) -> V3 {
        let u = self.xyz();
        let t = u.cross(v) * 2.0;
        v + t * self.w + u.cross(t)
    }
    #[inline] pub fn inv_rotate(self, v: V3) -> V3 { self.conj().rotate(v) }
    /// Rotation by the rotation vector r (axis * angle).
    pub fn exp(r: V3) -> Quat {
        let th = r.len();
        if th < 1e-9 { return Quat { x: 0.5 * r.x, y: 0.5 * r.y, z: 0.5 * r.z, w: 1.0 }.normalized(); }
        let s = (0.5 * th).sin() / th;
        Quat { x: r.x * s, y: r.y * s, z: r.z * s, w: (0.5 * th).cos() }
    }
    /// The rotation vector of the shortest rotation equal to self.
    pub fn log(self) -> V3 {
        let (u, w) = if self.w < 0.0 { (-self.xyz(), -self.w) } else { (self.xyz(), self.w) };
        let s = u.len();
        if s < 1e-12 { return u * 2.0; }
        u * (2.0 * s.atan2(w) / s)
    }
    /// Signed angle of self's twist about unit axis t, in (-pi, pi].
    pub fn twist_angle(self, t: V3) -> f64 {
        let (p, w) = (self.xyz().dot(t), self.w);
        let (p, w) = if w < 0.0 { (-p, -w) } else { (p, w) };
        2.0 * p.atan2(w)
    }
    /// self = swing * twist with twist about unit axis t; returns (swing, twist).
    pub fn swing_twist(self, t: V3) -> (Quat, Quat) {
        let p = t * self.xyz().dot(t);
        let tw = Quat { x: p.x, y: p.y, z: p.z, w: self.w };
        let n2 = p.len2() + self.w * self.w;
        let tw = if n2 < 1e-24 { Quat::IDENTITY } else { tw.normalized() };
        (self.mul(tw.conj()), tw)
    }
    pub fn from(s: &[f64]) -> Quat { Quat { x: s[0], y: s[1], z: s[2], w: s[3] } }
}
