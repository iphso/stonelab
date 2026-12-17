//! Kinematic character controller (Rapier's KinematicCharacterController, in three passes):
//!
//! 1. Horizontal: sweep the shape along the desired motion's horizontal part; slide along what
//!    it hits (a walkable slope's plane turns the motion uphill: climbing), and step up
//!    obstacles no taller than `step_height` (up, across, down -- kept only if it lands on
//!    walkable ground at least `step_width` further on).
//! 2. Vertical: sweep along the vertical part. Landing on walkable ground stops it (no creep
//!    down gentle slopes under gravity); a steep slope deflects it (sliding down).
//! 3. Snap: a character grounded last step and not moving up is pulled down onto ground within
//!    `snap` (stairs and slope crests without hopping).
//!
//! Every sweep stops `offset` short of contact (a skin), so the next sweep starts separated.
//! Deterministic like the rest: a fixed number of sweeps, in the same order.

use crate::gjk;
use crate::math::{Iso, V3};
use crate::shape::Inst;
use crate::world::{Filter, World, NONE};

#[derive(Clone, Copy, Debug)]
pub struct CharacterOptions {
    pub up: V3,
    /// Skin: sweeps stop this far from contact (m).
    pub offset: f64,
    /// cos of the steepest walkable slope.
    pub climb_cos: f64,
    pub step_height: f64,
    pub step_width: f64,
    pub snap: f64,
    /// Sweeps per pass.
    pub iterations: u32,
}

impl Default for CharacterOptions {
    fn default() -> Self {
        CharacterOptions { up: V3::Y, offset: 0.01, climb_cos: core::f64::consts::FRAC_1_SQRT_2 /* 45 degrees */, step_height: 0.3, step_width: 0.2, snap: 0.3, iterations: 4 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Moved {
    pub translation: V3,
    pub grounded: bool,
    /// The ground's normal and collider (NONE when airborne).
    pub ground_n: V3,
    pub ground: u32,
    /// Sweeps that hit something.
    pub hits: u32,
    pub stepped: bool,
}

impl World {
    /// Move shape `s` from `pose` by `desired` (world m), sliding, stepping and snapping.
    /// `was_grounded`: last step's `grounded` (snap only applies to grounded characters).
    pub fn move_character<'s>(&self, s: impl Into<Inst<'s>>, pose: &Iso, desired: V3, o: &CharacterOptions, f: &Filter, was_grounded: bool) -> Moved {
        let s: Inst = s.into();
        let up = o.up;
        let mut out = Moved { ground: NONE, ..Moved::default() };
        let mut p = *pose;
        let vy = desired.dot(up);
        let horiz = desired - up * vy;

        // a character starting inside something is first pushed out of it
        p.p += self.depenetrate(s, &p, o, f);

        // 1. horizontal: slide and step
        let mut rem = horiz;
        for _ in 0..o.iterations {
            if rem.len2() < 1e-18 { break; }
            let Some((idx, h)) = self.cast_shape(s, &p, rem, 1.0, o.offset, f) else { p.p += rem; break };
            out.hits += 1;
            let adv = rem * h.t;
            p.p += adv;
            rem = rem - adv;
            let ny = h.n.dot(up);
            if ny >= o.climb_cos {
                out.grounded = true;
                out.ground_n = h.n;
                out.ground = idx;
            } else if o.step_height > 0.0 && (was_grounded || out.grounded) && ny < 0.5 {
                if let Some((np, used)) = self.step_up(s, &p, rem, o, f) {
                    p = np;
                    rem = rem - used;
                    out.stepped = true;
                    out.grounded = true;
                    continue;
                }
            }
            // slide: drop the part of the motion into the surface
            let into = rem.dot(h.n);
            if into < 0.0 { rem = rem - h.n * into; }
            // a steep surface never lifts a walk: keep sliding along it level
            if ny < o.climb_cos {
                let u = rem.dot(up);
                if u > 0.0 { rem = rem - up * u; }
            }
        }

        // 2. vertical
        let mut rem = up * vy;
        for _ in 0..o.iterations {
            if rem.len2() < 1e-18 { break; }
            let Some((idx, h)) = self.cast_shape(s, &p, rem, 1.0, o.offset, f) else { p.p += rem; break };
            out.hits += 1;
            let adv = rem * h.t;
            p.p += adv;
            rem = rem - adv;
            let ny = h.n.dot(up);
            if vy < 0.0 && ny >= o.climb_cos {
                out.grounded = true;
                out.ground_n = h.n;
                out.ground = idx;
                break;
            }
            let into = rem.dot(h.n);
            if into < 0.0 { rem = rem - h.n * into; }
        }

        // 3. snap down, then a short probe for grounded-ness
        if !out.grounded && vy <= 0.0 {
            let reach = if was_grounded { o.snap } else { 0.0 } + 2.0 * o.offset;
            if let Some((idx, h)) = self.cast_shape(s, &p, up * -reach, 1.0, o.offset, f) {
                if h.n.dot(up) >= o.climb_cos {
                    if was_grounded { p.p += up * (-reach * h.t); }
                    out.grounded = was_grounded || h.t * reach <= 2.0 * o.offset;
                    if out.grounded { out.ground_n = h.n; out.ground = idx; }
                }
            }
        }
        out.translation = p.p - pose.p;
        out
    }

    /// Up by at most step_height, across by the remaining motion, down onto walkable ground.
    /// Returns the landed pose and the horizontal motion it used.
    fn step_up(&self, s: Inst, p: &Iso, rem: V3, o: &CharacterOptions, f: &Filter) -> Option<(Iso, V3)> {
        let up = o.up;
        let len = rem.len();
        if len < 1e-9 { return None; }
        // try at least step_width across, so a character pressing into a ledge climbs it
        let across = if len < o.step_width { rem * (o.step_width / len) } else { rem };
        let lift = up * o.step_height;
        let t_up = self.cast_shape(s, p, lift, 1.0, o.offset, f).map_or(1.0, |h| h.1.t);
        let h_up = o.step_height * t_up;
        if h_up < 1e-4 { return None; }
        let mut q = *p;
        q.p += up * h_up;
        let t_across = self.cast_shape(s, &q, across, 1.0, o.offset, f).map_or(1.0, |h| h.1.t);
        let moved = across * t_across;
        if moved.len() < o.step_width.min(len) * 0.5 { return None; }
        q.p += moved;
        let down = up * -(h_up + o.offset * 2.0);
        let (_, land) = self.cast_shape(s, &q, down, 1.0, o.offset, f)?;
        if land.n.dot(up) < o.climb_cos { return None; }
        q.p += down * land.t;
        // never step down below where we started (that is a fall, not a step)
        if (q.p - p.p).dot(up) < -1e-6 { return None; }
        let used = if len < o.step_width { rem } else { moved };
        Some((q, used))
    }

    /// Push a shape out of whatever it starts inside (up to a few colliders deep).
    fn depenetrate(&self, s: Inst, p: &Iso, o: &CharacterOptions, f: &Filter) -> V3 {
        let mut push = V3::ZERO;
        let mut q = *p;
        for _ in 0..4 {
            let mut hit = Vec::new();
            self.intersect_shape(s, &q, f, &mut hit);
            let mut deepest: Option<(f64, V3)> = None;
            for idx in hit {
                let c = &self.cols[idx as usize];
                let Some(cs) = self.inst(idx) else { continue };
                if let Some(cl) = gjk::closest(s, &q, cs, &c.pose, 0.0) {
                    if cl.dist < 0.0 && deepest.map_or(true, |d| cl.dist < d.0) { deepest = Some((cl.dist, cl.n)); }
                }
            }
            let Some((d, n)) = deepest else { break };
            let dp = n * (-d + o.offset);
            q.p += dp;
            push += dp;
        }
        push
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{v3, Quat};
    use crate::shape::{HeightField, Shape};
    use crate::world::{Groups, F_STATIC};

    const HH: f64 = 0.5;
    const R: f64 = 0.3;

    /// Floor top at y = 0; a capsule character standing on it.
    fn floor() -> (World, u32) {
        let mut w = World::new(V3::ZERO);
        let fl = w.add_shape(Shape::Cuboid { h: v3(50.0, 0.5, 50.0) });
        w.add(fl, Iso::at(v3(0.0, -0.5, 0.0)), Groups::ALL, F_STATIC, 0).unwrap();
        let c = w.add_shape(Shape::Capsule { hh: HH, r: R });
        (w, c)
    }
    fn stand(y: f64) -> f64 { y + HH + R + 0.01 }

    fn walk(w: &mut World, c: u32, mut p: Iso, step: V3, n: usize) -> (Iso, Moved) {
        let o = CharacterOptions::default();
        let mut g = true;
        let mut last = Moved::default();
        for _ in 0..n {
            w.update();
            last = w.move_character(w.shape(c).unwrap(), &p, step, &o, &Filter::default(), g);
            p.p += last.translation;
            g = last.grounded;
        }
        (p, last)
    }

    #[test]
    fn walks_level_and_stays_grounded() {
        let (mut w, c) = floor();
        let (p, m) = walk(&mut w, c, Iso::at(v3(0.0, stand(0.0), 0.0)), v3(0.1, -0.05, 0.0), 50);
        assert!((p.p.x - 5.0).abs() < 1e-6, "{:?}", p.p);
        assert!((p.p.y - stand(0.0)).abs() < 0.011, "{:?}", p.p);
        assert!(m.grounded);
    }

    #[test]
    fn stops_at_walls_and_slides_along_them() {
        let (mut w, c) = floor();
        let wall = w.add_shape(Shape::Cuboid { h: v3(0.5, 3.0, 20.0) });
        w.add(wall, Iso::at(v3(3.5, 3.0, 0.0)), Groups::ALL, F_STATIC, 0).unwrap();
        let (p, _) = walk(&mut w, c, Iso::at(v3(0.0, stand(0.0), 0.0)), v3(0.1, -0.05, 0.1), 60);
        assert!(p.p.x < 3.0 - R + 1e-6 && p.p.x > 3.0 - R - 0.03, "{:?}", p.p);
        assert!(p.p.z > 5.9, "slid along the wall: {:?}", p.p);
    }

    #[test]
    fn steps_up_low_ledges_not_high_ones() {
        for &(h, climbs) in &[(0.2, true), (0.6, false)] {
            let (mut w, c) = floor();
            let ledge = w.add_shape(Shape::Cuboid { h: v3(5.0, h / 2.0, 5.0) });
            w.add(ledge, Iso::at(v3(7.0, h / 2.0, 0.0)), Groups::ALL, F_STATIC, 0).unwrap();
            let (p, _) = walk(&mut w, c, Iso::at(v3(0.0, stand(0.0), 0.0)), v3(0.1, -0.05, 0.0), 60);
            if climbs {
                assert!(p.p.x > 5.5 && (p.p.y - stand(h)).abs() < 0.02, "h {h}: {:?}", p.p);
            } else {
                assert!(p.p.x < 2.0 && (p.p.y - stand(0.0)).abs() < 0.02, "h {h}: {:?}", p.p);
            }
        }
    }

    #[test]
    fn climbs_gentle_ramps_not_steep_ones() {
        for &(deg, climbs) in &[(25.0f64, true), (60.0, false)] {
            let (mut w, c) = floor();
            let a = deg.to_radians();
            let ramp = w.add_shape(Shape::Cuboid { h: v3(10.0, 0.5, 5.0) });
            // tilted about z, its top surface rising along +x from about x = 2
            let q = Quat { x: 0.0, y: 0.0, z: (a / 2.0).sin(), w: (a / 2.0).cos() };
            let c0 = v3(2.0 + 10.0 * a.cos() + 0.5 * a.sin(), 10.0 * a.sin() - 0.5 * a.cos(), 0.0);
            w.add(ramp, Iso::new(c0, q), Groups::ALL, F_STATIC, 0).unwrap();
            let (p, m) = walk(&mut w, c, Iso::at(v3(0.0, stand(0.0), 0.0)), v3(0.1, -0.05, 0.0), 60);
            if climbs {
                assert!(p.p.x > 5.0 && p.p.y > stand(0.0) + 1.0 && m.grounded, "{deg}: {:?}", p.p);
            } else {
                assert!(p.p.y < stand(0.0) + 0.35, "{deg}: {:?}", p.p);
            }
        }
    }

    #[test]
    fn snaps_down_stairs_and_follows_terrain() {
        // stairs down: 0.2 m treads every 1 m
        let (mut w, c) = floor();
        let stair = w.add_shape(Shape::Cuboid { h: v3(0.5, 2.0, 5.0) });
        for k in 0..5 { w.add(stair, Iso::at(v3(k as f64 + 0.5, -2.0 + 1.0 - 0.2 * k as f64, 0.0)), Groups::ALL, F_STATIC, 0).unwrap(); }
        let o = CharacterOptions::default();
        let mut p = Iso::at(v3(0.3, stand(1.0), 0.0));
        let mut g = true;
        let mut airborne = 0;
        for _ in 0..40 {
            w.update();
            let m = w.move_character(w.shape(c).unwrap(), &p, v3(0.1, -0.05, 0.0), &o, &Filter::default(), g);
            p.p += m.translation;
            g = m.grounded;
            if !g { airborne += 1; }
        }
        assert_eq!(airborne, 0, "{:?}", p.p);

        // rolling height field
        let (nx, nz) = (101u32, 101u32);
        let mut h = Vec::new();
        for j in 0..nz { for i in 0..nx { h.push((((i as f32) * 0.08).sin() + ((j as f32) * 0.05).cos()) * 1.5); } }
        let hf = HeightField::new(nx, nz, 1.0, 1.0, h);
        let mut w = World::new(V3::ZERO);
        let s = w.add_shape(Shape::HeightField(Box::new(hf)));
        w.add(s, Iso::IDENTITY, Groups::ALL, F_STATIC, 0).unwrap();
        let c = w.add_shape(Shape::Capsule { hh: HH, r: R });
        let Shape::HeightField(f) = w.shape(s).unwrap() else { unreachable!() };
        let y0 = f.height(10.0, 10.0);
        let mut p = Iso::at(v3(10.0, y0 + HH + R + 0.05, 10.0));
        let mut g = false;
        for k in 0..400 {
            w.update();
            let m = w.move_character(w.shape(c).unwrap(), &p, v3(0.15, -0.1, 0.1), &o, &Filter::default(), g);
            p.p += m.translation;
            g = m.grounded;
            let Shape::HeightField(f) = w.shape(s).unwrap() else { unreachable!() };
            let ground = f.height(p.p.x, p.p.z);
            assert!(p.p.y - (HH + R) > ground - 0.05, "sank at {k}: {:?} ground {ground}", p.p);
            if k > 5 { assert!(g, "airborne at {k}: {:?}", p.p); }
        }
    }
}
