//! A humanoid test rig with game-rig proportions (Rigify-like, 1.8 m, +y up, facing +z, bones run
//! along +y in their own frames) and a hand of finger bones the solver doesn't move, so the bone
//! count is what a real character has. Used by tests and the native bench.

use std::rc::Rc;

use crate::math::{v3, Quat, V3};
use crate::skel::{Kind, Skeleton};

pub struct Humanoid {
    pub skel: Rc<Skeleton>,
    /// Bind-pose local positions + rotations, 7 f64 per bone.
    pub locals: Vec<f64>,
    pub hips: usize, pub spine: [usize; 3], pub neck: usize, pub head: usize,
    pub shoulder: [usize; 2], pub upper: [usize; 2], pub fore: [usize; 2], pub hand: [usize; 2],
    pub thigh: [usize; 2], pub shin: [usize; 2], pub foot: [usize; 2],
}

/// Rotation taking +y to `d`.
fn aim_y(d: V3) -> Quat {
    let d = d.norm_or(V3::Y);
    let ax = V3::Y.cross(d);
    let s = ax.len();
    if s < 1e-9 { return if d.y > 0.0 { Quat::IDENTITY } else { Quat::exp(V3::Z * std::f64::consts::PI) }; }
    Quat::exp(ax * (s.atan2(V3::Y.dot(d)) / s))
}

pub fn humanoid(with_limits: bool) -> Humanoid {
    let mut parent: Vec<i32> = Vec::new();
    let mut world: Vec<(V3, Quat)> = Vec::new();
    // each bone: parent, world head position, world direction it runs along
    let mut add = |p: i32, at: V3, dir: V3| -> usize {
        parent.push(p);
        world.push((at, aim_y(dir)));
        parent.len() - 1
    };
    let root = add(-1, V3::ZERO, V3::Y);
    let hips = add(root as i32, v3(0.0, 0.95, 0.0), V3::Y);
    let s1 = add(hips as i32, v3(0.0, 1.05, 0.0), V3::Y);
    let s2 = add(s1 as i32, v3(0.0, 1.18, 0.0), V3::Y);
    let s3 = add(s2 as i32, v3(0.0, 1.32, 0.0), V3::Y);
    let neck = add(s3 as i32, v3(0.0, 1.50, 0.0), V3::Y);
    let head = add(neck as i32, v3(0.0, 1.60, 0.02), V3::Y);
    let mut shoulder = [0; 2]; let mut upper = [0; 2]; let mut fore = [0; 2]; let mut hand = [0; 2];
    let mut thigh = [0; 2]; let mut shin = [0; 2]; let mut foot = [0; 2];
    for (i, sx) in [1.0f64, -1.0].iter().enumerate() {
        let sh = add(s3 as i32, v3(0.03 * sx, 1.45, 0.0), v3(*sx, 0.0, 0.0));
        let up = add(sh as i32, v3(0.18 * sx, 1.43, -0.02), v3(0.15 * sx, -1.0, 0.0));
        let fo = add(up as i32, v3(0.22 * sx, 1.15, -0.02), v3(0.05 * sx, -1.0, 0.08));
        let ha = add(fo as i32, v3(0.235 * sx, 0.89, 0.0), v3(0.0, -1.0, 0.0));
        // five fingers x three phalanges, not driven by IK
        for f in 0..5 {
            let mut p = ha as i32;
            let x = 0.235 * sx + 0.01 * sx;
            let z = -0.03 + 0.015 * f as f64;
            for k in 0..3 {
                p = add(p, v3(x, 0.80 - 0.03 * k as f64, z), v3(0.0, -1.0, 0.0)) as i32;
            }
        }
        let th = add(hips as i32, v3(0.10 * sx, 0.95, 0.0), v3(0.0, -1.0, 0.02));
        let sn = add(th as i32, v3(0.10 * sx, 0.52, 0.01), v3(0.0, -1.0, -0.03));
        let ft = add(sn as i32, v3(0.10 * sx, 0.09, 0.0), v3(0.0, -0.3, 1.0));
        let _toe = add(ft as i32, v3(0.10 * sx, 0.02, 0.14), v3(0.0, 0.0, 1.0));
        shoulder[i] = sh; upper[i] = up; fore[i] = fo; hand[i] = ha; thigh[i] = th; shin[i] = sn; foot[i] = ft;
    }
    // locals from world
    let nb = parent.len();
    let mut locals = vec![0.0; nb * 7];
    let mut bind = Vec::with_capacity(nb);
    for i in 0..nb {
        let (p, q) = world[i];
        let (lp, lq) = if parent[i] >= 0 {
            let (pp, pq) = world[parent[i] as usize];
            (pq.inv_rotate(p - pp), pq.conj().mul(q))
        } else { (p, q) };
        locals[i * 7..i * 7 + 7].copy_from_slice(&[lp.x, lp.y, lp.z, lq.x, lq.y, lq.z, lq.w]);
        bind.push(lq);
    }
    let mut sk = Skeleton::new(parent, bind).unwrap();
    let l = with_limits;
    let deg = |d: f64| d.to_radians();
    sk.add_joint(hips, Kind::Free, V3::X, V3::Y, [0.0; 2], [0.0; 2], [0.0; 2], false, 3.0).unwrap();
    for &s in &[s1, s2, s3] {
        sk.add_joint(s, Kind::Ball, V3::X, V3::Y, [-deg(20.0), deg(20.0)], [0.0; 2], [deg(25.0), deg(15.0)], l, 1.0).unwrap();
    }
    sk.add_joint(neck, Kind::Ball, V3::X, V3::Y, [-deg(40.0), deg(40.0)], [0.0; 2], [deg(30.0), deg(25.0)], l, 0.5).unwrap();
    sk.add_joint(head, Kind::Ball, V3::X, V3::Y, [-deg(40.0), deg(40.0)], [0.0; 2], [deg(30.0), deg(25.0)], l, 0.5).unwrap();
    for i in 0..2 {
        sk.add_joint(shoulder[i], Kind::Ball, V3::X, V3::Y, [-deg(10.0), deg(10.0)], [0.0; 2], [deg(15.0), deg(15.0)], l, 2.0).unwrap();
        sk.add_joint(upper[i], Kind::Ball, V3::X, V3::Y, [-deg(80.0), deg(80.0)], [0.0; 2], [deg(120.0), deg(100.0)], l, 0.2).unwrap();
        sk.add_joint(fore[i], Kind::HingeTwist, V3::X, V3::Y, [0.0, deg(145.0)], [-deg(20.0), deg(150.0)], [0.0; 2], l, 0.1).unwrap();
        sk.add_joint(hand[i], Kind::Ball, V3::Z, V3::Y, [-deg(10.0), deg(10.0)], [0.0; 2], [deg(70.0), deg(30.0)], l, 0.2).unwrap();
        sk.add_joint(thigh[i], Kind::Ball, V3::X, V3::Y, [-deg(40.0), deg(40.0)], [0.0; 2], [deg(110.0), deg(45.0)], l, 0.3).unwrap();
        sk.add_joint(shin[i], Kind::Hinge, V3::X, V3::Y, [0.0, deg(150.0)], [0.0; 2], [0.0; 2], l, 0.2).unwrap();
        sk.add_joint(foot[i], Kind::Ball, V3::X, V3::Y, [-deg(15.0), deg(15.0)], [0.0; 2], [deg(45.0), deg(25.0)], l, 0.3).unwrap();
    }
    // self-contact spheres: torso column (mask 1), forearms + hands (mask 2), feet (mask 4)
    let t0 = sk.add_sphere(s1, v3(0.0, 0.05, 0.0), 0.14, 1).unwrap();
    let t1 = sk.add_sphere(s3, v3(0.0, 0.05, 0.0), 0.15, 1).unwrap();
    let hd = sk.add_sphere(head, v3(0.0, 0.10, 0.0), 0.11, 1).unwrap();
    for i in 0..2 {
        let f = sk.add_sphere(fore[i], v3(0.0, 0.15, 0.0), 0.045, 2).unwrap();
        let h = sk.add_sphere(hand[i], v3(0.0, 0.08, 0.0), 0.05, 2).unwrap();
        sk.add_sphere(foot[i], v3(0.0, 0.05, 0.0), 0.05, 4).unwrap();
        for &t in &[t0, t1, hd] { sk.add_pair(f, t).unwrap(); sk.add_pair(h, t).unwrap(); }
    }
    sk.finalize().unwrap();
    Humanoid { skel: Rc::new(sk), locals, hips, spine: [s1, s2, s3], neck, head, shoulder, upper, fore, hand, thigh, shin, foot }
}
