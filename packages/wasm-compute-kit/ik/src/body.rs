//! One character's solver state: the animated pose (set every frame), the IK offset on top of
//! it (kept across frames: that is the warm start), forward kinematics, and the solve.
//!
//! Each frame: `set_pose` with what the animation produced, then `solve` with this frame's task
//! records. The offset `delta` starts from last frame's, so one or two steps track a moving target;
//! the posture task relaxes it back toward the animation when tasks go away.
//!
//! Step: linearize every task at the current pose, build P = sum w^2 J'J + posture + damping and
//! the screened inequality rows (joint limits near their bound, sphere pairs near contact, planes),
//! solve the elastic QP (qp.rs), take the step, and back off by halves if the merit rose.

use std::collections::HashMap;
use std::rc::Rc;

use crate::math::{v3, Quat, V3};
use crate::qp::{self, Row, Scratch};
use crate::skel::{Kind, Skeleton};

pub const REC: usize = 20;

pub mod kind {
    pub const POINT: u32 = 0;
    pub const ORIENT: u32 = 1;
    pub const POSE: u32 = 2;
    pub const AIM_AT: u32 = 3;
    pub const AIM_DIR: u32 = 4;
    pub const PLANE: u32 = 5;
    pub const REL: u32 = 6;
}

/// A task or per-frame constraint, as REC f64s:
///  0 kind, 1 bone, 2 w (position weight), 3 wr (rotation weight), 4 gain (0 -> 1),
///  5..8 l (bone-local point), 8..11 d (bone-local dir / second bone's local point),
///  11..14 t (target point / dir / plane normal), 14..18 q (target / relative rotation),
///  18 aux (plane offset / second bone), 19 mask (plane: sphere mask).
#[derive(Clone, Copy, Debug)]
pub struct Rec { pub kind: u32, pub bone: usize, pub w: f64, pub wr: f64, pub gain: f64, pub l: V3, pub d: V3, pub t: V3, pub q: Quat, pub aux: f64, pub mask: u32 }

impl Rec {
    pub fn from(s: &[f64]) -> Rec {
        Rec { kind: s[0] as u32, bone: s[1] as usize, w: s[2], wr: s[3], gain: if s[4] > 0.0 { s[4] } else { 1.0 },
              l: V3::from(&s[5..8]), d: V3::from(&s[8..11]), t: V3::from(&s[11..14]), q: Quat::from(&s[14..18]).normalized(),
              aux: s[18], mask: s[19] as u32 }
    }
    pub fn to(&self, s: &mut [f64]) {
        s[0] = self.kind as f64; s[1] = self.bone as f64; s[2] = self.w; s[3] = self.wr; s[4] = self.gain;
        s[5] = self.l.x; s[6] = self.l.y; s[7] = self.l.z; s[8] = self.d.x; s[9] = self.d.y; s[10] = self.d.z;
        s[11] = self.t.x; s[12] = self.t.y; s[13] = self.t.z; s[14] = self.q.x; s[15] = self.q.y; s[16] = self.q.z; s[17] = self.q.w;
        s[18] = self.aux; s[19] = self.mask as f64;
    }
    pub fn blank(kind: u32, bone: usize) -> Rec {
        Rec { kind, bone, w: 1.0, wr: 1.0, gain: 1.0, l: V3::ZERO, d: V3::ZERO, t: V3::ZERO, q: Quat::IDENTITY, aux: 0.0, mask: 0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub reg: f64,
    /// Smallest Levenberg-Marquardt damping (Marquardt: lm * diag(P)). The damping adapts: x8 on
    /// a rejected step, /3 on an accepted one, so unreachable or conflicting targets don't flail.
    pub damping: f64,
    /// Largest rotation any joint takes in one step (rad); the step is scaled down to fit.
    pub max_step: f64,
    pub limit_gain: f64,
    /// Rows are screened in only within this margin of their bound (rad for limits, length units
    /// for contacts).
    pub limit_margin: f64,
    pub contact_margin: f64,
    pub contact_gain: f64,
    pub penalty: f64,
    /// Fraction of the IK offset the posture task asks to undo per step.
    pub posture_gain: f64,
    /// Scale of every joint's stiffness^2 against the tasks (weights per unit length): small, so
    /// the posture only decides what the tasks leave free.
    pub posture_weight: f64,
    pub sweeps: u32,
    pub qp_tol: f64,
    /// Retries (each with 8x the damping) allowed when a step is rejected.
    pub halvings: u32,
    /// Violation (rad + length, summed) a step may add while it lowers the smooth cost.
    pub viol_tol: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params { reg: 1e-9, damping: 1e-5, max_step: 0.6, limit_gain: 0.9, limit_margin: 0.25, contact_margin: 0.05,
                 contact_gain: 0.9, penalty: 1e3, posture_gain: 0.15, posture_weight: 2e-4, sweeps: 30, qp_tol: 1e-10, halvings: 3, viol_tol: 2e-3 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats { pub cost0: f64, pub cost: f64, pub rows: u32, pub sweeps: u32, pub steps: u32, pub halvings: u32, pub max_v: f64, pub unconverged: u32, pub viol: f64 }

/// Sparse Jacobian of a 3-vector quantity: per column, d(quantity)/d(dof).
#[derive(Default)]
pub(crate) struct Jac { pub cols: Vec<u16>, pub vecs: Vec<V3> }

impl Jac {
    fn clear(&mut self) { self.cols.clear(); self.vecs.clear(); }
}

pub struct Body {
    pub skel: Rc<Skeleton>,
    pub params: Params,
    pub base_p: V3,
    pub base_q: Quat,
    pub anim_p: Vec<V3>,
    pub anim_q: Vec<Quat>,
    pub delta: Vec<Quat>,
    pub dtrans: Vec<V3>,
    /// Each joint's rotational dof axes (bone frame) at the last linearization. Fixed for every
    /// kind but HingeTwist, whose hinge, seen from the twisted bone, turns back by the twist.
    pub jaxes: Vec<[V3; 3]>,
    pub wp: Vec<V3>,
    pub wq: Vec<Quat>,
    pub stats: Stats,
    pub out: Vec<f64>,
    // scratch
    p: Vec<f64>,
    c: Vec<f64>,
    rows: Vec<Row>,
    nrows: usize,
    z: Vec<f64>,
    v: Vec<f64>,
    warm: HashMap<u32, f64>,
    qs: Scratch,
    ja: Jac,
    jb: Jac,
    jm: Jac,
    save_d: Vec<Quat>,
    save_t: Vec<V3>,
    task_err: f64,
    viol: f64,
    pw: Vec<f64>,
    lm: f64,
}

impl Body {
    pub fn new(skel: Rc<Skeleton>) -> Body {
        assert!(skel.is_finalized());
        let nb = skel.nbones();
        let nj = skel.joints.len();
        let n = skel.n;
        Body {
            params: Params::default(), base_p: V3::ZERO, base_q: Quat::IDENTITY,
            anim_p: vec![V3::ZERO; nb], anim_q: skel.bind.clone(), delta: vec![Quat::IDENTITY; nj], dtrans: vec![V3::ZERO; nj],
            jaxes: skel.joints.iter().map(|j| j.axes).collect(),
            wp: vec![V3::ZERO; nb], wq: vec![Quat::IDENTITY; nb], stats: Stats::default(), out: vec![0.0; nj * 7],
            p: vec![0.0; n * n], c: vec![0.0; n], rows: Vec::new(), nrows: 0, z: Vec::new(), v: Vec::new(), warm: HashMap::new(),
            qs: Scratch::new(), ja: Jac::default(), jb: Jac::default(), jm: Jac::default(), save_d: vec![Quat::IDENTITY; nj],
            save_t: vec![V3::ZERO; nj], task_err: 0.0, viol: 0.0, pw: Vec::new(), lm: 1e-5, skel,
        }
    }

    /// The animated pose: the skeleton root's parent frame, then every bone's local position and
    /// rotation (7 f64 per bone: px py pz qx qy qz qw).
    pub fn set_pose(&mut self, base: &[f64], locals: &[f64]) {
        self.base_p = V3::from(&base[0..3]);
        self.base_q = Quat::from(&base[3..7]).normalized();
        for i in 0..self.skel.nbones() {
            let s = &locals[i * 7..i * 7 + 7];
            self.anim_p[i] = V3::from(&s[0..3]);
            self.anim_q[i] = Quat::from(&s[3..7]).normalized();
        }
    }

    /// Drop the IK offset (and the warm start): the next solve starts from the animation.
    pub fn reset(&mut self) {
        self.lm = self.params.damping;
        for d in self.delta.iter_mut() { *d = Quat::IDENTITY; }
        for t in self.dtrans.iter_mut() { *t = V3::ZERO; }
        self.warm.clear();
    }

    pub fn local_q(&self, bone: usize) -> Quat {
        let j = self.skel.bone_joint[bone];
        if j >= 0 { self.anim_q[bone].mul(self.delta[j as usize]) } else { self.anim_q[bone] }
    }

    pub fn fk(&mut self) {
        let sk = &*self.skel;
        for i in 0..sk.nbones() {
            let j = sk.bone_joint[i];
            let (lp, lq) = if j >= 0 {
                let j = j as usize;
                (self.anim_p[i] + self.dtrans[j], self.anim_q[i].mul(self.delta[j]))
            } else { (self.anim_p[i], self.anim_q[i]) };
            let (pp, pq) = match sk.parent[i] { p if p >= 0 => (self.wp[p as usize], self.wq[p as usize]), _ => (self.base_p, self.base_q) };
            self.wp[i] = pp + pq.rotate(lp);
            self.wq[i] = pq.mul(lq);
        }
    }

    fn parent_q(&self, bone: usize) -> Quat {
        match self.skel.parent[bone] { p if p >= 0 => self.wq[p as usize], _ => self.base_q }
    }

    /// Jacobian of the world point x (rigidly on `bone`) into `jac`; with `rot` the angular
    /// Jacobian of the bone's frame instead.
    pub(crate) fn jac_into(&self, bone: usize, x: V3, rot: bool, jac: &mut Jac) {
        jac.clear();
        let sk = &*self.skel;
        for &ji in &sk.chain[bone] {
            let j = &sk.joints[ji as usize];
            let (q, p) = (self.wq[j.bone], self.wp[j.bone]);
            for k in 0..j.nrot {
                let a = q.rotate(self.jaxes[ji as usize][k]);
                jac.cols.push((j.col + k) as u16);
                jac.vecs.push(if rot { a } else { a.cross(x - p) });
            }
            if j.ntrans > 0 {
                let pq = self.parent_q(j.bone);
                for k in 0..3 {
                    jac.cols.push((j.col + j.nrot + k) as u16);
                    jac.vecs.push(if rot { V3::ZERO } else { pq.rotate([V3::X, V3::Y, V3::Z][k]) });
                }
            }
        }
    }

    /// P += w2 * J'J, c -= w2 * J'e (J's rows are the 3 world axes, projected off `proj` if given).
    fn accumulate(p: &mut [f64], c: &mut [f64], n: usize, jac: &Jac, e: V3, w2: f64, proj: Option<V3>) {
        let m = jac.cols.len();
        let pv = |v: V3| match proj { Some(u) => v - u * v.dot(u), None => v };
        for a in 0..m {
            let ca = jac.cols[a] as usize;
            let va = pv(jac.vecs[a]);
            c[ca] -= w2 * va.dot(e);
            let row = ca * n;
            for b in 0..=a {
                let cb = jac.cols[b] as usize;
                let x = w2 * va.dot(pv(jac.vecs[b]));
                p[row + cb] += x;
                if cb != ca { p[cb * n + ca] += x; }
            }
        }
    }

    /// jm = ja - jb (both column-ascending).
    fn diff(ja: &Jac, jb: &Jac, jm: &mut Jac) {
        jm.clear();
        let (mut i, mut k) = (0, 0);
        while i < ja.cols.len() || k < jb.cols.len() {
            let ci = ja.cols.get(i).copied().unwrap_or(u16::MAX);
            let ck = jb.cols.get(k).copied().unwrap_or(u16::MAX);
            if ci == ck { jm.cols.push(ci); jm.vecs.push(ja.vecs[i] - jb.vecs[k]); i += 1; k += 1; }
            else if ci < ck { jm.cols.push(ci); jm.vecs.push(ja.vecs[i]); i += 1; }
            else { jm.cols.push(ck); jm.vecs.push(-jb.vecs[k]); k += 1; }
        }
    }

    fn push_row(&mut self, g: V3, h: f64, key: u32) {
        // row = g . jm over jm's columns
        if self.nrows == self.rows.len() { self.rows.push(Row { cols: Vec::new(), vals: Vec::new(), h: 0.0, rho: 0.0, key: 0 }); }
        let r = &mut self.rows[self.nrows];
        r.cols.clear(); r.vals.clear();
        for (k, &col) in self.jm.cols.iter().enumerate() {
            let x = g.dot(self.jm.vecs[k]);
            if x != 0.0 { r.cols.push(col); r.vals.push(x); }
        }
        r.h = h; r.rho = self.params.penalty; r.key = key;
        self.nrows += 1;
    }

    fn push_joint_row(&mut self, ji: usize, gw: V3, h: f64, key: u32) {
        // gw: the row in terms of the joint's body angular velocity (bone frame)
        let j = &self.skel.joints[ji];
        if self.nrows == self.rows.len() { self.rows.push(Row { cols: Vec::new(), vals: Vec::new(), h: 0.0, rho: 0.0, key: 0 }); }
        let r = &mut self.rows[self.nrows];
        r.cols.clear(); r.vals.clear();
        for k in 0..j.nrot {
            let x = gw.dot(self.jaxes[ji][k]);
            if x != 0.0 { r.cols.push((j.col + k) as u16); r.vals.push(x); }
        }
        r.h = h; r.rho = self.params.penalty; r.key = key;
        self.nrows += 1;
    }

    /// Step acceptance (a two-entry filter): the step lowers the exact-penalty merit, or it lowers
    /// the smooth cost while adding at most `viol_tol` of violation. The second branch is what keeps
    /// a pose resting on a bound moving: the linearization's overshoot there is a hair that
    /// penalty * hair would otherwise veto every time (the Maratos effect), and the next step's
    /// row (h = gain * phi < 0) pulls it back.
    fn better(&self, f0: f64, v0: f64, f1: f64, v1: f64) -> bool {
        let rho = self.params.penalty;
        let tol = 1e-12 * f0.abs() + 1e-15;
        f1 + rho * v1 <= f0 + rho * v0 + tol || (f1 <= f0 + tol && v1 <= v0 + self.params.viol_tol)
    }

    /// Build the QP at the current pose (after fk) and return the smooth cost there (task +
    /// posture); the total constraint violation is left in `viol`.
    pub fn assemble(&mut self, recs: &[Rec]) -> f64 { self.build(recs, true) }

    /// The smooth cost (and `viol`) at the current pose without linearizing: P, c and the rows
    /// keep the last assembled linearization (a rejected trial needs no rebuild).
    pub fn merit(&mut self, recs: &[Rec]) -> f64 { self.build(recs, false) }

    fn build(&mut self, recs: &[Rec], lin: bool) -> f64 {
        let n = self.skel.n;
        let sk = self.skel.clone();
        if lin {
            self.update_axes();
            self.p.iter_mut().for_each(|x| *x = 0.0);
            self.c.iter_mut().for_each(|x| *x = 0.0);
            self.nrows = 0;
        }
        let pr = self.params;
        let mut task = 0.0;
        let mut viol = 0.0;
        let mut ja = std::mem::take(&mut self.ja);
        let mut jb = std::mem::take(&mut self.jb);
        let mut jm = std::mem::take(&mut self.jm);

        for (ri, r) in recs.iter().enumerate() {
            if r.bone >= sk.nbones() { continue; }
            let (bp, bq) = (self.wp[r.bone], self.wq[r.bone]);
            match r.kind {
                kind::POINT | kind::ORIENT | kind::POSE => {
                    if r.kind != kind::ORIENT && r.w > 0.0 {
                        let x = bp + bq.rotate(r.l);
                        let e = r.t - x;
                        task += r.w * r.w * e.len2();
                        if lin {
                            self.jac_into(r.bone, x, false, &mut ja);
                            Self::accumulate(&mut self.p, &mut self.c, n, &ja, e * r.gain, r.w * r.w, None);
                        }
                    }
                    if r.kind != kind::POINT && r.wr > 0.0 {
                        let e = r.q.mul(bq.conj()).log();
                        task += r.wr * r.wr * e.len2();
                        if lin {
                            self.jac_into(r.bone, bp, true, &mut ja);
                            Self::accumulate(&mut self.p, &mut self.c, n, &ja, e * r.gain, r.wr * r.wr, None);
                        }
                    }
                }
                kind::AIM_AT | kind::AIM_DIR => {
                    let u = bq.rotate(r.d).norm_or(V3::Y);
                    let xo = bp + bq.rotate(r.l);
                    let (t, dist) = if r.kind == kind::AIM_AT { let dv = r.t - xo; (dv.norm_or(u), dv.len()) } else { (r.t.norm_or(u), 0.0) };
                    let ax = u.cross(t);
                    let s = ax.len();
                    let ang = s.atan2(u.dot(t));
                    let e = if s > 1e-12 { ax * (ang / s) } else if u.dot(t) < 0.0 { u.basis().0 * std::f64::consts::PI } else { V3::ZERO };
                    task += r.w * r.w * e.len2();
                    if !lin { continue; }
                    self.jac_into(r.bone, bp, true, &mut ja);
                    if dist > 1e-9 {
                        // the origin moves with the body, which turns the line to the target:
                        // d(theta_t) = (dx_o x t) / |target - x_o|, and e grows by it
                        self.jac_into(r.bone, xo, false, &mut jb);
                        let k = 1.0 / dist;
                        for (a, b) in ja.vecs.iter_mut().zip(jb.vecs.iter()) { *a = *a - b.cross(t) * k; }
                    }
                    Self::accumulate(&mut self.p, &mut self.c, n, &ja, e * r.gain, r.w * r.w, Some(u));
                }
                kind::REL => {
                    let b2 = r.aux as usize;
                    if b2 >= sk.nbones() { continue; }
                    let (cp, cq) = (self.wp[b2], self.wq[b2]);
                    if r.w > 0.0 {
                        let xa = bp + bq.rotate(r.l);
                        let xb = cp + cq.rotate(r.d);
                        let e = xa - xb; // want xb - xa = 0 moving both: J_b - J_a times v = e
                        task += r.w * r.w * e.len2();
                        if lin {
                            self.jac_into(b2, xb, false, &mut ja);
                            self.jac_into(r.bone, xa, false, &mut jb);
                            Self::diff(&ja, &jb, &mut jm);
                            Self::accumulate(&mut self.p, &mut self.c, n, &jm, e * r.gain, r.w * r.w, None);
                        }
                    }
                    if r.wr > 0.0 {
                        // want R_b2 = R_bone * q
                        let want = bq.mul(r.q);
                        let e = want.mul(cq.conj()).log();
                        task += r.wr * r.wr * e.len2();
                        if lin {
                            self.jac_into(b2, cp, true, &mut ja);
                            self.jac_into(r.bone, bp, true, &mut jb);
                            Self::diff(&ja, &jb, &mut jm);
                            Self::accumulate(&mut self.p, &mut self.c, n, &jm, e * r.gain, r.wr * r.wr, None);
                        }
                    }
                }
                kind::PLANE => {
                    let nn = r.t.norm_or(V3::Y);
                    let gain = if r.gain > 0.0 { r.gain.min(1.0) * pr.contact_gain } else { pr.contact_gain };
                    for (si, s) in sk.spheres.iter().enumerate() {
                        if s.mask & r.mask == 0 { continue; }
                        let x = self.wp[s.bone] + self.wq[s.bone].rotate(s.c);
                        let phi = nn.dot(x) - r.aux - s.r;
                        if phi >= pr.contact_margin { continue; }
                        if phi < 0.0 { viol += -phi; }
                        if !lin { continue; }
                        self.jac_into(s.bone, x, false, &mut jm);
                        self.jm = std::mem::take(&mut jm);
                        self.push_row(-nn, gain * phi, (1 << 30) | ((ri as u32 & 0x3fff) << 14) | si as u32 & 0x3fff);
                        jm = std::mem::take(&mut self.jm);
                    }
                }
                _ => {}
            }
        }

        // sphere pairs
        for (pi, &(i, k)) in sk.pairs.iter().enumerate() {
            let (sa, sb) = (sk.spheres[i as usize], sk.spheres[k as usize]);
            let xa = self.wp[sa.bone] + self.wq[sa.bone].rotate(sa.c);
            let xb = self.wp[sb.bone] + self.wq[sb.bone].rotate(sb.c);
            let dv = xa - xb;
            let d = dv.len();
            let phi = d - sa.r - sb.r;
            if phi >= pr.contact_margin { continue; }
            if phi < 0.0 { viol += -phi; }
            if !lin { continue; }
            let nn = dv.norm_or(V3::Y);
            self.jac_into(sa.bone, xa, false, &mut ja);
            self.jac_into(sb.bone, xb, false, &mut jb);
            Self::diff(&ja, &jb, &mut jm);
            self.jm = std::mem::take(&mut jm);
            self.push_row(-nn, pr.contact_gain * phi, (2 << 30) | pi as u32);
            jm = std::mem::take(&mut self.jm);
        }
        self.ja = ja; self.jb = jb; self.jm = jm;

        // joint limits + posture
        let mut post = 0.0;
        for (ji, j) in sk.joints.iter().enumerate() {
            let d = self.delta[ji];
            let r = d.log();
            let s2 = j.stiffness * j.stiffness * pr.posture_weight;
            if s2 > 0.0 {
                for k in 0..j.nrot {
                    let rk = r.dot(self.jaxes[ji][k]);
                    post += s2 * pr.posture_gain * rk * rk;
                    if lin {
                        let col = j.col + k;
                        self.p[col * n + col] += s2;
                        self.c[col] += s2 * pr.posture_gain * rk;
                    }
                }
                for k in 0..j.ntrans {
                    let rk = self.dtrans[ji].get(k);
                    post += s2 * pr.posture_gain * rk * rk;
                    if lin {
                        let col = j.col + j.nrot + k;
                        self.p[col * n + col] += s2;
                        self.c[col] += s2 * pr.posture_gain * rk;
                    }
                }
            }
            if !j.limited { continue; }
            let rel = if j.limit_anim { d } else { sk.bind[j.bone].conj().mul(self.anim_q[j.bone].mul(d)) };
            let key = (3 << 30) | ((ji as u32) << 3);
            let m = pr.limit_margin;
            let g = pr.limit_gain;
            // Each limited quantity as (value, lo, hi); its gradient in the bone-frame angular
            // velocity by finite differences (swing/twist couple at large angles, and three quat
            // evaluations per joint cost less than getting every analytic derivative right).
            let (vals, cnt) = limit_values(j, rel);
            const EPS: f64 = 1e-6;
            let mut grads = [V3::ZERO; 3];
            let near = (0..cnt).any(|i| vals[i].2 - vals[i].0 < m || vals[i].0 - vals[i].1 < m);
            if !near { continue; }
            if !lin {
                for i in 0..cnt {
                    let (th, lo, hi) = vals[i];
                    if th > hi { viol += th - hi; }
                    if th < lo { viol += lo - th; }
                }
                continue;
            }
            for k in 0..3 {
                let (vk, _) = limit_values(j, rel.mul(Quat::exp([V3::X, V3::Y, V3::Z][k] * EPS)));
                for i in 0..cnt {
                    let dv = vk[i].0 - vals[i].0;
                    let g1 = if k == 0 { &mut grads[i].x } else if k == 1 { &mut grads[i].y } else { &mut grads[i].z };
                    *g1 = dv / EPS;
                }
            }
            for i in 0..cnt {
                let (th, lo, hi) = vals[i];
                let slot = 2 * i as u32;
                if hi - th < m { if th > hi { viol += th - hi; } self.push_joint_row(ji, grads[i], g * (hi - th), key | slot); }
                if th - lo < m { if th < lo { viol += lo - th; } self.push_joint_row(ji, -grads[i], g * (th - lo), key | (slot + 1)); }
            }
        }

        // regularization (the Levenberg-Marquardt damping goes on per trial, in `solve`)
        if lin { for k in 0..n { self.p[k * n + k] += pr.reg; } }
        self.task_err = task;
        self.viol = viol;
        // the smooth part; the violation is kept in self.viol (see `better`)
        0.5 * task + 0.5 * post
    }

    pub(crate) fn apply(&mut self, v: &[f64], s: f64) {
        let sk = self.skel.clone();
        for (ji, j) in sk.joints.iter().enumerate() {
            let mut w = V3::ZERO;
            for k in 0..j.nrot { w += self.jaxes[ji][k] * v[j.col + k]; }
            if j.nrot > 0 { self.delta[ji] = self.delta[ji].mul(Quat::exp(w * s)).normalized(); }
            if j.ntrans > 0 { self.dtrans[ji] += v3(v[j.col + j.nrot], v[j.col + j.nrot + 1], v[j.col + j.nrot + 2]) * s; }
        }
        self.project_hinges();
    }

    /// Back onto each HingeTwist joint's two-dof manifold, rel = exp(theta a) * exp(tau b): a finite
    /// step about the hinge and the twist together leaves a second-order sideways bend, and the
    /// animation may carry one of its own (clips put some of an arm's roll in the forearm).
    pub(crate) fn project_hinges(&mut self) {
        let sk = self.skel.clone();
        for (ji, j) in sk.joints.iter().enumerate() {
            if j.kind != Kind::HingeTwist { continue; }
            let (bind, anim) = (sk.bind[j.bone], self.anim_q[j.bone]);
            let rel = bind.conj().mul(anim).mul(self.delta[ji]);
            let (sw, tw) = rel.swing_twist(j.b);
            let on = Quat::exp(j.a * sw.twist_angle(j.a)).mul(tw);
            self.delta[ji] = anim.conj().mul(bind).mul(on).normalized();
        }
    }

    /// The joints' dof axes at the current pose (before a linearization).
    fn update_axes(&mut self) {
        let sk = self.skel.clone();
        for (ji, j) in sk.joints.iter().enumerate() {
            if j.kind != Kind::HingeTwist { continue; }
            // rel * exp(eps w) = exp((theta + eps) a) exp(tau b)  <=>  w = twist^-1 a
            let rel = sk.bind[j.bone].conj().mul(self.anim_q[j.bone]).mul(self.delta[ji]);
            let (_, tw) = rel.swing_twist(j.b);
            self.jaxes[ji][0] = tw.conj().rotate(j.a);
        }
    }

    /// Run up to `steps` IK steps for these records; writes `out` (7 f64 per joint: the local
    /// position and rotation to give that joint's bone) and `stats`.
    pub fn solve(&mut self, recs: &[Rec], steps: u32) -> &Stats {
        let n = self.skel.n;
        let pr = self.params;
        let mut st = Stats::default();
        self.project_hinges();
        self.fk();
        let mut cost = self.assemble(recs);
        let mut vio = self.viol;
        st.cost0 = cost + pr.penalty * vio;
        let mut linearized = true;
        for _ in 0..steps {
            if !linearized { self.assemble(recs); linearized = true; }
            let mut accepted = false;
            for attempt in 0..=pr.halvings {
                // Marquardt damping on the assembled (undamped) P: P + lm * diag(P)
                self.pw.clear(); self.pw.extend_from_slice(&self.p);
                for k in 0..n { self.pw[k * n + k] += self.lm * (self.p[k * n + k] + 1e-6); }
                qp::cholesky(&mut self.pw, n, 1e-12);
                self.z.clear();
                for r in &self.rows[..self.nrows] { self.z.push(*self.warm.get(&r.key).unwrap_or(&0.0)); }
                let mut v = std::mem::take(&mut self.v);
                let out = qp::solve_factored(&self.pw, n, &self.c, &self.rows[..self.nrows], &mut self.z, &mut v, &mut self.qs,
                                             pr.sweeps, pr.qp_tol);
                st.sweeps += out.sweeps;
                st.rows = st.rows.max(self.nrows as u32);
                if !out.converged { st.unconverged += 1; }
                self.warm.clear();
                for (i, r) in self.rows[..self.nrows].iter().enumerate() { if self.z[i] != 0.0 { self.warm.insert(r.key, self.z[i]); } }
                // trust region on joint rotation
                let sk = self.skel.clone();
                let mut big = 0.0f64;
                for j in &sk.joints {
                    let mut w2 = 0.0;
                    for k in 0..j.nrot { w2 += v[j.col + k] * v[j.col + k]; }
                    big = big.max(w2.sqrt());
                }
                let s = if big > pr.max_step { pr.max_step / big } else { 1.0 };
                self.save_d.copy_from_slice(&self.delta);
                self.save_t.copy_from_slice(&self.dtrans);
                self.apply(&v, s);
                self.fk();
                let c1 = self.merit(recs);
                self.v = v;
                if self.better(cost, vio, c1, self.viol) {
                    cost = c1; vio = self.viol; accepted = true; linearized = false;
                    st.max_v = st.max_v.max(big * s);
                    self.lm = (self.lm * (1.0 / 3.0)).max(pr.damping);
                    break;
                }
                // rejected: back to the old pose, damp harder
                if attempt < pr.halvings { st.halvings += 1; }
                self.delta.copy_from_slice(&self.save_d);
                self.dtrans.copy_from_slice(&self.save_t);
                self.fk();
                self.lm = (self.lm * 8.0).min(1e8);
            }
            if !accepted { break; }
            st.steps += 1;
        }
        st.cost = cost + pr.penalty * vio;
        st.viol = vio;
        // out
        let sk = self.skel.clone();
        for (ji, j) in sk.joints.iter().enumerate() {
            let p = self.anim_p[j.bone] + self.dtrans[ji];
            let q = self.anim_q[j.bone].mul(self.delta[ji]).normalized();
            let o = &mut self.out[ji * 7..ji * 7 + 7];
            o[0] = p.x; o[1] = p.y; o[2] = p.z; o[3] = q.x; o[4] = q.y; o[5] = q.z; o[6] = q.w;
        }
        self.stats = st;
        &self.stats
    }

    pub fn task_error(&self) -> f64 { self.task_err }

    /// For stage timing (the bench): (P, n, c, rows) of the last linearization.
    pub fn qp_parts(&self) -> (&[f64], usize, &[f64], &[Row]) { (&self.p, self.skel.n, &self.c, &self.rows[..self.nrows]) }

}

/// A joint's limited quantities at the bind-relative rotation `rel`: (value, lo, hi) each.
pub(crate) fn limit_values(j: &crate::skel::Joint, rel: Quat) -> ([(f64, f64, f64); 3], usize) {
    let mut o = [(0.0, 0.0, 0.0); 3];
    match j.kind {
        Kind::Hinge => { o[0] = (rel.twist_angle(j.a), j.lim1[0], j.lim1[1]); (o, 1) }
        Kind::HingeTwist => {
            let (sw, tw) = rel.swing_twist(j.b);
            o[0] = (sw.twist_angle(j.a), j.lim1[0], j.lim1[1]);
            o[1] = (tw.twist_angle(j.b), j.lim2[0], j.lim2[1]);
            (o, 2)
        }
        Kind::Ball => {
            let (sw, tw) = rel.swing_twist(j.b);
            o[0] = (tw.twist_angle(j.b), j.lim1[0], j.lim1[1]);
            let s = sw.log();
            let a2 = j.b.cross(j.a);
            let (s1, s2) = (s.dot(j.a) - j.lim2[0], s.dot(a2) - j.lim2[1]);
            let (r1, r2) = (j.swing[0].max(1e-3), j.swing[1].max(1e-3));
            let rmin = r1.min(r2);
            // elliptic "radius" in angle units: <= rmin inside the cone
            let f = ((s1 / r1).powi(2) + (s2 / r2).powi(2)).sqrt() * rmin;
            o[1] = (f, f64::NEG_INFINITY, rmin);
            (o, 2)
        }
        Kind::Free => (o, 0),
    }
}
