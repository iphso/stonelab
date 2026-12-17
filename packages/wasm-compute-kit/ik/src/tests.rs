use crate::body::{kind, Body, Jac, Rec};
use crate::fixture::{humanoid, Humanoid};
use crate::math::{v3, Quat, V3};
use crate::qp;

const BASE: [f64; 7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

fn body(h: &Humanoid) -> Body {
    let mut b = Body::new(h.skel.clone());
    b.set_pose(&BASE, &h.locals);
    b.fk();
    b
}

fn hand_at(b: &Body, h: &Humanoid, i: usize) -> V3 { b.wp[h.hand[i]] }

#[test]
fn quat_log_exp_roundtrip() {
    for r in [v3(0.3, -0.2, 0.9), v3(1e-12, 0.0, 0.0), v3(0.0, 3.0, 0.0), v3(-2.0, 1.0, 0.5)] {
        let q = Quat::exp(r);
        let back = q.log();
        assert!((back - r).len() < 1e-9 || r.len() > std::f64::consts::PI, "{r:?} -> {back:?}");
        let (sw, tw) = q.swing_twist(V3::Y);
        let re = sw.mul(tw);
        assert!((re.xyz() - q.xyz()).len() < 1e-12 && (re.w - q.w).abs() < 1e-12);
        assert!(sw.xyz().dot(V3::Y).abs() < 1e-12);
    }
}

#[test]
fn qp_matches_kkt_on_a_small_problem() {
    // min 1/2 |v - (2, 1)|^2  s.t. v0 + v1 <= 1  -> v = (1, 0)
    let mut p = vec![1.0, 0.0, 0.0, 1.0];
    let c = vec![-2.0, -1.0];
    qp::cholesky(&mut p, 2, 1e-12);
    let rows = vec![qp::Row { cols: vec![0, 1], vals: vec![1.0, 1.0], h: 1.0, rho: 1e6, key: 0 }];
    let (mut z, mut v, mut s) = (vec![0.0], Vec::new(), qp::Scratch::new());
    let o = qp::solve_factored(&p, 2, &c, &rows, &mut z, &mut v, &mut s, 100, 1e-12);
    assert!(o.converged);
    assert!((v[0] - 1.0).abs() < 1e-9 && v[1].abs() < 1e-9, "{v:?}");
    assert!((z[0] - 1.0).abs() < 1e-9);
    // elastic: two contradictory rows v0 <= -1, -v0 <= -1 with rho 0.5: the penalty is too weak
    // to hold either, the QP stays feasible and lands where the gradients balance
    let mut p = vec![1.0];
    qp::cholesky(&mut p, 1, 1e-12);
    let rows = vec![qp::Row { cols: vec![0], vals: vec![1.0], h: -1.0, rho: 0.5, key: 0 },
                    qp::Row { cols: vec![0], vals: vec![-1.0], h: -1.0, rho: 0.5, key: 1 }];
    let mut z = vec![0.0, 0.0];
    qp::solve_factored(&p, 1, &[0.0], &rows, &mut z, &mut v, &mut s, 200, 1e-12);
    assert!(v[0].abs() < 1e-9 && v[0].is_finite());
}

#[test]
fn bind_pose_fk_matches_the_rig() {
    let h = humanoid(true);
    let b = body(&h);
    let p = hand_at(&b, &h, 0);
    assert!((p - v3(0.235, 0.89, 0.0)).len() < 1e-9, "{p:?}");
    let f = b.wp[h.foot[1]];
    assert!((f - v3(-0.10, 0.09, 0.0)).len() < 1e-9, "{f:?}");
}

#[test]
fn jacobians_match_finite_differences() {
    let h = humanoid(false);
    let mut b = body(&h);
    // a non-trivial pose: perturb every joint
    for (i, d) in b.delta.iter_mut().enumerate() { *d = Quat::exp(v3(0.1 * (i as f64).sin(), 0.2 * (i as f64 * 1.3).cos(), 0.15)); }
    for t in b.dtrans.iter_mut() { *t = v3(0.01, -0.02, 0.03); }
    b.fk();
    let local = v3(0.01, 0.07, -0.02);
    let bone = h.hand[1];
    let x0 = b.wp[bone] + b.wq[bone].rotate(local);
    let q0 = b.wq[bone];
    let mut jp = Jac { cols: vec![], vecs: vec![] };
    let mut jr = Jac { cols: vec![], vecs: vec![] };
    b.jac_into(bone, x0, false, &mut jp);
    b.jac_into(bone, x0, true, &mut jr);
    let eps = 1e-6;
    let sk = h.skel.clone();
    let mut checked = 0;
    for (k, &col) in jp.cols.iter().enumerate() {
        // find the joint owning col
        let (ji, j) = sk.joints.iter().enumerate().find(|(_, j)| (col as usize) >= j.col && (col as usize) < j.col + j.ndof()).unwrap();
        let o = col as usize - j.col;
        let (sd, st) = (b.delta[ji], b.dtrans[ji]);
        if o < j.nrot { b.delta[ji] = sd.mul(Quat::exp(b.jaxes[ji][o] * eps)); } else { b.dtrans[ji] += [V3::X, V3::Y, V3::Z][o - j.nrot] * eps; }
        b.fk();
        let x1 = b.wp[bone] + b.wq[bone].rotate(local);
        let w = b.wq[bone].mul(q0.conj()).log() * (1.0 / eps);
        b.delta[ji] = sd; b.dtrans[ji] = st;
        b.fk();
        let fd = (x1 - x0) * (1.0 / eps);
        assert!((fd - jp.vecs[k]).len() < 1e-5, "col {col}: fd {fd:?} vs {:?}", jp.vecs[k]);
        assert!((w - jr.vecs[k]).len() < 1e-5, "col {col}: fd {w:?} vs {:?}", jr.vecs[k]);
        checked += 1;
    }
    // hips (6) + 3 spine + shoulder + upper + fore(2) + hand
    assert_eq!(checked, 6 + 9 + 3 + 3 + 2 + 3);
}

fn point(bone: usize, t: V3) -> Rec { let mut r = Rec::blank(kind::POINT, bone); r.t = t; r }

#[test]
fn hand_reaches_a_point_in_front_of_the_chest() {
    let h = humanoid(true);
    let mut b = body(&h);
    let t = v3(0.12, 1.25, 0.35);
    let recs = [point(h.hand[0], t)];
    b.solve(&recs, 40);
    assert!((hand_at(&b, &h, 0) - t).len() < 2e-3, "hand at {:?}, stats {:?}", hand_at(&b, &h, 0), b.stats);
}

#[test]
fn knee_never_hyperextends() {
    let h = humanoid(true);
    let mut b = body(&h);
    // pull the ankle forward and up: a knee bending the wrong way would be the short route
    let t = b.wp[h.foot[0]] + v3(0.0, 0.25, 0.30);
    let mut f = point(h.foot[0], t);
    f.w = 1.0;
    let mut pin = Rec::blank(kind::POSE, h.hips);
    pin.t = b.wp[h.hips]; pin.q = b.wq[h.hips]; pin.w = 10.0; pin.wr = 10.0;
    b.solve(&[f, pin], 60);
    let sk = h.skel.clone();
    let j = sk.bone_joint[h.shin[0]] as usize;
    let rel = sk.bind[h.shin[0]].conj().mul(b.local_q(h.shin[0]));
    let th = rel.twist_angle(sk.joints[j].a);
    assert!(th >= -0.02 && th <= 150f64.to_radians() + 0.02, "knee {th}");
    assert!((b.wp[h.foot[0]] - t).len() < 0.05, "foot {:?} target {t:?}", b.wp[h.foot[0]]);
}

#[test]
fn unreachable_target_stays_finite_and_reaches_toward_it() {
    let h = humanoid(true);
    let mut b = body(&h);
    let start = hand_at(&b, &h, 0);
    let t = v3(3.0, 1.4, 2.0);
    for _ in 0..30 { b.solve(&[point(h.hand[0], t)], 2); }
    let p = hand_at(&b, &h, 0);
    assert!(p.x.is_finite() && b.stats.cost.is_finite());
    assert!((p - t).len() < (start - t).len() - 0.3, "{p:?}");
}

#[test]
fn hand_stays_out_of_the_torso() {
    let h = humanoid(true);
    let mut b = body(&h);
    // ask the right hand to go through the chest
    let t = v3(0.0, 1.37, 0.0);
    let mut r = point(h.hand[1], t);
    r.l = v3(0.0, 0.08, 0.0);
    for _ in 0..20 { b.solve(&[r], 3); }
    let sk = h.skel.clone();
    let mut worst = f64::INFINITY;
    for &(i, k) in &sk.pairs {
        let (a, c) = (sk.spheres[i as usize], sk.spheres[k as usize]);
        let xa = b.wp[a.bone] + b.wq[a.bone].rotate(a.c);
        let xc = b.wp[c.bone] + b.wq[c.bone].rotate(c.c);
        worst = worst.min((xa - xc).len() - a.r - c.r);
    }
    assert!(worst > -0.01, "penetration {worst}");
}

#[test]
fn two_handed_hold_follows_the_leading_hand() {
    let h = humanoid(true);
    let mut b = body(&h);
    // a longsword-ish hold: right hand placed, left hand 12 cm further down the grip
    let mut lead = Rec::blank(kind::POSE, h.hand[1]);
    lead.t = v3(-0.05, 1.05, 0.35);
    lead.q = Quat::exp(v3(-1.2, 0.0, 0.0));
    let mut rel = Rec::blank(kind::REL, h.hand[1]);
    rel.aux = h.hand[0] as f64;
    rel.l = v3(0.0, 0.08, 0.12); // the left grip point, in the right hand's frame
    rel.d = v3(0.0, 0.08, 0.0); // the left palm point, in the left hand's frame
    rel.wr = 0.0;
    for _ in 0..30 { b.solve(&[lead, rel], 2); }
    let xl = b.wp[h.hand[0]] + b.wq[h.hand[0]].rotate(rel.d);
    let xr = b.wp[h.hand[1]] + b.wq[h.hand[1]].rotate(rel.l);
    assert!((xl - xr).len() < 0.01, "grip gap {}", (xl - xr).len());
    assert!((b.wp[h.hand[1]] - lead.t).len() < 0.01, "lead {:?}", b.wp[h.hand[1]]);
}

#[test]
fn one_step_per_frame_tracks_a_moving_target() {
    let h = humanoid(true);
    let mut b = body(&h);
    let mut worst = 0.0f64;
    for f in 0..240 {
        let t = f as f64 / 60.0;
        let tgt = v3(0.25 + 0.1 * (2.0 * t).sin(), 1.15 + 0.12 * (3.0 * t).cos(), 0.30 + 0.05 * t.sin());
        b.set_pose(&BASE, &h.locals);
        b.solve(&[point(h.hand[0], tgt)], 1);
        if f > 30 { worst = worst.max((hand_at(&b, &h, 0) - tgt).len()); }
    }
    assert!(worst < 0.01, "worst lag {worst}");
}


#[test]
fn elbow_stays_on_its_hinge_through_a_twisted_reach() {
    // a hand rotation that needs most of the forearm's twist, and a bent elbow: stepping the hinge
    // about a fixed bone-frame axis would bend the elbow sideways
    let h = humanoid(true);
    let mut b = body(&h);
    let sk = h.skel.clone();
    let fj = sk.bone_joint[h.fore[1]] as usize;
    assert_eq!(sk.joints[fj].kind, crate::skel::Kind::HingeTwist);
    let mut lead = Rec::blank(kind::POSE, h.hand[1]);
    lead.t = v3(-0.12, 1.15, 0.30);
    lead.q = Quat::exp(v3(-1.3, 0.9, 0.4));
    for _ in 0..30 { b.solve(&[lead], 2); }
    let j = &sk.joints[fj];
    let rel = sk.bind[h.fore[1]].conj().mul(b.local_q(h.fore[1]));
    let (sw, tw) = rel.swing_twist(j.b);
    let hinge = sw.twist_angle(j.a);
    let off = sw.mul(Quat::exp(j.a * -hinge)).log().len();
    assert!(off < 1e-6, "elbow off its hinge by {off} (hinge {hinge}, twist {})", tw.twist_angle(j.b));
    assert!(tw.twist_angle(j.b).abs() > 0.3, "the reach should need twist");
}

#[test]
fn limits_off_the_animation_cap_what_a_joint_lends() {
    // the spine may move only 0.1 rad off the animated pose, however far out of reach the hand is asked
    let h = humanoid(true);
    let mut sk = (*h.skel).clone();
    for &s in &h.spine {
        let j = &mut sk.joints[sk.bone_joint[s] as usize];
        j.limited = true; j.limit_anim = true;
        j.lim1 = [-0.1, 0.1]; j.lim2 = [0.0, 0.0]; j.swing = [0.1, 0.1];
    }
    // an animated spine well off bind: the limits follow it
    let mut locals = h.locals.clone();
    for &s in &h.spine { let o = 7 * s + 3; let q = Quat::from(&locals[o..o + 4]).mul(Quat::exp(v3(0.3, 0.4, 0.0))); locals[o..o + 4].copy_from_slice(&[q.x, q.y, q.z, q.w]); }
    let skel = std::rc::Rc::new(sk);
    let mut b = Body::new(skel.clone());
    b.set_pose(&BASE, &locals);
    for _ in 0..40 { b.solve(&[point(h.hand[0], v3(2.0, 1.4, 1.5))], 2); }
    for &s in &h.spine {
        let ji = skel.bone_joint[s] as usize;
        let (sw, tw) = b.delta[ji].swing_twist(V3::Y);
        let (s1, t1) = (sw.log().len(), tw.twist_angle(V3::Y).abs());
        assert!(s1 < 0.1 + 0.01 && t1 < 0.1 + 0.01, "spine {s}: swing {s1}, twist {t1}");
    }
}
