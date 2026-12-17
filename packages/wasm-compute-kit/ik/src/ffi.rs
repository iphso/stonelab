//! `extern "C"` surface over linear memory (pointers are byte offsets the TS side allocated with
//! `ik_alloc`). A skeleton is built once per rig and shared by every body (character) using it.
//!
//! Return codes: >= 0 ok (an index or count), -1 bad handle/bone, -2 bad input / order.

use std::alloc::{alloc, dealloc, Layout};
use std::rc::Rc;

use crate::body::{Body, Rec, REC};
use crate::math::{Quat, V3};
use crate::skel::{Kind, SkelError, Skeleton};

/// Bumped whenever an export's signature or semantics change.
pub const ABI: u32 = 1;

#[no_mangle]
pub extern "C" fn ik_abi() -> u32 { ABI }

#[no_mangle]
pub extern "C" fn ik_alloc(size: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(size.max(1), align.max(1)) { Ok(l) => unsafe { alloc(l) }, Err(_) => std::ptr::null_mut() }
}

#[no_mangle]
pub extern "C" fn ik_free(ptr: *mut u8, size: usize, align: usize) {
    if ptr.is_null() { return; }
    if let Ok(l) = Layout::from_size_align(size.max(1), align.max(1)) { unsafe { dealloc(ptr, l) } }
}

#[inline(always)]
unsafe fn f64s<'a>(p: *const f64, n: usize) -> &'a [f64] { if n == 0 { &[] } else { std::slice::from_raw_parts(p, n) } }

fn code(e: SkelError) -> i32 { match e { SkelError::BadBone | SkelError::Duplicate => -1, _ => -2 } }

/// A skeleton under construction: nb bones, parents as f64 (-1 for a root), bind local rotations
/// (4 f64 per bone). Null when the order is wrong (every parent must precede its child).
#[no_mangle]
pub unsafe extern "C" fn ik_skel_new(nb: usize, parents: *const f64, bind: *const f64) -> *mut Skeleton {
    let p = f64s(parents, nb).iter().map(|&x| x as i32).collect();
    let b = f64s(bind, nb * 4).chunks(4).map(|s| Quat::from(s).normalized()).collect();
    match Skeleton::new(p, b) { Ok(s) => Box::into_raw(Box::new(s)), Err(_) => std::ptr::null_mut() }
}

/// spec (14 f64): kind (0 hinge, 1 hinge+twist, 2 ball, 3 free), a xyz, b xyz, lim1 lo hi,
/// lim2 lo hi, swing r1 r2, stiffness. `limited`: 0 none, 1 off the bind pose, 2 off the
/// animated pose (how far the IK may move the joint from the animation).
#[no_mangle]
pub unsafe extern "C" fn ik_skel_joint(s: *mut Skeleton, bone: usize, spec: *const f64, limited: u32) -> i32 {
    let s = &mut *s;
    let x = f64s(spec, 14);
    let kind = match x[0] as u32 { 0 => Kind::Hinge, 1 => Kind::HingeTwist, 2 => Kind::Ball, 3 => Kind::Free, _ => return -2 };
    match s.add_joint(bone, kind, V3::from(&x[1..4]), V3::from(&x[4..7]), [x[7], x[8]], [x[9], x[10]], [x[11], x[12]], limited != 0, x[13]) {
        Ok(i) => { s.joints[i].limit_anim = limited == 2; i as i32 }
        Err(e) => code(e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ik_skel_sphere(s: *mut Skeleton, bone: usize, cx: f64, cy: f64, cz: f64, r: f64, mask: u32) -> i32 {
    match (*s).add_sphere(bone, V3 { x: cx, y: cy, z: cz }, r, mask) { Ok(i) => i as i32, Err(e) => code(e) }
}

#[no_mangle]
pub unsafe extern "C" fn ik_skel_pair(s: *mut Skeleton, i: usize, j: usize) -> i32 {
    match (*s).add_pair(i, j) { Ok(()) => 0, Err(e) => code(e) }
}

/// Finish the skeleton; returns a shared handle (the builder pointer is consumed) or null.
#[no_mangle]
pub unsafe extern "C" fn ik_skel_finish(s: *mut Skeleton) -> *const Skeleton {
    let mut b = Box::from_raw(s);
    if b.finalize().is_err() { return std::ptr::null(); }
    Rc::into_raw(Rc::new(*b))
}

#[no_mangle]
pub unsafe extern "C" fn ik_skel_release(s: *const Skeleton) { if !s.is_null() { drop(Rc::from_raw(s)); } }

/// Number of dofs, joints; the bone of joint j (joints are reordered by bone at finish).
#[no_mangle]
pub unsafe extern "C" fn ik_skel_ndof(s: *const Skeleton) -> u32 { (*s).n as u32 }
#[no_mangle]
pub unsafe extern "C" fn ik_skel_njoints(s: *const Skeleton) -> u32 { (*s).joints.len() as u32 }
#[no_mangle]
pub unsafe extern "C" fn ik_skel_joint_bone(s: *const Skeleton, j: usize) -> i32 {
    (*s).joints.get(j).map(|x| x.bone as i32).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn ik_body_new(s: *const Skeleton) -> *mut Body {
    Rc::increment_strong_count(s);
    Box::into_raw(Box::new(Body::new(Rc::from_raw(s))))
}

#[no_mangle]
pub unsafe extern "C" fn ik_body_free(b: *mut Body) { if !b.is_null() { drop(Box::from_raw(b)); } }

/// p (14 f64): reg, damping, max_step, limit_gain, limit_margin, contact_margin, contact_gain,
/// penalty, posture_gain, sweeps, qp_tol, halvings, posture_weight, viol_tol.
#[no_mangle]
pub unsafe extern "C" fn ik_body_params(b: *mut Body, p: *const f64) {
    let x = f64s(p, 14);
    let q = &mut (*b).params;
    q.reg = x[0]; q.damping = x[1]; q.max_step = x[2]; q.limit_gain = x[3]; q.limit_margin = x[4]; q.contact_margin = x[5];
    q.contact_gain = x[6]; q.penalty = x[7]; q.posture_gain = x[8]; q.sweeps = x[9] as u32; q.qp_tol = x[10]; q.halvings = x[11] as u32; q.posture_weight = x[12]; q.viol_tol = x[13];
}

/// The animated pose: base (7 f64: the skeleton root's parent frame), locals (7 f64 per bone).
#[no_mangle]
pub unsafe extern "C" fn ik_body_pose(b: *mut Body, base: *const f64, locals: *const f64) {
    let nb = (*b).skel.nbones();
    (*b).set_pose(f64s(base, 7), f64s(locals, nb * 7));
}

#[no_mangle]
pub unsafe extern "C" fn ik_body_reset(b: *mut Body) { (*b).reset(); }

/// Solve with n records of REC (20) f64 each; returns the steps taken. Results: ik_body_out
/// (7 f64 per joint, local pose), ik_body_stats (8 f64).
#[no_mangle]
pub unsafe extern "C" fn ik_body_solve(b: *mut Body, n: usize, recs: *const f64, steps: u32) -> i32 {
    let r: Vec<Rec> = f64s(recs, n * REC).chunks(REC).map(Rec::from).collect();
    (*b).solve(&r, steps).steps as i32
}

#[no_mangle]
pub unsafe extern "C" fn ik_body_out(b: *mut Body) -> *const f64 { (*b).out.as_ptr() }

/// cost0, cost, rows, sweeps, steps, halvings, max_v, unconverged
#[no_mangle]
pub unsafe extern "C" fn ik_body_stats(b: *mut Body, out: *mut f64) {
    let s = (*b).stats;
    let o = std::slice::from_raw_parts_mut(out, 8);
    o.copy_from_slice(&[s.cost0, s.cost, s.rows as f64, s.sweeps as f64, s.steps as f64, s.halvings as f64, s.max_v, s.unconverged as f64]);
}

/// World pose (7 f64) of every bone after the last solve, relative to the frame `base` is in.
#[no_mangle]
pub unsafe extern "C" fn ik_body_world(b: *mut Body, out: *mut f64) {
    let b = &*b;
    let o = std::slice::from_raw_parts_mut(out, b.wp.len() * 7);
    for i in 0..b.wp.len() {
        let (p, q) = (b.wp[i], b.wq[i]);
        o[i * 7..i * 7 + 7].copy_from_slice(&[p.x, p.y, p.z, q.x, q.y, q.z, q.w]);
    }
}

/// The test humanoid (fixture.rs) as a finished skeleton, for benches and tests across the
/// boundary: writes 7 f64 per bone of bind locals to `locals` (null to skip) and 17 bone indices
/// to `bones` (hips, spine x3, neck, head, then L/R pairs of shoulder, upper, fore, hand, thigh,
/// shin, foot... as hips s1 s2 s3 neck head shL shR upL upR foL foR haL haR thL thR snL snR ftL
/// ftR: 22 entries). Returns the bone count via `nb`.
#[no_mangle]
pub unsafe extern "C" fn ik_fixture_humanoid(limits: u32, locals: *mut f64, bones: *mut f64, nb: *mut f64) -> *const Skeleton {
    let h = crate::fixture::humanoid(limits != 0);
    if !locals.is_null() { std::slice::from_raw_parts_mut(locals, h.locals.len()).copy_from_slice(&h.locals); }
    if !bones.is_null() {
        let b = [h.hips, h.spine[0], h.spine[1], h.spine[2], h.neck, h.head, h.shoulder[0], h.shoulder[1], h.upper[0], h.upper[1],
                 h.fore[0], h.fore[1], h.hand[0], h.hand[1], h.thigh[0], h.thigh[1], h.shin[0], h.shin[1], h.foot[0], h.foot[1]];
        let o = std::slice::from_raw_parts_mut(bones, 22);
        for (i, &x) in b.iter().enumerate() { o[i] = x as f64; }
        o[20] = 0.0; o[21] = 0.0;
    }
    if !nb.is_null() { *nb = h.skel.nbones() as f64; }
    Rc::into_raw(h.skel)
}
