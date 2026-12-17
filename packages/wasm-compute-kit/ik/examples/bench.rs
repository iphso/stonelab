//! Native timing of whole-body IK solves on the fixture humanoid (60 dof, 70 bones):
//!   cargo run --release --example bench
use std::time::Instant;

use wck_ik::body::{kind, Body, Rec};
use wck_ik::fixture::humanoid;
use wck_ik::math::{v3, Quat};

fn main() {
    let h = humanoid(true);
    println!("bones {} joints {} dofs {} spheres {} pairs {}", h.skel.nbones(), h.skel.joints.len(), h.skel.n, h.skel.spheres.len(), h.skel.pairs.len());
    let base = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    for (name, full, steps) in [("upper body, 1 step", false, 1u32), ("full body, 1 step", true, 1), ("full body, 2 steps", true, 2), ("full body, 4 steps", true, 4)] {
        let mut b = Body::new(h.skel.clone());
        b.set_pose(&base, &h.locals);
        b.fk();
        let foot0 = [b.wp[h.foot[0]], b.wp[h.foot[1]]];
        let footq = [b.wq[h.foot[0]], b.wq[h.foot[1]]];
        let frames = 20000;
        let mut locals = h.locals.clone();
        let mut err = 0.0f64;
        let mut rows = 0u32;
        let mut sweeps = 0u32; let mut nsteps = 0u32; let mut nhalv = 0u32;
        let mut recs_last: Vec<Rec> = Vec::new();
        let t0 = Instant::now();
        for f in 0..frames {
            let t = f as f64 / 60.0;
            // "animation": the spine sways
            let q = Quat::exp(v3(0.05 * (1.3 * t).sin(), 0.08 * t.sin(), 0.0));
            let o = h.spine[1] * 7 + 3;
            let bq = Quat { x: h.locals[o], y: h.locals[o + 1], z: h.locals[o + 2], w: h.locals[o + 3] }.mul(q);
            locals[o..o + 4].copy_from_slice(&[bq.x, bq.y, bq.z, bq.w]);
            b.set_pose(&base, &locals);
            let mut recs = Vec::with_capacity(8);
            let mut r = Rec::blank(kind::POSE, h.hand[1]);
            r.t = v3(-0.05 + 0.1 * (2.0 * t).sin(), 1.1 + 0.1 * (1.7 * t).cos(), 0.35);
            r.q = Quat::exp(v3(-1.2, 0.2 * t.sin(), 0.0));
            recs.push(r);
            let mut l = Rec::blank(kind::REL, h.hand[1]);
            l.aux = h.hand[0] as f64; l.l = v3(0.0, 0.08, 0.12); l.d = v3(0.0, 0.08, 0.0); l.wr = 0.0;
            recs.push(l);
            let mut a = Rec::blank(kind::AIM_AT, h.head);
            a.d = v3(0.0, 0.0, 1.0); a.t = v3(0.5 * t.sin(), 1.4, 3.0); a.w = 0.5;
            recs.push(a);
            if full {
                for i in 0..2 {
                    let mut p = Rec::blank(kind::POSE, h.foot[i]);
                    p.t = foot0[i] + v3(0.0, 0.05 * (t + i as f64).sin().max(0.0), 0.0);
                    p.q = footq[i]; p.w = 3.0; p.wr = 1.0;
                    recs.push(p);
                }
                let mut fl = Rec::blank(kind::PLANE, 0);
                fl.t = v3(0.0, 1.0, 0.0); fl.aux = 0.0; fl.mask = 4;
                recs.push(fl);
            }
            let st = b.solve(&recs, steps);
            recs_last = recs.clone();
            rows = rows.max(st.rows);
            sweeps += st.sweeps; nsteps += st.steps; nhalv += st.halvings;
            if f > 60 {
                let xr = b.wp[h.hand[1]];
                err = err.max((xr - r.t).len());
            }
        }
        let dt = t0.elapsed().as_secs_f64() / frames as f64;
        if full && steps == 1 {
            // stage costs at the final state
            let k = 5000;
            let tm = |f: &mut dyn FnMut()| { let t = Instant::now(); for _ in 0..k { f(); } t.elapsed().as_secs_f64() / k as f64 * 1e6 };
            let r2 = recs_last.clone();
            let t_fk = tm(&mut || b.fk());
            let t_as = tm(&mut || { b.assemble(&r2); });
            let t_me = tm(&mut || { b.merit(&r2); });
            b.assemble(&r2);
            let (p, n, c, rows) = b.qp_parts();
            let p0 = p.to_vec(); let c0 = c.to_vec();
            let rows: Vec<wck_ik::qp::Row> = rows.iter().map(|r| wck_ik::qp::Row { cols: r.cols.clone(), vals: r.vals.clone(), h: r.h, rho: r.rho, key: r.key }).collect();
            let mut pw = p0.clone();
            let t_ch = tm(&mut || { pw.copy_from_slice(&p0); wck_ik::qp::cholesky(&mut pw, n, 1e-12); });
            let mut s = wck_ik::qp::Scratch::new();
            let (mut z, mut v) = (vec![0.0; rows.len()], Vec::new());
            let t_qp = tm(&mut || { z.iter_mut().for_each(|x| *x = 0.0); wck_ik::qp::solve_factored(&pw, n, &c0, &rows, &mut z, &mut v, &mut s, 30, 1e-10); });
            println!("  stages (us): fk {t_fk:.2}  assemble {t_as:.2}  merit {t_me:.2}  cholesky {t_ch:.2}  qp(m={}) {t_qp:.2}", rows.len());
        }
        println!("{name:22}: {:7.2} us/solve  ({:.0} solves/s)  max rows {rows}  mean qp iters {:.1}  steps {:.2} halvings {:.2}  lead-hand max err {:.1} mm",
                 dt * 1e6, 1.0 / dt, sweeps as f64 / frames as f64, nsteps as f64 / frames as f64, nhalv as f64 / frames as f64, err * 1e3);
    }
}
