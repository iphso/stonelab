//! Cross-module checks against brute force: scaled instances against baked copies, the hull's
//! face-BVH ray against its plane test, rays with per-ray filters and all-hits, and the signed
//! distance of meshes.

use std::collections::HashMap;

use crate::gjk::{self, tests::Lcg};
use crate::hull::{ConvexHull, RAY_FACES, RAY_GJK, RAY_PLANES};
use crate::math::{v3, Iso, Quat, V3};
use crate::narrow;
use crate::shape::{HeightField, Inst, Shape, TriMesh};
use crate::tri;
use crate::world::{Filter, Groups, World, F_STATIC};

/// A closed, star-shaped (about the origin), non-convex mesh: a twice-subdivided icosahedron
/// with radial bumps; `seams` duplicates some vertices (as UV seams do) without opening it.
pub(crate) fn rock(r: &mut Lcg, seams: bool) -> (Vec<V3>, Vec<[u32; 3]>) {
    let g = (1.0 + 5.0f64.sqrt()) / 2.0;
    let mut v: Vec<V3> = [(-1.0, g, 0.0), (1.0, g, 0.0), (-1.0, -g, 0.0), (1.0, -g, 0.0), (0.0, -1.0, g), (0.0, 1.0, g), (0.0, -1.0, -g), (0.0, 1.0, -g),
        (g, 0.0, -1.0), (g, 0.0, 1.0), (-g, 0.0, -1.0), (-g, 0.0, 1.0)].iter().map(|&(x, y, z)| v3(x, y, z).norm_or(V3::Y)).collect();
    let mut t: Vec<[u32; 3]> = vec![[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for _ in 0..2 {
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut m = |a: u32, b: u32, v: &mut Vec<V3>| -> u32 {
            *mid.entry((a.min(b), a.max(b))).or_insert_with(|| { v.push((v[a as usize] + v[b as usize]).norm_or(V3::Y)); (v.len() - 1) as u32 })
        };
        let mut nt = Vec::new();
        for x in &t {
            let (a, b, c) = (m(x[0], x[1], &mut v), m(x[1], x[2], &mut v), m(x[2], x[0], &mut v));
            nt.extend_from_slice(&[[x[0], a, c], [x[1], b, a], [x[2], c, b], [a, b, c]]);
        }
        t = nt;
    }
    for p in v.iter_mut() { *p = *p * (0.8 + 0.4 * r.f()); }
    if seams {
        let n = v.len() as u32;
        for x in t.iter_mut().step_by(3) {
            if x[0] % 4 == 0 { v.push(v[x[0] as usize]); x[0] = (v.len() - 1) as u32; }
        }
        assert!(v.len() as u32 > n);
    }
    // outward winding (CCW from outside)
    for x in t.iter_mut() {
        let (a, b, c) = (v[x[0] as usize], v[x[1] as usize], v[x[2] as usize]);
        if (b - a).cross(c - a).dot(a + b + c) < 0.0 { x.swap(1, 2); }
    }
    (v, t)
}

/// Inside a star-shaped (about the origin) mesh scaled by k: the ray from the origin to p leaves
/// the surface beyond p.
fn star_inside(v: &[V3], t: &[[u32; 3]], k: V3, p: V3) -> bool {
    let l = p.len();
    let d = p * (1.0 / l);
    let mut best = f64::INFINITY;
    for x in t {
        if let Some((th, _)) = tri::ray(V3::ZERO, d, v[x[0] as usize].mul_elem(k), v[x[1] as usize].mul_elem(k), v[x[2] as usize].mul_elem(k), 1e9) {
            best = best.min(th);
        }
    }
    l < best
}

fn hull_pts(r: &mut Lcg, n: usize) -> Vec<V3> {
    (0..n).map(|_| v3(r.s(), r.s() * 0.7, r.s() * 0.9).norm_or(V3::Y).mul_elem(v3(1.0 + 0.3 * r.f(), 0.6 + 0.2 * r.f(), 1.0))).collect()
}

/// A shape and the same shape with scale k baked in.
fn pairs_of_shapes(r: &mut Lcg) -> Vec<(Shape, V3, Shape)> {
    let mut out = Vec::new();
    let pts = hull_pts(r, 300);
    let k = v3(1.7, 0.6, 1.2);
    let kp: Vec<V3> = pts.iter().map(|p| p.mul_elem(k)).collect();
    out.push((Shape::Convex(Box::new(ConvexHull::from_points(&pts, 0.0).unwrap())), k, Shape::Convex(Box::new(ConvexHull::from_points(&kp, 0.0).unwrap()))));
    let small = hull_pts(r, 12);
    let ks = small.iter().map(|p| *p * 2.5).collect::<Vec<_>>();
    out.push((Shape::Convex(Box::new(ConvexHull::from_points(&small, 0.1).unwrap())), V3::splat(2.5), Shape::Convex(Box::new(ConvexHull::from_points(&ks, 0.25).unwrap()))));
    out.push((Shape::Cuboid { h: v3(0.5, 0.3, 0.8) }, v3(2.0, 0.5, 1.5), Shape::Cuboid { h: v3(1.0, 0.15, 1.2) }));
    out.push((Shape::Ball { r: 0.4 }, V3::splat(3.0), Shape::Ball { r: 1.2 }));
    out.push((Shape::Capsule { hh: 0.5, r: 0.2 }, v3(1.5, 2.0, 1.5), Shape::Capsule { hh: 1.0, r: 0.3 }));
    let (v, t) = rock(r, true);
    let k = v3(2.0, 0.7, 1.3);
    let kv: Vec<V3> = v.iter().map(|p| p.mul_elem(k)).collect();
    out.push((Shape::TriMesh(Box::new(TriMesh::new(v, t.clone()))), k, Shape::TriMesh(Box::new(TriMesh::new(kv, t)))));
    let (nx, nz) = (17u32, 13u32);
    let h: Vec<f32> = (0..nx * nz).map(|i| ((i % nx) as f32 * 0.4).sin() + ((i / nx) as f32 * 0.3).cos()).collect();
    let k = v3(1.5, 0.8, 2.0);
    let kh: Vec<f32> = h.iter().map(|y| y * 0.8).collect();
    out.push((Shape::HeightField(Box::new(HeightField::new(nx, nz, 0.5, 0.5, h))), k, Shape::HeightField(Box::new(HeightField::new(nx, nz, 0.75, 1.0, kh)))));
    out
}

#[test]
fn scaled_instances_match_baked_copies() {
    let mut r = Lcg(41);
    let probe = Shape::Capsule { hh: 0.3, r: 0.25 };
    let probe_box = Shape::Cuboid { h: v3(0.3, 0.2, 0.4) };
    for (s, k, baked) in pairs_of_shapes(&mut r) {
        assert!(s.scale_ok(k));
        let sc = Inst::new(&s, k);
        let name = match &s { Shape::Ball { .. } => "ball", Shape::Cuboid { .. } => "box", Shape::Capsule { .. } => "capsule", Shape::Convex(_) => "hull", Shape::HeightField(_) => "field", Shape::TriMesh(_) => "mesh" };
        // the f32 heights of a field are scaled in f32 for the baked copy
        let tol = if matches!(s, Shape::HeightField(_)) { 1e-6 } else { 1e-9 };
        let iso = Iso::new(v3(r.s() * 3.0, r.s(), r.s() * 3.0), r.quat());
        let (a, b) = (sc.aabb(&iso), baked.aabb(&iso));
        assert!((a.min - b.min).len() < tol && (a.max - b.max).len() < tol, "{name} aabb");
        let ext = (b.max - b.min).len();
        let (mut hits, mut agree) = (0, 0);
        for _ in 0..400 {
            let o = v3(r.s(), r.s(), r.s()) * ext;
            let d = (v3(r.s(), r.s(), r.s()) * 0.2 * ext - o).norm_or(V3::X);
            for solid in [true, false] {
                let (x, y) = (sc.ray(o, d, 3.0 * ext, solid), baked.ray(o, d, 3.0 * ext, solid));
                assert_eq!(x.is_some(), y.is_some(), "{name} ray {o:?} {d:?}");
                if let (Some(x), Some(y)) = (x, y) {
                    hits += 1;
                    assert!((x.t - y.t).abs() < tol * ext, "{name} ray t {} {}", x.t, y.t);
                    // normals: any at t = 0 inside; else the same direction
                    if x.t > 0.0 { if (x.n - y.n).len() < 1e-6 { agree += 1; } } else { agree += 1; }
                }
            }
            let p = v3(r.s(), r.s(), r.s()) * ext * 0.7;
            for solid in [false, true] {
                let (x, y) = (sc.project(p, solid), baked.project(p, solid));
                assert!((x.point - y.point).len() < tol * ext, "{name} project {p:?}: {:?} {:?}", x.point, y.point);
                assert_eq!(x.inside, y.inside, "{name} inside {p:?}");
            }
            // pairs: closest points, manifolds, casts against a probe
            let pi = Iso::new(p, r.quat());
            for pr in [&probe, &probe_box] {
                let (x, y) = (gjk::closest(pr, &pi, sc, &Iso::IDENTITY, 0.5), gjk::closest(pr, &pi, &baked, &Iso::IDENTITY, 0.5));
                assert_eq!(x.is_some(), y.is_some(), "{name} closest");
                if let (Some(x), Some(y)) = (x, y) { assert!((x.dist - y.dist).abs() < 1e-6 * ext, "{name} closest {} {}", x.dist, y.dist); }
                let (mut ma, mut mb) = (Vec::new(), Vec::new());
                narrow::manifold(pr, &pi, sc, &Iso::IDENTITY, 0.05, &mut ma);
                narrow::manifold(pr, &pi, &baked, &Iso::IDENTITY, 0.05, &mut mb);
                if !matches!(s, Shape::HeightField(_)) { assert_eq!(ma.len(), mb.len(), "{name} manifold"); }
                let deep = |m: &[narrow::ContactPoint]| m.iter().map(|c| c.dist).fold(f64::INFINITY, f64::min);
                if !ma.is_empty() && !mb.is_empty() { assert!((deep(&ma) - deep(&mb)).abs() < 1e-6 * ext, "{name} manifold depth"); }
                let disp = v3(r.s(), r.s(), r.s()) * ext;
                let (x, y) = (gjk::cast(pr, &pi, disp, sc, &Iso::IDENTITY, V3::ZERO, 1.0, 0.01), gjk::cast(pr, &pi, disp, &baked, &Iso::IDENTITY, V3::ZERO, 1.0, 0.01));
                assert_eq!(x.is_some(), y.is_some(), "{name} cast");
                if let (Some(x), Some(y)) = (x, y) { assert!((x.t - y.t).abs() < 1e-6, "{name} cast t {} {}", x.t, y.t); }
            }
        }
        assert!(hits > 100, "{name}: {hits} hits");
        assert!(agree as f64 >= 0.99 * hits as f64, "{name}: normals {agree} of {hits}");
        // mass at scale
        let (m1, i1) = sc.mass_props();
        let (m2, i2) = baked.mass_props();
        if m2 > 0.0 { assert!((m1 - m2).abs() < 1e-9 * m2 && (i1 - i2).len() < 1e-8 * i2.len(), "{name} mass {m1} {m2} {i1:?} {i2:?}"); }
    }
    // the scales a shape refuses
    assert!(!Shape::Ball { r: 1.0 }.scale_ok(v3(1.0, 2.0, 1.0)));
    assert!(!Shape::Capsule { hh: 1.0, r: 0.2 }.scale_ok(v3(1.0, 2.0, 1.5)));
    assert!(!Shape::Cuboid { h: V3::ONE }.scale_ok(v3(1.0, 0.0, 1.0)));
    assert!(!Shape::Cuboid { h: V3::ONE }.scale_ok(v3(1.0, -1.0, 1.0)));
}

#[test]
fn worlds_of_scaled_instances_match_baked_worlds() {
    // one shared library shape per kind at many scales, against a world of baked copies: rays,
    // projections, shape casts, contacts and character moves agree
    let mut r = Lcg(77);
    let far = v3(950_000.0, 0.0, -950_000.0);
    let lib = pairs_of_shapes(&mut r);
    let (mut ws, mut wb) = (World::new(far), World::new(far));
    let ids: Vec<u32> = lib.iter().map(|(s, _, _)| ws.add_shape(clone_shape(s))).collect();
    let mut placed = Vec::new();
    for i in 0..150 {
        let j = i % lib.len();
        let (s, k0, _) = &lib[j];
        // a random scale the shape takes, per placement
        let f = 0.5 + 1.5 * r.f();
        let k = match s { Shape::Ball { .. } => V3::splat(f), Shape::Convex(c) if c.radius > 0.0 => V3::splat(f), Shape::Capsule { .. } => v3(f, 0.5 + r.f(), f),
            // (a field's y scale is checked above: baked f32 heights are not exact here)
            Shape::HeightField(_) => v3(f, 1.0, 0.5 + 1.5 * r.f()), _ => v3(f, 0.5 + r.f(), 0.5 + 1.5 * r.f()) };
        let _ = k0;
        let pose = Iso::new(far + v3(r.f() * 60.0, r.f() * 4.0, r.f() * 60.0), r.quat());
        let st = i % 3 != 0;
        let fl = if st { F_STATIC } else { 0 };
        let a = ws.add_scaled(ids[j], pose, k, Groups::ALL, fl, i as u32).unwrap();
        let bs = wb.add_shape(bake(s, k));
        let b = wb.add(bs, pose, Groups::ALL, fl, i as u32).unwrap();
        assert_eq!(a.0, b.0);
        placed.push((a, st));
    }
    for step in 0..4 {
        for &((i, g), st) in &placed {
            if st { continue; }
            let c = ws.cols[i as usize].pose;
            let np = Iso::new(c.p + v3(r.s(), r.s() * 0.2, r.s()) * 0.3, c.q);
            ws.set_pose(i, g, np, V3::ZERO);
            wb.set_pose(i, g, np, V3::ZERO);
        }
        ws.update();
        wb.update();
        assert_eq!(ws.stats.pairs, wb.stats.pairs, "step {step}");
        assert_eq!(ws.stats.contacts, wb.stats.contacts, "step {step}");
    }
    let f = Filter::default();
    let mut hits = 0;
    for _ in 0..500 {
        let o = far + v3(r.f() * 60.0, r.f() * 6.0, r.f() * 60.0);
        let d = v3(r.s(), r.s() * 0.5, r.s()).norm_or(V3::X);
        let (x, y) = (ws.cast_ray(o, d, 80.0, true, &f), wb.cast_ray(o, d, 80.0, true, &f));
        assert_eq!(x.map(|h| h.0), y.map(|h| h.0));
        if let (Some(x), Some(y)) = (x, y) { hits += 1; assert!((x.1.t - y.1.t).abs() < 1e-6, "{} {}", x.1.t, y.1.t); }
        let (x, y) = (ws.project_point(o, 10.0, false, &f), wb.project_point(o, 10.0, false, &f));
        assert_eq!(x.is_some(), y.is_some());
        if let (Some(x), Some(y)) = (x, y) { assert!((x.2 - y.2).abs() < 1e-5, "{} {}", x.2, y.2); }
        let probe = Shape::Capsule { hh: 0.3, r: 0.2 };
        let disp = v3(r.s(), -1.0, r.s()) * 3.0;
        let (x, y) = (ws.cast_shape(&probe, &Iso::at(o), disp, 1.0, 0.01, &f), wb.cast_shape(&probe, &Iso::at(o), disp, 1.0, 0.01, &f));
        assert_eq!(x.map(|h| h.0), y.map(|h| h.0));
        if let (Some(x), Some(y)) = (x, y) { assert!((x.1.t - y.1.t).abs() < 1e-6); }
    }
    assert!(hits > 100, "{hits}");
    // a character on a scaled floor mesh walks as on the baked one
    let opt = crate::character::CharacterOptions::default();
    let cap = Shape::Capsule { hh: 0.4, r: 0.3 };
    let (mut ps, mut pb) = (Iso::at(far + v3(20.0, 8.0, 20.0)), Iso::at(far + v3(20.0, 8.0, 20.0)));
    let (mut gs, mut gb) = (false, false);
    for _ in 0..60 {
        let ms = ws.move_character(&cap, &ps, v3(0.15, -0.3, 0.07), &opt, &f, gs);
        let mb = wb.move_character(&cap, &pb, v3(0.15, -0.3, 0.07), &opt, &f, gb);
        ps.p += ms.translation; pb.p += mb.translation; gs = ms.grounded; gb = mb.grounded;
        assert!((ps.p - pb.p).len() < 1e-6, "{:?} {:?}", ps.p, pb.p);
        assert_eq!(gs, gb);
    }
    // the shared world holds 7 shapes, the baked one 150
    let (shs, _, _) = ws.heap_bytes();
    let (shb, _, _) = wb.heap_bytes();
    assert!(shb > 10 * shs, "{shs} {shb}");
}

fn clone_shape(s: &Shape) -> Shape { bake(s, V3::ONE) }

/// A copy of s with scale k in its geometry.
fn bake(s: &Shape, k: V3) -> Shape {
    match s {
        Shape::Ball { r } => Shape::Ball { r: r * k.x },
        Shape::Cuboid { h } => Shape::Cuboid { h: h.mul_elem(k) },
        Shape::Capsule { hh, r } => Shape::Capsule { hh: hh * k.y, r: r * k.x },
        Shape::Convex(c) => Shape::Convex(Box::new(ConvexHull::from_points(&c.pts.iter().map(|p| p.mul_elem(k)).collect::<Vec<_>>(), c.radius * k.x).unwrap())),
        Shape::TriMesh(m) => Shape::TriMesh(Box::new(TriMesh::new(m.v.iter().map(|p| p.mul_elem(k)).collect(), m.t.clone()))),
        Shape::HeightField(f) => Shape::HeightField(Box::new(HeightField::new(f.nx, f.nz, f.dx * k.x, f.dz * k.z, f.h.iter().map(|y| (*y as f64 * k.y) as f32).collect()))),
    }
}

#[test]
fn hull_face_bvh_ray_matches_planes_and_gjk() {
    let mut r = Lcg(5);
    for &n in &[10usize, 40, 200, 1500] {
        let pts = hull_pts(&mut r, n);
        let h = ConvexHull::from_points(&pts, 0.0).unwrap();
        let ext = (h.bounds.max - h.bounds.min).len();
        let (mut hits, mut inside) = (0, 0);
        for k in 0..3000 {
            // from outside, and from inside (a third)
            let o = if k % 3 == 0 { v3(r.s(), r.s(), r.s()) * 0.3 } else { v3(r.s(), r.s(), r.s()).norm_or(V3::X) * ext };
            let d = (v3(r.s(), r.s(), r.s()) * 0.5 - o).norm_or(V3::X);
            let tmax = if k % 5 == 0 { 0.3 * ext } else { 3.0 * ext };
            for solid in [true, false] {
                let a = h.ray_with(RAY_PLANES, o, d, tmax, solid);
                let b = h.ray_with(RAY_FACES, o, d, tmax, solid);
                assert_eq!(a.is_some(), b.is_some(), "n {n} {o:?} {d:?} solid {solid}: {a:?} {b:?}");
                if let (Some(a), Some(b)) = (a, b) {
                    hits += 1;
                    if a.t == 0.0 { inside += 1; }
                    assert!((a.t - b.t).abs() <= 1e-12 * ext, "n {n}: {} {}", a.t, b.t);
                    if a.t != b.t || (a.n - b.n).len() > 1e-12 {
                        // an edge or vertex: both faces hold the point
                        let p = o + d * a.t;
                        assert!(h.faces.iter().filter(|f| (f.n.dot(p) - f.d).abs() < 1e-9 * ext).count() >= 2);
                    }
                    let g = h.ray_with(RAY_GJK, o, d, tmax, solid).unwrap();
                    assert!((g.t - a.t).abs() < 1e-6 * ext, "gjk {} {}", g.t, a.t);
                }
            }
        }
        assert!(hits > 1000 && inside > 300, "n {n}: {hits} {inside}");
    }
}

#[test]
fn closed_mesh_projection_is_signed() {
    let mut r = Lcg(3);
    for seams in [false, true] {
        let (v, t) = rock(&mut r, seams);
        let m = TriMesh::new(v.clone(), t.clone());
        assert!(m.closed, "seams {seams}");
        let s = Shape::TriMesh(Box::new(m));
        for k in [V3::ONE, V3::splat(1.7), v3(2.0, 0.6, 1.3)] {
            let i = Inst::new(&s, k);
            let mut wrong = 0;
            let (mut ins, mut near) = (0, 0);
            for _ in 0..4000 {
                let p = v3(r.s(), r.s(), r.s()).mul_elem(k) * 1.3;
                let pr = i.project(p, false);
                let want = star_inside(&v, &t, k, p);
                if want { ins += 1; }
                if (pr.point - p).len() < 0.05 { near += 1; }
                if pr.inside != want { wrong += 1; }
                // solid: an inside point is its own projection
                let ps = i.project(p, true);
                if ps.inside { assert_eq!(ps.point, p); }
            }
            assert!(ins > 500 && near > 100, "{ins} {near}");
            assert_eq!(wrong, 0, "seams {seams} k {k:?}");
        }
    }
    // an open mesh is not closed; behind its surface still reads inside
    let fl = TriMesh::new(vec![v3(-1.0, 0.0, -1.0), v3(1.0, 0.0, -1.0), v3(1.0, 0.0, 1.0), v3(-1.0, 0.0, 1.0)], vec![[0, 2, 1], [0, 3, 2]]);
    assert!(!fl.closed);
    assert!(fl.project(v3(0.2, -0.1, 0.3)).inside && !fl.project(v3(0.2, 0.1, 0.3)).inside);
}

#[test]
fn world_signed_distance_on_meshes() {
    let mut r = Lcg(8);
    let (v, t) = rock(&mut r, false);
    let mut w = World::new(V3::ZERO);
    let s = w.add_shape(Shape::TriMesh(Box::new(TriMesh::new(v.clone(), t.clone()))));
    let k = v3(3.0, 1.5, 2.0);
    w.add_scaled(s, Iso::new(v3(10.0, 0.0, 0.0), Quat { x: 0.0, y: 0.3826834323650898, z: 0.0, w: 0.9238795325112867 }), k, Groups::ALL, F_STATIC, 0).unwrap();
    w.update();
    let c = w.cols[0].pose;
    for _ in 0..1000 {
        let pl = v3(r.s(), r.s(), r.s()).mul_elem(k) * 1.2;
        let p = c.point(pl);
        let (_, pr, d) = w.project_point(p, 100.0, false, &Filter::default()).unwrap();
        let want = star_inside(&v, &t, k, pl);
        assert_eq!(d < 0.0, want, "{p:?} {d}");
        assert!(((pr.point - p).len() - d.abs()).abs() < 1e-9);
    }
}

#[test]
fn open_mesh_behind_does_not_beat_a_near_closed_shape() {
    // A point 5 cm outside a box, with an open sheet 1 m away whose back faces the point: the
    // sheet's "behind" sign must not win over the box's true distance (Loom's cut rock chunks).
    let mut w = World::new(V3::ZERO);
    let b = w.add_shape(Shape::Cuboid { h: v3(0.5, 0.5, 0.5) });
    let sheet = w.add_shape(Shape::TriMesh(Box::new(TriMesh::new(
        vec![v3(-2.0, -1.0, -2.0), v3(2.0, -1.0, -2.0), v3(2.0, -1.0, 2.0), v3(-2.0, -1.0, 2.0)],
        vec![[0, 2, 1], [0, 3, 2]]))));
    w.add_scaled(b, Iso::new(V3::ZERO, Quat::IDENTITY), V3::ONE, Groups::ALL, F_STATIC, 0).unwrap();
    w.add_scaled(sheet, Iso::new(v3(0.0, 1.5, 0.0), Quat::IDENTITY), V3::ONE, Groups::ALL, F_STATIC, 0).unwrap();
    w.update();
    let (i, pr, d) = w.project_point(v3(0.55, 0.0, 0.0), 10.0, false, &Filter::default()).unwrap();
    assert_eq!(i, 0);
    assert!((d - 0.05).abs() < 1e-12 && (pr.point.x - 0.5).abs() < 1e-12, "{d}");
    // inside the box: the box's negative distance still wins
    let (i, _, d) = w.project_point(v3(0.3, 0.0, 0.0), 10.0, false, &Filter::default()).unwrap();
    assert!(i == 0 && (d + 0.2).abs() < 1e-12, "{d}");
}

#[test]
fn per_ray_filters_skips_and_all_hits_match_brute_force() {
    let mut r = Lcg(19);
    let far = v3(950_000.0, 0.0, -950_000.0);
    let mut w = World::new(far);
    let shapes = [w.add_shape(Shape::Ball { r: 0.6 }), w.add_shape(Shape::Cuboid { h: v3(0.4, 0.8, 0.5) }),
        w.add_shape(Shape::Convex(Box::new(ConvexHull::from_points(&hull_pts(&mut r, 80), 0.0).unwrap())))];
    let n = 400;
    for i in 0..n {
        let p = far + v3(r.f() * 40.0, r.f() * 4.0, r.f() * 40.0);
        let g = Groups { mem: 1 << (i % 5), filter: u32::MAX };
        w.add_scaled(shapes[i % 3], Iso::new(p, r.quat()), V3::splat(0.5 + r.f()), g, if i % 2 == 0 { F_STATIC } else { 0 }, i as u32).unwrap();
    }
    w.update();
    fn brute(w: &World, o: V3, d: V3, tmax: f64, mask: u32, skip: &[u32]) -> Vec<(u32, f64)> {
        let mut v: Vec<(u32, f64)> = Vec::new();
        for i in 0..w.cols.len() as u32 {
            let c = &w.cols[i as usize];
            if c.groups.mem & mask == 0 || skip.contains(&i) { continue; }
            if let Some(h) = w.inst(i).unwrap().ray(c.pose.inv_point(o), c.pose.inv_dir(d), tmax, true) { v.push((i, h.t)); }
        }
        v.sort_by(|a, b| (a.1, a.0).partial_cmp(&(b.1, b.0)).unwrap());
        v
    }
    for _ in 0..300 {
        let o = far + v3(-2.0, r.f() * 4.0, r.f() * 40.0);
        let d = v3(1.0, r.s() * 0.05, r.s() * 0.3).norm_or(V3::X);
        let mask = (r.f() * 31.0) as u32 + 1;
        let all = brute(&w, o, d, 60.0, mask, &[]);
        // skip the first few hits: the next is the closest
        let ns = (r.f() * 12.0) as usize;
        let mut skip: Vec<u32> = all.iter().take(ns).map(|x| x.0).collect();
        skip.push(7); skip.push(3999);
        let want = brute(&w, o, d, 60.0, mask, &skip);
        let mut sorted = skip.clone();
        sorted.sort_unstable();
        let f = Filter { groups: Groups { mem: u32::MAX, filter: mask }, skip: &sorted, ..Filter::default() };
        let got = w.cast_ray(o, d, 60.0, true, &f);
        assert_eq!(got.map(|g| g.0), want.first().map(|x| x.0));
        let mut hits = Vec::new();
        w.cast_ray_all(o, d, 60.0, true, 5, &f, &mut hits);
        let gv: Vec<(u32, f64)> = hits.iter().map(|h| (h.0, h.1.t)).collect();
        assert_eq!(gv, want.iter().take(5).copied().collect::<Vec<_>>());
        w.cast_ray_all(o, d, 60.0, true, 1000, &Filter { groups: Groups { mem: u32::MAX, filter: mask }, ..Filter::default() }, &mut hits);
        assert_eq!(hits.len(), all.len());
        assert_eq!(w.ray_blocked(o, d, 60.0, &f), !want.is_empty());
    }
    // the batch export: per-ray groups and CSR skips equal one call per ray
    let nr = 200usize;
    let mut rays = Vec::new();
    let mut groups = Vec::new();
    let (mut skip, mut offs) = (Vec::new(), vec![0u32]);
    for k in 0..nr {
        let o = far + v3(-2.0, r.f() * 4.0, r.f() * 40.0);
        let d = v3(1.0, r.s() * 0.05, r.s() * 0.3).norm_or(V3::X);
        rays.extend_from_slice(&[o.x, o.y, o.z, d.x, d.y, d.z, 60.0]);
        groups.extend_from_slice(&[u32::MAX, 1u32 << (k % 5) | 1]);
        for _ in 0..(k % 11) { skip.push((r.f() * n as f64) as u32); }
        offs.push(skip.len() as u32);
    }
    let mut out = vec![0.0; 6 * nr];
    unsafe {
        let wp = &mut w as *mut World;
        crate::ffi::col_cast_rays(wp, nr as u32, rays.as_ptr(), 0, !0, !0, !0, 0, groups.as_ptr(), skip.as_ptr(), skip.len() as u32, offs.as_ptr(), out.as_mut_ptr());
        let total = crate::ffi::col_cast_rays_all(wp, nr as u32, rays.as_ptr(), 1, 3, !0, !0, !0, 0, groups.as_ptr(), skip.as_ptr(), skip.len() as u32, offs.as_ptr());
        assert_eq!(total as usize, w.batch_hits.len() / 6);
    }
    for k in 0..nr {
        let o = v3(rays[7 * k], rays[7 * k + 1], rays[7 * k + 2]);
        let d = v3(rays[7 * k + 3], rays[7 * k + 4], rays[7 * k + 5]);
        let sk = &skip[offs[k] as usize..offs[k + 1] as usize];
        let want = brute(&w, o, d, 60.0, groups[2 * k + 1], sk);
        assert_eq!(out[6 * k + 4], want.first().map_or(-1.0, |x| x.0 as f64), "ray {k}");
        let (a, b) = (w.batch_offsets[k] as usize, w.batch_offsets[k + 1] as usize);
        let got: Vec<u32> = (a..b).map(|j| w.batch_hits[6 * j + 4] as u32).collect();
        assert_eq!(got, want.iter().take(3).map(|x| x.0).collect::<Vec<_>>(), "ray {k}");
    }
    // bad offsets are refused
    let bad = [0u32, 5, 2];
    assert_eq!(unsafe { crate::ffi::col_cast_rays(&mut w, 2, rays.as_ptr(), 0, !0, !0, !0, 0, std::ptr::null(), skip.as_ptr(), 5, bad.as_ptr(), out.as_mut_ptr()) }, -2);
}

#[test]
fn pending_inserts_go_in_past_a_small_count_and_rebuild_flushes() {
    let mut w = World::new(V3::ZERO);
    let b = w.add_shape(Shape::Ball { r: 0.5 });
    let mut r = Lcg(2);
    for _ in 0..3000 { w.add(b, Iso::at(v3(r.f() * 500.0, 0.0, r.f() * 500.0)), Groups::ALL, F_STATIC, 0).unwrap(); }
    w.update();
    assert_eq!(w.stat.pending_len(), 0);
    // streamed in: 40 per frame (under live / 8): inserted, never left to pile up
    for _ in 0..10 {
        for _ in 0..40 { w.add(b, Iso::at(v3(r.f() * 500.0, 0.0, r.f() * 500.0)), Groups::ALL, F_STATIC, 0).unwrap(); }
        w.update();
        assert_eq!(w.stat.pending_len(), 0);
    }
    assert!(w.stat.inserts >= 400);
    for _ in 0..10 { w.add(b, Iso::at(v3(r.f() * 500.0, 0.0, r.f() * 500.0)), Groups::ALL, F_STATIC, 0).unwrap(); }
    w.update();
    assert_eq!(w.stat.pending_len(), 10);
    let rb = w.stat.rebuilds;
    w.rebuild();
    assert_eq!(w.stat.pending_len(), 0);
    assert_eq!(w.stat.rebuilds, rb + 1);
    // every collider is still found
    for i in 0..w.cols.len() as u32 {
        let c = w.cols[i as usize].pose.p;
        let (got, _) = w.cast_ray(c + v3(0.0, 5.0, 0.0), v3(0.0, -1.0, 0.0), 10.0, true, &Filter::default()).unwrap();
        assert!((w.cols[got as usize].pose.p - c).len() < 1.0);
    }
}
