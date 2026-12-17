// Native timing of the bench's zone (cargo run --release --example zone).
use std::time::Instant;
use wck_collide::math::{v3, Iso, V3};
use wck_collide::shape::Shape;
use wck_collide::world::{Filter, Groups, World, F_STATIC};

struct Lcg(u32);
impl Lcg { fn f(&mut self) -> f64 { self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223); self.0 as f64 / 4294967296.0 } }

fn main() {
    let size = 2000.0;
    let mut r = Lcg(7);
    let mut w = World::new(v3(size / 2.0, 0.0, size / 2.0));
    for i in 0..100_000 {
        let ball = i % 4 == 0;
        let p = v3(r.f() * size, r.f() * 3.0, r.f() * size);
        let s = if ball { Shape::Ball { r: 0.3 + r.f() } } else { Shape::Cuboid { h: v3(0.2 + r.f() * 2.0, 0.2 + r.f() * 2.0, 0.2 + r.f() * 2.0) } };
        let sid = w.add_shape(s);
        w.add(sid, Iso::at(p), Groups::ALL, F_STATIC, 0);
    }
    w.update();
    let mut rays = Vec::new();
    for _ in 0..100_000 {
        let o = v3(r.f() * size, 1.6, r.f() * size);
        let a = r.f() * std::f64::consts::PI * 2.0; let e = (r.f() - 0.5) * 0.3;
        rays.push((o, v3(a.cos() * e.cos(), e.sin(), a.sin() * e.cos())));
    }
    let f = Filter::default();
    // the batched path (Morton-sorted) on the same rays
    let mut flat = Vec::new();
    for &(o, d) in &rays { flat.extend_from_slice(&[o.x, o.y, o.z, d.x, d.y, d.z, 100.0]); }
    let mut out = vec![0.0; 6 * rays.len()];
    let wp: *mut World = &mut w;
    for _ in 0..3 {
        let t0 = Instant::now();
        let h = unsafe { wck_collide::ffi::col_cast_rays(wp, rays.len() as u32, flat.as_ptr(), 0, !0, !0, !0, 0, std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), out.as_mut_ptr()) };
        let t1 = t0.elapsed();
        let t0 = Instant::now();
        let b = unsafe { wck_collide::ffi::col_cast_rays(wp, rays.len() as u32, flat.as_ptr(), 2, !0, !0, !0, 0, std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), out.as_mut_ptr()) };
        println!("batched: closest {:?} ({h})  blocked {:?} ({b})", t1, t0.elapsed());
    }
    let w = unsafe { &mut *wp };
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut hits = 0;
        for &(o, d) in &rays { if w.cast_ray(o, d, 100.0, true, &f).is_some() { hits += 1; } }
        let t1 = t0.elapsed();
        let t0 = Instant::now();
        let mut bl = 0;
        for &(o, d) in &rays { if w.ray_blocked(o, d, 100.0, &f) { bl += 1; } }
        println!("closest {:?} ({hits})  blocked {:?} ({bl})  depth {}", t1, t0.elapsed(), w.stat.depth());
    }
    let _ = V3::ZERO;
}
