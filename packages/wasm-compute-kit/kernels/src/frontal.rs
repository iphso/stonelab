//! Resident multifrontal LU: the assembly tree, the contribution blocks in
//! flight and (for the serial path) the factors all stay in linear memory; the
//! TS side hands over A's values and gets solutions back.
//!
//! The tree comes from the caller (any symbolic analysis that produces fronts
//! in a postorder where every assembly subtree is a contiguous range -- e.g.
//! StoneLab's nested dissection, frontal.ts `plan()`):
//!   front x: size m[x], own (first) unknowns k[x]
//!   A's entries assembled by x: ent_off[ent_ptr[x]..ent_ptr[x+1]] (offsets in its m x m front)
//!   children of x, in assembly order: child[child_ptr[x]..], each with a map
//!     maps[map_ptr[ci]..map_ptr[ci+1]] of its contribution rows -> x's local index
//!   global unknowns of x (for solve only): vars[var_ptr[x]..var_ptr[x+1]]
//! Factors are packed per front as in frontal.ts: k(2m-k) values (rows 0..k-1
//! of the factored front, then L21 as (m-k) x k) at f_off[x]; pivots at k_off[x].
//!
//! factor_range runs fronts a..=b: the serial path is one call over the whole
//! tree; a pool worker runs its task's range, with contributions of children
//! outside the range supplied first (put_contrib) and its exported blocks read
//! back after (take_contrib). Same arithmetic per front as FrontFactor and as
//! frontal.ts factorNode, so every path gives bitwise the same factors.

use crate::dense::lu_front_mt;

pub struct Multifrontal {
    nn: usize,
    n: usize,
    m: Vec<u32>,
    k: Vec<u32>,
    ent_ptr: Vec<u32>,
    ent_off: Vec<u32>,
    child_ptr: Vec<u32>,
    child: Vec<u32>,
    map_ptr: Vec<u32>,
    maps: Vec<u32>,
    var_ptr: Vec<u32>,
    vars: Vec<u32>,
    f_off: Vec<usize>,
    k_off: Vec<usize>,
    contrib: Vec<Vec<f64>>,
    front: Vec<f64>,
    work: Vec<f64>,
    fail_col: i32,
    // parallel paths (native only): subtree root / first front of its subtree, per front
    parent: Vec<i64>,
    first: Vec<usize>,
    cost: Vec<f64>,
    tasks: Option<(usize, Tasks)>,
}

/// Disjoint subtrees run side by side (postorder ranges lo..=hi, largest first); every other
/// front is a "top" front, run after them in order.
struct Tasks {
    ranges: Vec<(usize, usize)>,
    in_task: Vec<i64>,          // per front: its task, or -1 (a top front)
    maxm: Vec<usize>,           // per task: its largest front
    owner: Vec<u32>,            // per unknown: the front that eliminates it (empty without vars)
}

unsafe fn vec_u32(p: *const u32, n: usize) -> Vec<u32> {
    if n == 0 { Vec::new() } else { std::slice::from_raw_parts(p, n).to_vec() }
}

/// The tree arrays one front's factorization reads (shared by every thread).
#[derive(Clone, Copy)]
struct Tree<'a> {
    m: &'a [u32],
    k: &'a [u32],
    ent_ptr: &'a [u32],
    ent_off: &'a [u32],
    child_ptr: &'a [u32],
    child: &'a [u32],
    map_ptr: &'a [u32],
    maps: &'a [u32],
    f_off: &'a [usize],
    k_off: &'a [usize],
}

impl Tree<'_> {
    /// Assemble, factor and pack front x (workspace f: at least m^2), taking its children's
    /// contribution blocks and leaving its own. vals/buf/perm hold entries / factors / pivots from
    /// entry v0, factor offset f0, pivot offset k0 on. -1, the own column with no pivot, or -2 (a
    /// child's block missing).
    #[allow(clippy::too_many_arguments)]
    unsafe fn factor_front(self, x: usize, f: *mut f64, vals: *const f64, v0: usize, tiny: f64, buf: *mut f64, f0: usize,
                           perm: *mut i32, k0: usize, contrib: *mut Vec<f64>, threads: usize) -> i32 {
        let (m, k) = (self.m[x] as usize, self.k[x] as usize);
        std::ptr::write_bytes(f, 0, m * m);
        for t in self.ent_ptr[x] as usize..self.ent_ptr[x + 1] as usize {
            *f.add(self.ent_off[t] as usize) += *vals.add(t - v0);
        }
        for ci in self.child_ptr[x] as usize..self.child_ptr[x + 1] as usize {
            let c = self.child[ci] as usize;
            let cblock = std::mem::take(&mut *contrib.add(c));
            let map = &self.maps[self.map_ptr[ci] as usize..self.map_ptr[ci + 1] as usize];
            let mc = map.len();
            if cblock.len() != mc * mc {
                return -2;
            }
            for r in 0..mc {
                let fr = f.add(map[r] as usize * m);
                let cr = &cblock[r * mc..(r + 1) * mc];
                for q in 0..mc {
                    *fr.add(*map.get_unchecked(q) as usize) += *cr.get_unchecked(q);
                }
            }
        }
        let fail = lu_front_mt(f, m, k, perm.add(self.k_off[x] - k0), tiny, threads);
        if fail >= 0 {
            return fail;
        }
        let o = buf.add(self.f_off[x] - f0);
        std::ptr::copy_nonoverlapping(f, o, k * m);
        let lo = o.add(k * m);
        let mc = m - k;
        for i in 0..mc {
            std::ptr::copy_nonoverlapping(f.add((i + k) * m), lo.add(i * k), k);
        }
        if mc > 0 {
            let mut cb = vec![0.0f64; mc * mc];
            for i in 0..mc {
                std::ptr::copy_nonoverlapping(f.add((i + k) * m + k), cb.as_mut_ptr().add(i * mc), mc);
            }
            *contrib.add(x) = cb;
        }
        -1
    }
}

/// A raw pointer shared by the worker threads (each touches its own parts of the data).
struct Sp<T>(*mut T);
impl<T> Clone for Sp<T> {
    fn clone(&self) -> Self { *self }
}
impl<T> Copy for Sp<T> {}
unsafe impl<T> Send for Sp<T> {}
unsafe impl<T> Sync for Sp<T> {}
impl<T> Sp<T> {
    fn get(self) -> *mut T { self.0 }
}

/// Run every task (largest first, dynamically assigned) on up to `threads` threads, each with
/// its own workspace; the failures the tasks return.
fn run_tasks<F>(threads: usize, tasks: &Tasks, f: F) -> Vec<(usize, i32)>
where
    F: Fn(usize, &mut Vec<f64>) -> Option<(usize, i32)> + Sync,
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let next = AtomicUsize::new(0);
    let fails = Mutex::new(Vec::new());
    let nt = tasks.ranges.len();
    let work = || {
        let mut ws = Vec::new();
        loop {
            let ti = next.fetch_add(1, Ordering::Relaxed);
            if ti >= nt {
                break;
            }
            if let Some(e) = f(ti, &mut ws) {
                fails.lock().unwrap().push(e);
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|sc| {
        for _ in 1..threads.min(nt) {
            sc.spawn(work);
        }
        work();
    });
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        work();
    }
    fails.into_inner().unwrap()
}

/// The arrays a solve reads, with solve()'s per-front operations.
#[derive(Clone, Copy)]
struct SolveView<'a> {
    m: &'a [u32],
    k: &'a [u32],
    var_ptr: &'a [u32],
    vars: &'a [u32],
    f_off: &'a [usize],
    k_off: &'a [usize],
}

impl SolveView<'_> {
    /// Front x's forward step (solve()'s first loop body); upd(v, s): y[v] -= s for its other unknowns.
    #[inline]
    unsafe fn forward(self, x: usize, w: *mut f64, buf: *const f64, perm: *const i32, y: *mut f64, mut upd: impl FnMut(u32, f64)) {
        let (m, k) = (self.m[x] as usize, self.k[x] as usize);
        let vars = self.vars.as_ptr().add(self.var_ptr[x] as usize);
        let o = buf.add(self.f_off[x]);
        let po = perm.add(self.k_off[x]);
        let lo = o.add(k * m);
        for t in 0..k { *w.add(t) = *y.add(*vars.add(t) as usize); }
        for p in 0..k {
            let ip = *po.add(p) as usize;
            if ip != p { std::ptr::swap(w.add(p), w.add(ip)); }
        }
        for i in 1..k {
            let mut s = *w.add(i);
            let ri = o.add(i * m);
            for q in 0..i { s -= *ri.add(q) * *w.add(q); }
            *w.add(i) = s;
        }
        for t in 0..k { *y.add(*vars.add(t) as usize) = *w.add(t); }
        for i in k..m {
            let ri = lo.add((i - k) * k);
            let mut s = 0.0f64;
            for q in 0..k { s += *ri.add(q) * *w.add(q); }
            upd(*vars.add(i), s);
        }
    }

    /// Front x's backward step (solve()'s second loop body).
    #[inline]
    unsafe fn backward(self, x: usize, buf: *const f64, y: *mut f64) {
        let (m, k) = (self.m[x] as usize, self.k[x] as usize);
        let vars = self.vars.as_ptr().add(self.var_ptr[x] as usize);
        let o = buf.add(self.f_off[x]);
        for i in (0..k).rev() {
            let ri = o.add(i * m);
            let mut s = *y.add(*vars.add(i) as usize);
            for q in i + 1..m { s -= *ri.add(q) * *y.add(*vars.add(q) as usize); }
            *y.add(*vars.add(i) as usize) = s / *ri.add(i);
        }
    }
}

impl Multifrontal {
    /// From the tree arrays (layout in the module comment); var_ptr/vars empty if never solved.
    #[allow(clippy::too_many_arguments)]
    pub fn new(nn: usize, n: usize, m: Vec<u32>, k: Vec<u32>, ent_ptr: Vec<u32>, ent_off: Vec<u32>, child_ptr: Vec<u32>,
               child: Vec<u32>, map_ptr: Vec<u32>, maps: Vec<u32>, var_ptr: Vec<u32>, vars: Vec<u32>) -> Multifrontal {
        let mut f_off = vec![0usize; nn + 1];
        let mut k_off = vec![0usize; nn + 1];
        let mut maxm = 1usize;
        for x in 0..nn {
            let (mm, kk) = (m[x] as usize, k[x] as usize);
            f_off[x + 1] = f_off[x] + kk * (2 * mm - kk);
            k_off[x + 1] = k_off[x] + kk;
            maxm = maxm.max(mm);
        }
        let mut parent = vec![-1i64; nn];
        let mut first: Vec<usize> = (0..nn).collect();
        let mut cost = vec![0.0f64; nn];
        for x in 0..nn {
            let (mm, kk) = (m[x] as f64, k[x] as f64);
            cost[x] += kk * mm * mm;
            for ci in child_ptr[x] as usize..child_ptr[x + 1] as usize {
                let c = child[ci] as usize;
                parent[c] = x as i64;
                first[x] = first[x].min(first[c]);
                cost[x] += cost[c];
            }
        }
        Multifrontal {
            nn, n, m, k, ent_ptr, ent_off, child_ptr, child, map_ptr, maps, var_ptr, vars, f_off, k_off,
            contrib: (0..nn).map(|_| Vec::new()).collect(),
            front: vec![0.0; maxm * maxm],
            work: vec![0.0; maxm],
            fail_col: -1,
            parent, first, cost, tasks: None,
        }
    }

    pub fn nn(&self) -> usize { self.nn }
    pub fn fail_col(&self) -> i32 { self.fail_col }
    /// Drop every pending contribution block.
    pub fn clear(&mut self) { for c in self.contrib.iter_mut() { *c = Vec::new(); } }

    pub fn factor_size(&self) -> usize { self.f_off[self.nn] }
    pub fn perm_size(&self) -> usize { self.k_off[self.nn] }

    /// Fronts a..=b. vals: A's values for those fronts (entries ent_ptr[a]..ent_ptr[b+1]);
    /// buf/perm: their packed factors, offsets relative to front a.
    /// Returns -1, or the front with no pivot (fail_col says which own column), or -2 if a
    /// child's contribution block is missing.
    pub unsafe fn factor_range(&mut self, a: usize, b: usize, vals: *const f64, tiny: f64, buf: *mut f64, perm: *mut i32) -> i32 {
        let (f0, k0, v0) = (self.f_off[a], self.k_off[a], self.ent_ptr[a] as usize);
        let contrib = self.contrib.as_mut_ptr();
        let f = self.front.as_mut_ptr();
        let t = self.tree();
        let mut fail = (-1i32, -1i32);
        for x in a..=b {
            let r = t.factor_front(x, f, vals, v0, tiny, buf, f0, perm, k0, contrib, 1);
            if r == -2 {
                return -2;
            }
            if r >= 0 {
                fail = (x as i32, r);
                break;
            }
        }
        if fail.0 >= 0 {
            self.fail_col = fail.1;
        }
        fail.0
    }

    /// The subtree split for `threads` (cached): subtrees of at most 1 / (8 threads) of the
    /// work become tasks, the fronts above them stay serial.
    fn plan_tasks(&mut self, threads: usize) {
        if matches!(self.tasks, Some((t, _)) if t == threads) {
            return;
        }
        let nn = self.nn;
        let total: f64 = (0..nn).filter(|&x| self.parent[x] < 0).map(|x| self.cost[x]).sum();
        let target = total / (8 * threads) as f64;
        let mut stack: Vec<usize> = (0..nn).rev().filter(|&x| self.parent[x] < 0).collect();
        let mut ranges = Vec::new();
        while let Some(x) = stack.pop() {
            let (c0, c1) = (self.child_ptr[x] as usize, self.child_ptr[x + 1] as usize);
            if self.cost[x] <= target || c0 == c1 {
                ranges.push((self.first[x], x));
            } else {
                for ci in (c0..c1).rev() {
                    stack.push(self.child[ci] as usize);
                }
            }
        }
        ranges.sort_by(|a, b| self.cost[b.1].partial_cmp(&self.cost[a.1]).unwrap().then(a.0.cmp(&b.0)));
        let mut in_task = vec![-1i64; nn];
        let mut maxm = vec![1usize; ranges.len()];
        for (ti, &(lo, hi)) in ranges.iter().enumerate() {
            for x in lo..=hi {
                in_task[x] = ti as i64;
                maxm[ti] = maxm[ti].max(self.m[x] as usize);
            }
        }
        let owner = if self.vars.is_empty() { Vec::new() } else { self.owner() };
        self.tasks = Some((threads, Tasks { ranges, in_task, maxm, owner }));
    }

    /// The whole tree's factorization with independent subtrees on `threads` threads: bitwise
    /// factor_range(0, nn - 1, ..) (the same fronts, each factored by the same code from the
    /// same children's blocks; the first failing front in tree order is the one reported).
    pub unsafe fn factor_par(&mut self, vals: *const f64, tiny: f64, buf: *mut f64, perm: *mut i32, threads: usize) -> i32 {
        let nn = self.nn;
        if threads <= 1 || nn < 2 || cfg!(target_arch = "wasm32") {
            return self.factor_range(0, nn - 1, vals, tiny, buf, perm);
        }
        self.plan_tasks(threads);
        let contrib = Sp(self.contrib.as_mut_ptr());
        let (vals_, buf_, perm_) = (Sp(vals as *mut f64), Sp(buf), Sp(perm));
        let front = self.front.as_mut_ptr();
        let t = self.tree();
        let tasks = &self.tasks.as_ref().unwrap().1;
        let fails = run_tasks(threads, tasks, |ti, ws: &mut Vec<f64>| {
            let (lo, hi) = tasks.ranges[ti];
            let mm = tasks.maxm[ti];
            if ws.len() < mm * mm {
                ws.resize(mm * mm, 0.0);
            }
            for x in lo..=hi {
                let r = t.factor_front(x, ws.as_mut_ptr(), vals_.get(), 0, tiny, buf_.get(), 0, perm_.get(), 0, contrib.get(), 1);
                if r != -1 {
                    return Some((x, r));
                }
            }
            None
        });
        let mut res = -1i32;
        let mut col = -1i32;
        if let Some(&(x, r)) = fails.iter().min_by_key(|f| f.0) {
            res = if r == -2 { -2 } else { x as i32 };
            col = r;
        } else {
            for x in 0..nn {
                if tasks.in_task[x] >= 0 {
                    continue;
                }
                let r = t.factor_front(x, front, vals, 0, tiny, buf, 0, perm, 0, contrib.get(), threads);
                if r != -1 {
                    res = if r == -2 { -2 } else { x as i32 };
                    col = r;
                    break;
                }
            }
        }
        if res >= 0 {
            self.fail_col = col;
        }
        res
    }

    /// solve() with independent subtrees on `threads` threads, bitwise the same: a subtree's
    /// forward updates of unknowns above it are logged and applied in tree order.
    pub unsafe fn solve_par(&mut self, buf: *const f64, perm: *const i32, y: *mut f64, threads: usize) {
        let nn = self.nn;
        if threads <= 1 || nn < 2 || cfg!(target_arch = "wasm32") {
            return self.solve(buf, perm, y);
        }
        self.plan_tasks(threads);
        let s = SolveView { m: &self.m, k: &self.k, var_ptr: &self.var_ptr, vars: &self.vars, f_off: &self.f_off,
                            k_off: &self.k_off };
        let tasks = &self.tasks.as_ref().unwrap().1;
        let (buf_, perm_, y_) = (Sp(buf as *mut f64), Sp(perm as *mut i32), Sp(y));
        let in_task = &tasks.in_task;
        // ---- forward: subtrees side by side, their updates of top fronts' unknowns logged
        let nt = tasks.ranges.len();
        let mut logs: Vec<Vec<(u32, f64)>> = (0..nt).map(|_| Vec::new()).collect();
        let logs_ = Sp(logs.as_mut_ptr());
        let owner = &tasks.owner;
        run_tasks(threads, tasks, |ti, ws: &mut Vec<f64>| {
            let (lo, hi) = tasks.ranges[ti];
            if ws.len() < tasks.maxm[ti] {
                ws.resize(tasks.maxm[ti], 0.0);
            }
            let log = &mut *logs_.get().add(ti);
            for x in lo..=hi {
                s.forward(x, ws.as_mut_ptr(), buf_.get(), perm_.get(), y_.get(), |v, d| {
                    if in_task[owner[v as usize] as usize] == ti as i64 {
                        *y_.get().add(v as usize) -= d;
                    } else {
                        log.push((v, d));
                    }
                });
            }
            None
        });
        let w = self.work.as_mut_ptr();
        let mut x = 0;
        while x < nn {
            let ti = in_task[x];
            if ti >= 0 {
                for &(v, d) in &logs[ti as usize] {
                    *y.add(v as usize) -= d;
                }
                x = tasks.ranges[ti as usize].1 + 1;
            } else {
                s.forward(x, w, buf, perm, y, |v, d| *y.add(v as usize) -= d);
                x += 1;
            }
        }
        // ---- backward: the top fronts (they read only their own and their ancestors' unknowns), then the subtrees
        for x in (0..nn).rev() {
            if in_task[x] < 0 {
                s.backward(x, buf, y);
            }
        }
        run_tasks(threads, tasks, |ti, _| {
            let (lo, hi) = tasks.ranges[ti];
            for x in (lo..=hi).rev() {
                s.backward(x, buf_.get(), y_.get());
            }
            None
        });
    }

    /// The front that eliminates each unknown.
    fn owner(&self) -> Vec<u32> {
        let mut own = vec![0u32; self.n];
        for x in 0..self.nn {
            let v0 = self.var_ptr[x] as usize;
            for t in 0..self.k[x] as usize {
                own[self.vars[v0 + t] as usize] = x as u32;
            }
        }
        own
    }

    fn tree(&self) -> Tree {
        Tree { m: &self.m, k: &self.k, ent_ptr: &self.ent_ptr, ent_off: &self.ent_off, child_ptr: &self.child_ptr,
               child: &self.child, map_ptr: &self.map_ptr, maps: &self.maps, f_off: &self.f_off, k_off: &self.k_off }
    }

    /// x = A \ y in place (y: n values), with factors packed for the whole tree at buf / perm.
    /// The operation sequence of frontal.ts FrontalLU.solve.
    pub unsafe fn solve(&mut self, buf: *const f64, perm: *const i32, y: *mut f64) {
        let w = self.work.as_mut_ptr();
        for x in 0..self.nn {
            let (m, k) = (self.m[x] as usize, self.k[x] as usize);
            let vars = self.vars.as_ptr().add(self.var_ptr[x] as usize);
            let o = buf.add(self.f_off[x]);
            let po = perm.add(self.k_off[x]);
            let lo = o.add(k * m);
            for t in 0..k { *w.add(t) = *y.add(*vars.add(t) as usize); }
            for p in 0..k {
                let ip = *po.add(p) as usize;
                if ip != p { std::ptr::swap(w.add(p), w.add(ip)); }
            }
            for i in 1..k {
                let mut s = *w.add(i);
                let ri = o.add(i * m);
                for q in 0..i { s -= *ri.add(q) * *w.add(q); }
                *w.add(i) = s;
            }
            for t in 0..k { *y.add(*vars.add(t) as usize) = *w.add(t); }
            for i in k..m {
                let ri = lo.add((i - k) * k);
                let mut s = 0.0f64;
                for q in 0..k { s += *ri.add(q) * *w.add(q); }
                *y.add(*vars.add(i) as usize) -= s;
            }
        }
        for x in (0..self.nn).rev() {
            let (m, k) = (self.m[x] as usize, self.k[x] as usize);
            let vars = self.vars.as_ptr().add(self.var_ptr[x] as usize);
            let o = buf.add(self.f_off[x]);
            for i in (0..k).rev() {
                let ri = o.add(i * m);
                let mut s = *y.add(*vars.add(i) as usize);
                for q in i + 1..m { s -= *ri.add(q) * *y.add(*vars.add(q) as usize); }
                *y.add(*vars.add(i) as usize) = s / *ri.add(i);
            }
        }
    }
}

/// Build from the tree arrays (copied; the caller may free them after).
/// var_ptr/vars may be null (a worker that only factors ranges).
#[no_mangle]
pub unsafe extern "C" fn wck_mf_new(nn: usize, n: usize, m: *const u32, k: *const u32, ent_ptr: *const u32, ent_off: *const u32,
                                    child_ptr: *const u32, child: *const u32, map_ptr: *const u32, maps: *const u32,
                                    var_ptr: *const u32, vars: *const u32) -> *mut Multifrontal {
    let ent_ptr_ = vec_u32(ent_ptr, nn + 1);
    let child_ptr_ = vec_u32(child_ptr, nn + 1);
    let nc = child_ptr_[nn] as usize;
    let map_ptr_ = vec_u32(map_ptr, nc + 1);
    let (var_ptr_, vars_) = if var_ptr.is_null() { (Vec::new(), Vec::new()) } else {
        let vp = vec_u32(var_ptr, nn + 1);
        let nv = vp[nn] as usize;
        (vp, vec_u32(vars, nv))
    };
    let ent_off_ = vec_u32(ent_off, ent_ptr_[nn] as usize);
    let child_ = vec_u32(child, nc);
    let maps_ = vec_u32(maps, map_ptr_[nc] as usize);
    Box::into_raw(Box::new(Multifrontal::new(nn, n, vec_u32(m, nn), vec_u32(k, nn), ent_ptr_, ent_off_, child_ptr_, child_,
                                             map_ptr_, maps_, var_ptr_, vars_)))
}

#[no_mangle]
pub unsafe extern "C" fn wck_mf_free(h: *mut Multifrontal) {
    if !h.is_null() { drop(Box::from_raw(h)); }
}

/// Packed factor values / pivots for the whole tree.
#[no_mangle]
pub unsafe extern "C" fn wck_mf_factor_size(h: *const Multifrontal) -> usize { (*h).factor_size() }
#[no_mangle]
pub unsafe extern "C" fn wck_mf_perm_size(h: *const Multifrontal) -> usize { (*h).perm_size() }
/// Offset of front x's factors / pivots in the whole-tree packing.
#[no_mangle]
pub unsafe extern "C" fn wck_mf_f_off(h: *const Multifrontal, x: usize) -> usize { (*h).f_off[x] }
#[no_mangle]
pub unsafe extern "C" fn wck_mf_k_off(h: *const Multifrontal, x: usize) -> usize { (*h).k_off[x] }
#[no_mangle]
pub unsafe extern "C" fn wck_mf_fail_col(h: *const Multifrontal) -> i32 { (*h).fail_col }

#[no_mangle]
pub unsafe extern "C" fn wck_mf_factor_range(h: *mut Multifrontal, a: usize, b: usize, vals: *const f64, tiny: f64,
                                             buf: *mut f64, perm: *mut i32) -> i32 {
    (*h).factor_range(a, b, vals, tiny, buf, perm)
}

/// Supply front x's contribution block ((m-k)^2 values), factored elsewhere.
#[no_mangle]
pub unsafe extern "C" fn wck_mf_put_contrib(h: *mut Multifrontal, x: usize, c: *const f64, len: usize) {
    (*h).contrib[x] = std::slice::from_raw_parts(c, len).to_vec();
}

/// Size of front x's pending contribution block (0 if none).
#[no_mangle]
pub unsafe extern "C" fn wck_mf_contrib_len(h: *const Multifrontal, x: usize) -> usize { (*h).contrib[x].len() }

/// Copy out and drop front x's contribution block.
#[no_mangle]
pub unsafe extern "C" fn wck_mf_take_contrib(h: *mut Multifrontal, x: usize, out: *mut f64) {
    let c = std::mem::take(&mut (*h).contrib[x]);
    std::ptr::copy_nonoverlapping(c.as_ptr(), out, c.len());
}

/// Drop every pending contribution block (after a failed factorization).
#[no_mangle]
pub unsafe extern "C" fn wck_mf_clear(h: *mut Multifrontal) { (*h).clear() }

/// y = A \ y in place (n values) with whole-tree factors at buf / perm.
#[no_mangle]
pub unsafe extern "C" fn wck_mf_solve(h: *mut Multifrontal, buf: *const f64, perm: *const i32, y: *mut f64) {
    (*h).solve(buf, perm, y)
}

#[no_mangle]
pub unsafe extern "C" fn wck_mf_n(h: *const Multifrontal) -> usize { (*h).n }
