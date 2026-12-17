//! Sparse direct solve on a grid layout, symbolic analysis included: the whole
//! solver behind one handle, for callers that have a CSC matrix and the cell
//! of each unknown and nothing else (the Python binding, python/wck).
//!
//! The analysis is StoneLab's frontal.ts `FrontalLU` (constructor + plan())
//! step for step -- the dissection of the grid is the assembly tree, every
//! leaf box and separator line a front, border unknowns (cell < 0) a root
//! above the grid; a front's assembly parent is the owner of its
//! earliest-eliminated leftover unknown. Same tree, same entry order, same
//! kernels (frontal.rs), so a factorization here is bitwise the one frontal.ts
//! makes for the same matrix, natively or in wasm.
//!
//! Separators are as wide as the pattern's reach: the cell distance (max of
//! |di|, |dj|, periodic in j) that all but a stray 1/64 of the entries between
//! two grid unknowns stay within. A five-point stencil (or one with a few
//! longer links, e.g. an unknown held in a neighbour's slot) gets one-cell
//! lines: frontal.ts's tree, unchanged. A stencil two cells wide gets two-cell
//! lines, which still separate the halves (one-cell lines leave the halves
//! coupled and the fill grows ~10x). A reach above MAX_SEP keeps one-cell
//! lines. The analysis is exact whatever the width: entries a separator does
//! not cut become fill.
//!
//! A front with no acceptable pivot (pivoting stays inside its own rows) makes
//! factor() return that front; the caller falls back to a solver that pivots
//! freely.

use crate::frontal::Multifrontal;

pub struct GridLU {
    n: usize,
    nnz: usize,
    ent_q: Vec<u32>,
    vals: Vec<f64>,
    mf: Multifrontal,
    buf: Vec<f64>,
    perm: Vec<i32>,
    factored: bool,
    flops: f64,
    sep: usize,
    threads: usize,
}

struct Node {
    own: Vec<u32>,
    children: Vec<usize>,
    vars: Vec<u32>,
}

/// Widest separator the analysis uses (a reach beyond it keeps width 1).
pub const MAX_SEP: usize = 4;
/// The reach is the least width that at most 1 / STRAY of the cell-to-cell entries exceed.
pub const STRAY: usize = 64;

struct Dissect<'a> {
    head: &'a [u32],
    by_cell: &'a [u32],
    nj: usize,
    leaf: usize,
    w: usize,
    nodes: Vec<Node>,
}

impl Dissect<'_> {
    fn box_unknowns(&self, out: &mut Vec<u32>, i0: usize, i1: usize, j0: usize, j1: usize) {
        for i in i0..i1 {
            for j in j0..j1 {
                let c = i * self.nj + j;
                out.extend_from_slice(&self.by_cell[self.head[c] as usize..self.head[c + 1] as usize]);
            }
        }
    }

    fn mk(&mut self, own: Vec<u32>, kids: [i64; 2]) -> i64 {
        let children = kids.iter().filter(|&&x| x >= 0).map(|&x| x as usize).collect();
        self.nodes.push(Node { own, children, vars: Vec::new() });
        self.nodes.len() as i64 - 1
    }

    // frontal.ts `nd` (w = 1: step for step): a box, or (ring) a band periodic in j;
    // separators are w cells wide
    fn nd(&mut self, i0: usize, i1: usize, j0: usize, j1: usize, ring: bool) -> i64 {
        if i1 <= i0 || j1 <= j0 {
            return -1;
        }
        let (di, dj, w) = (i1 - i0, j1 - j0, self.w);
        if ring && dj > 4 * w {
            if dj <= 2 * di && di >= 2 * w {
                let m = (i0 + i1) >> 1;
                let a = self.nd(i0, m, j0, j1, true);
                let b = self.nd(m + w, i1, j0, j1, true);
                let mut own = Vec::new();
                self.box_unknowns(&mut own, m, m + w, j0, j1);
                return self.mk(own, [a, b]);
            }
            let m = (j0 + j1) >> 1;
            let a = self.nd(i0, i1, j0 + w, m, false);
            let b = self.nd(i0, i1, m + w, j1, false);
            let mut own = Vec::new();
            self.box_unknowns(&mut own, i0, i1, m, m + w);
            self.box_unknowns(&mut own, i0, i1, j0, j0 + w);
            return self.mk(own, [a, b]);
        }
        if di * dj <= self.leaf || (di <= 2 * w && dj <= 2 * w) {
            let mut own = Vec::new();
            self.box_unknowns(&mut own, i0, i1, j0, j1);
            return self.mk(own, [-1, -1]);
        }
        let mut sep = Vec::new();
        let (a, b) = if di >= dj {
            let m = (i0 + i1) >> 1;
            let a = self.nd(i0, m, j0, j1, false);
            let b = self.nd(m + w, i1, j0, j1, false);
            self.box_unknowns(&mut sep, m, m + w, j0, j1);
            (a, b)
        } else {
            let m = (j0 + j1) >> 1;
            let a = self.nd(i0, i1, j0, m, false);
            let b = self.nd(i0, i1, m + w, j1, false);
            self.box_unknowns(&mut sep, i0, i1, m, m + w);
            (a, b)
        };
        self.mk(sep, [a, b])
    }
}

/// Postorder of the trees rooted at `roots`, children in order (iterative).
fn postorder(nodes: &[Node], roots: impl Iterator<Item = usize>, out: &mut Vec<usize>) {
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for r in roots {
        stack.push((r, 0));
        while let Some(top) = stack.last_mut() {
            let kids = &nodes[top.0].children;
            if top.1 < kids.len() {
                let c = kids[top.1];
                top.1 += 1;
                stack.push((c, 0));
            } else {
                out.push(top.0);
                stack.pop();
            }
        }
    }
}

impl GridLU {
    /// Symbolic analysis of pattern (col_ptr, row_idx) on an ni x nj grid; None if
    /// the layout does not place every unknown.
    pub fn analyze(n: usize, col_ptr: &[u32], row_idx: &[u32], cell_i: &[i32], cell_j: &[i32], ni: usize, nj: usize,
                   periodic_j: bool, leaf: usize) -> Option<GridLU> {
        let nnz = col_ptr[n] as usize;
        // ---- the layout and the pattern must be in range (bad input: None, never an out-of-bounds access)
        if row_idx.len() != nnz || (0..n).any(|j| col_ptr[j] > col_ptr[j + 1]) || row_idx.iter().any(|&i| i as usize >= n) {
            return None;
        }
        if (0..n).any(|u| cell_i[u] >= 0 && (cell_i[u] as usize >= ni || cell_j[u] < 0 || cell_j[u] as usize >= nj)) {
            return None;
        }
        // ---- separator width: the pattern's reach in cells (see the module comment)
        let mut hist = [0usize; MAX_SEP + 2];      // cell-to-cell entries by reach (last: beyond MAX_SEP)
        for j in 0..n {
            if cell_i[j] < 0 {
                continue;
            }
            for q in col_ptr[j] as usize..col_ptr[j + 1] as usize {
                let i = row_idx[q] as usize;
                if cell_i[i] < 0 {
                    continue;
                }
                let di = (cell_i[i] - cell_i[j]).unsigned_abs() as usize;
                let mut dj = (cell_j[i] - cell_j[j]).unsigned_abs() as usize;
                if periodic_j {
                    dj = dj.min(nj - dj);
                }
                hist[di.max(dj).min(MAX_SEP + 1)] += 1;
            }
        }
        let total: usize = hist.iter().sum();
        let mut w = 1;
        let mut beyond = total - hist[0] - hist[1];
        while w < MAX_SEP && beyond * STRAY > total {
            w += 1;
            beyond -= hist[w];
        }
        if beyond * STRAY > total {
            w = 1;
        }
        // ---- unknowns by cell
        let nc = ni * nj;
        let mut head = vec![0u32; nc + 1];
        for u in 0..n {
            if cell_i[u] >= 0 {
                head[cell_i[u] as usize * nj + cell_j[u] as usize + 1] += 1;
            }
        }
        for c in 0..nc {
            head[c + 1] += head[c];
        }
        let mut fillp = head[..nc].to_vec();
        let mut by_cell = vec![0u32; head[nc] as usize];
        for u in 0..n {
            if cell_i[u] >= 0 {
                let c = cell_i[u] as usize * nj + cell_j[u] as usize;
                by_cell[fillp[c] as usize] = u as u32;
                fillp[c] += 1;
            }
        }
        // ---- dissection tree
        let mut d = Dissect { head: &head, by_cell: &by_cell, nj, leaf, w, nodes: Vec::new() };
        let mut root = d.nd(0, ni, 0, nj, periodic_j);
        let border: Vec<u32> = (0..n as u32).filter(|&u| cell_i[u as usize] < 0).collect();
        if !border.is_empty() {
            root = d.mk(border, [root, -1]);
        }
        let mut nodes = d.nodes;
        if root < 0 {
            return None;
        }
        // ---- postorder + elimination positions
        let mut post = Vec::with_capacity(nodes.len());
        postorder(&nodes, std::iter::once(root as usize), &mut post);
        let mut pos = vec![-1i64; n];
        let mut p = 0i64;
        for &id in &post {
            for &u in &nodes[id].own {
                pos[u as usize] = p;
                p += 1;
            }
        }
        if p as usize != n {
            return None;
        }
        // ---- symmetric pattern adjacency (A + A^T)
        let mut deg = vec![0u32; n + 1];
        for j in 0..n {
            for q in col_ptr[j] as usize..col_ptr[j + 1] as usize {
                let i = row_idx[q] as usize;
                if i != j {
                    deg[i + 1] += 1;
                    deg[j + 1] += 1;
                }
            }
        }
        for i in 0..n {
            deg[i + 1] += deg[i];
        }
        let mut adj = vec![0u32; deg[n] as usize];
        let mut at = deg[..n].to_vec();
        for j in 0..n {
            for q in col_ptr[j] as usize..col_ptr[j + 1] as usize {
                let i = row_idx[q] as usize;
                if i != j {
                    adj[at[i] as usize] = j as u32;
                    at[i] += 1;
                    adj[at[j] as usize] = i as u32;
                    at[j] += 1;
                }
            }
        }
        // ---- front structures, bottom-up (assembly parent = owner of the earliest leftover unknown)
        let mut owner = vec![0usize; n];
        for &id in &post {
            for &u in &nodes[id].own {
                owner[u as usize] = id;
            }
        }
        let mut dyn_: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        let mut mark = vec![usize::MAX; n];
        let mut ext: Vec<u32> = Vec::new();
        for &id in &post {
            nodes[id].children = std::mem::take(&mut dyn_[id]);
            let mut max_own = -1i64;
            for &u in &nodes[id].own {
                mark[u as usize] = id;
                max_own = max_own.max(pos[u as usize]);
            }
            ext.clear();
            {
                let mut take = |v: u32, ext: &mut Vec<u32>| {
                    if mark[v as usize] != id && pos[v as usize] > max_own {
                        mark[v as usize] = id;
                        ext.push(v);
                    }
                };
                for &u in &nodes[id].own {
                    for q in deg[u as usize] as usize..deg[u as usize + 1] as usize {
                        take(adj[q], &mut ext);
                    }
                }
                for &c in &nodes[id].children {
                    let (cv, ck) = (&nodes[c].vars, nodes[c].own.len());
                    for &v in &cv[ck..] {
                        take(v, &mut ext);
                    }
                }
            }
            ext.sort_by_key(|&v| pos[v as usize]);
            let node = &mut nodes[id];
            node.own.sort_by_key(|&v| pos[v as usize]);
            node.vars = node.own.iter().chain(ext.iter()).copied().collect();
            if let Some(&e) = ext.first() {
                dyn_[owner[e as usize]].push(id);
            }
        }
        // ---- plan(): fronts in a postorder of the assembly tree itself
        let nn = post.len();
        let mut is_child = vec![false; nodes.len()];
        for nd in &nodes {
            for &c in &nd.children {
                is_child[c] = true;
            }
        }
        let mut order = Vec::with_capacity(nn);
        postorder(&nodes, post.iter().copied().filter(|&r| !is_child[r]), &mut order);
        if order.len() != nn {
            return None;
        }
        let mut x_of = vec![0u32; nodes.len()];
        for (x, &id) in order.iter().enumerate() {
            x_of[id] = x as u32;
        }
        let mut owner_x = vec![0u32; n];
        for (x, &id) in order.iter().enumerate() {
            for &u in &nodes[id].own {
                owner_x[u as usize] = x as u32;
            }
        }
        let front_of = |i: usize, j: usize| if pos[i] < pos[j] { owner_x[i] } else { owner_x[j] } as usize;
        let mut ent_ptr = vec![0u32; nn + 1];
        for j in 0..n {
            for q in col_ptr[j] as usize..col_ptr[j + 1] as usize {
                ent_ptr[front_of(row_idx[q] as usize, j) + 1] += 1;
            }
        }
        for x in 0..nn {
            ent_ptr[x + 1] += ent_ptr[x];
        }
        let mut at = ent_ptr[..nn].to_vec();
        let mut ent_q = vec![0u32; nnz];
        let mut col_of = vec![0u32; nnz];
        for j in 0..n {
            for q in col_ptr[j] as usize..col_ptr[j + 1] as usize {
                let x = front_of(row_idx[q] as usize, j);
                ent_q[at[x] as usize] = q as u32;
                at[x] += 1;
                col_of[q] = j as u32;
            }
        }
        let mut local = vec![-1i64; n];
        let (mut m, mut k) = (vec![0u32; nn], vec![0u32; nn]);
        let mut ent_off = vec![0u32; nnz];
        let (mut child_ptr, mut child, mut map_ptr, mut maps) = (vec![0u32; nn + 1], Vec::new(), vec![0u32], Vec::new());
        let (mut var_ptr, mut vars) = (vec![0u32; nn + 1], Vec::new());
        let mut flops = 0.0f64;
        for x in 0..nn {
            let nd = &nodes[order[x]];
            let (mx, kx) = (nd.vars.len(), nd.own.len());
            m[x] = mx as u32;
            k[x] = kx as u32;
            for (t, &v) in nd.vars.iter().enumerate() {
                local[v as usize] = t as i64;
            }
            for t in ent_ptr[x] as usize..ent_ptr[x + 1] as usize {
                let q = ent_q[t] as usize;
                ent_off[t] = (local[row_idx[q] as usize] * mx as i64 + local[col_of[q] as usize]) as u32;
            }
            for &c in &nd.children {
                let cn = &nodes[c];
                child.push(x_of[c]);
                maps.extend(cn.vars[cn.own.len()..].iter().map(|&u| local[u as usize] as u32));
                map_ptr.push(maps.len() as u32);
            }
            child_ptr[x + 1] = child.len() as u32;
            for &v in &nd.vars {
                local[v as usize] = -1;
            }
            vars.extend_from_slice(&nd.vars);
            var_ptr[x + 1] = vars.len() as u32;
            for p in 0..kx {
                flops += 2.0 * ((mx - p) * (mx - p)) as f64;
            }
        }
        let mf = Multifrontal::new(nn, n, m, k, ent_ptr, ent_off, child_ptr, child, map_ptr, maps, var_ptr, vars);
        Some(GridLU { n, nnz, ent_q, vals: vec![0.0; nnz], buf: Vec::new(), perm: Vec::new(), mf, factored: false, flops, sep: w, threads: 1 })
    }

    /// Numeric factorization (same pattern as the analysis). -1 on success, else the
    /// front with no pivot (fail_col says which own column), -2 on an internal error.
    pub fn factor(&mut self, val: &[f64], piv_tol: f64) -> i32 {
        // frontal.ts absMax: Math.max propagates a NaN
        let mut s = 0.0f64;
        for &v in val {
            let a = v.abs();
            s = if s.is_nan() || a.is_nan() { f64::NAN } else if a > s { a } else { s };
        }
        let tiny = piv_tol * s;
        for (t, &q) in self.ent_q.iter().enumerate() {
            self.vals[t] = val[q as usize];
        }
        if self.buf.is_empty() {
            self.buf = vec![0.0; self.mf.factor_size().max(1)];
            self.perm = vec![0; self.mf.perm_size().max(1)];
        }
        self.factored = false;
        let r = unsafe {
            self.mf.factor_par(self.vals.as_ptr(), tiny, self.buf.as_mut_ptr(), self.perm.as_mut_ptr(), self.threads)
        };
        if r != -1 {
            self.mf.clear();
        } else {
            self.factored = true;
        }
        r
    }

    /// y = A \ y in place. False if not factored.
    pub fn solve(&mut self, y: &mut [f64]) -> bool {
        if !self.factored {
            return false;
        }
        unsafe { self.mf.solve_par(self.buf.as_ptr(), self.perm.as_ptr(), y.as_mut_ptr(), self.threads) };
        true
    }
}

unsafe fn sl<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { std::slice::from_raw_parts(p, n) }
}

/// Analyze CSC pattern (col_ptr: n+1, row_idx: nnz; u32) on a grid layout
/// (cell_i/cell_j per unknown, i32, cell_i < 0 = border unknown). Null on a bad layout.
#[no_mangle]
pub unsafe extern "C" fn wck_gl_new(n: usize, col_ptr: *const u32, row_idx: *const u32, cell_i: *const i32, cell_j: *const i32,
                                    ni: usize, nj: usize, periodic_j: u32, leaf: usize) -> *mut GridLU {
    if col_ptr.is_null() || (n > 0 && (cell_i.is_null() || cell_j.is_null())) {
        return std::ptr::null_mut();
    }
    let cp = sl(col_ptr, n + 1);
    if cp[n] > 0 && row_idx.is_null() {
        return std::ptr::null_mut();
    }
    match GridLU::analyze(n, cp, sl(row_idx, cp[n] as usize), sl(cell_i, n), sl(cell_j, n), ni, nj, periodic_j != 0, leaf) {
        Some(g) => Box::into_raw(Box::new(g)),
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn wck_gl_free(h: *mut GridLU) {
    if !h.is_null() { drop(Box::from_raw(h)); }
}

/// Factor with A's values (nnz, CSC order); pivots below piv_tol * max|A| fail.
/// -3 on a null handle (a freed GridLU) or null values.
#[no_mangle]
pub unsafe extern "C" fn wck_gl_factor(h: *mut GridLU, val: *const f64, piv_tol: f64) -> i32 {
    if h.is_null() || (val.is_null() && (*h).nnz > 0) {
        return -3;
    }
    let g = &mut *h;
    g.factor(sl(val, g.nnz), piv_tol)
}

/// y = A \ y in place (n values); 0 if not factored (or a null handle).
#[no_mangle]
pub unsafe extern "C" fn wck_gl_solve(h: *mut GridLU, y: *mut f64) -> u32 {
    if h.is_null() || y.is_null() {
        return 0;
    }
    let g = &mut *h;
    g.solve(std::slice::from_raw_parts_mut(y, g.n)) as u32
}

#[no_mangle]
pub unsafe extern "C" fn wck_gl_n(h: *const GridLU) -> usize { (*h).n }
#[no_mangle]
pub unsafe extern "C" fn wck_gl_nnz(h: *const GridLU) -> usize { (*h).nnz }
#[no_mangle]
pub unsafe extern "C" fn wck_gl_fronts(h: *const GridLU) -> usize { (*h).mf.nn() }
#[no_mangle]
pub unsafe extern "C" fn wck_gl_flops(h: *const GridLU) -> f64 { (*h).flops }
#[no_mangle]
pub unsafe extern "C" fn wck_gl_factor_size(h: *const GridLU) -> usize { (*h).mf.factor_size() }
#[no_mangle]
pub unsafe extern "C" fn wck_gl_fail_col(h: *const GridLU) -> i32 { (*h).mf.fail_col() }
/// Threads for factor and solve (native builds; wasm runs one): the same bits for any count.
#[no_mangle]
pub unsafe extern "C" fn wck_gl_set_threads(h: *mut GridLU, threads: usize) {
    if !h.is_null() {
        (*h).threads = threads.max(1);
    }
}

/// Separator width the analysis chose (the pattern's reach, see the module comment).
#[no_mangle]
pub unsafe extern "C" fn wck_gl_sep(h: *const GridLU) -> usize { (*h).sep }
