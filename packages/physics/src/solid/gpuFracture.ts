// Breaking a heterogeneous orthotropic voxel part: explicit dynamics, total Lagrangian, f32 on the GPU.
//
// Trilinear hexes with one integration point; St Venant-Kirchhoff on the Green-Lagrange strain, so pieces
// may turn freely; hourglass modes carry a cube's own bending and twist energy (Flanagan-Belytschko form,
// one coefficient per mode, so rotation does not change it). Each element has a material frame turned
// about z and three candidate crack planes, normal to its axes 1, 2, 3 (for a print: across the bead,
// between beads, between layers). Plane i opens when its traction reaches
//     sqrt(<s_ii>^2 + (T_i/S_i)^2 (s_ij^2 + s_ik^2)) = T_i
// and then softens linearly to zero over the fracture energy G_i (crack band: the strain at zero is
// scaled by the element's size, so energy per area does not follow the grid). Compression closes cracks.
// An optional limit on compression along each axis is the one other failure.
// Brittle only: no plasticity, no rate effect, no contact between pieces. Speeds are far above a test
// machine's so that the run is short; `inertia` in the readout says how far from quasi-static it was.
//
// Units: mm, ms, g, N, MPa.

export interface OrthoBreak {
  E: readonly [number, number, number]; G: readonly [number, number, number]; // G12 G13 G23
  nu: readonly [number, number, number]; // nu12 nu13 nu23
  T: readonly [number, number, number]; S: readonly [number, number, number]; Gc: readonly [number, number, number];
  /** Past this compression along an axis its stiffness drops to 5 % (reversible: no set is kept; none at all would
   *  localize, since shortening already lowers the load a given stress carries). Default: no limit. */
  crush?: readonly [number, number, number];
}
export interface BreakModel {
  nx: number; ny: number; nz: number; h: readonly [number, number, number]; origin: readonly [number, number, number];
  /** Per cell of the box: palette entry, -1 empty; angle of axis 1 from x; fill fraction (mass). */
  mat: Int32Array; angle: Float32Array; phi: Float32Array;
  palette: readonly OrthoBreak[];
  /** g/mm^3 of solid material. */
  density: number;
  /** Per axis: null free, else a velocity multiplier (0 holds). `dir`: driven along it, free across it. Undefined: free node. */
  grip(x: readonly [number, number, number]): readonly [number | null, number | null, number | null] | { readonly dir: readonly [number, number, number] } | undefined;
}
export interface BreakOptions {
  /** mm/ms at full speed, reached after `ramp` ms. */
  speed: number; ramp: number;
  /** Mass-proportional damping, 1/ms. */
  damping?: number; safety?: number;
}
export interface BreakRead { t: number; /** grip travel at multiplier 1, mm */ travel: number; /** mean over the steps since last read; force the moving grips feel, N, signed along their motion */ force: number; /** the part pulling on the held grips, same sign */ held: number; kinetic: number }

/** Floats per palette entry in `mt`; the softening ratios are at 15..17. */
export const MATF = 24;
const WGSL = /* wgsl */ `
struct P { dt: f32, g: vec3f, V: f32, alpha: f32, nE: u32, nN: u32, kh: vec4f, vel: vec4f };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> u: array<vec4f>;
@group(0) @binding(2) var<storage, read> conn: array<u32>;
@group(0) @binding(3) var<storage, read> ep: array<vec4f>;
@group(0) @binding(4) var<storage, read> mt: array<f32>;
@group(0) @binding(5) var<storage, read_write> st: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> o: array<f32>;
fn nrm(s: vec3f, e: vec3f, m: vec3f, Es: vec3f) -> vec3f { // Q (I+N)^-1 Q eps, Q = sqrt(E e)
  let q = sqrt(Es * e); let r = sqrt(e);
  let a = m.x*r.x*r.y; let b = m.y*r.x*r.z; let c = m.z*r.y*r.z; let x = q * s;
  let det = 1.0 - a*a - b*b - c*c - 2.0*a*b*c;
  return q * vec3f((1.0-c*c)*x.x + (a+b*c)*x.y + (b+a*c)*x.z, (a+b*c)*x.x + (1.0-b*b)*x.y + (c+a*b)*x.z, (b+a*c)*x.x + (c+a*b)*x.y + (1.0-a*a)*x.z) / det;
}
fn dmg(r: vec3f, rf: vec3f) -> vec3f { return clamp(rf/(rf-1.0)*(1.0-1.0/max(r, vec3f(1.0))), vec3f(0.0), vec3f(1.0)); }
@compute @workgroup_size(64) fn element(@builtin(global_invocation_id) id: vec3u) {
  let e = id.x; if (e >= p.nE) { return; }
  var H = mat3x3f(); var q = array<vec3f,4>();
  let s = st[e];
  if (s.w < 0.0) { return; } // deleted: its output was zeroed when it died
  for (var a = 0u; a < 8u; a++) {
    let w = u[conn[8u*e+a]].xyz;
    let sg = vec3f(f32(a & 1u), f32((a>>1u)&1u), f32(a>>2u))*2.0 - 1.0;
    let gr = sg * p.g;
    H[0] += w*gr.x; H[1] += w*gr.y; H[2] += w*gr.z; // column j = du/dXj
    q[0] += w*(sg.x*sg.y); q[1] += w*(sg.y*sg.z); q[2] += w*(sg.x*sg.z); q[3] += w*(sg.x*sg.y*sg.z);
  }
  let C = transpose(H)*H;
  let xx = H[0].x + 0.5*C[0].x; let yy = H[1].y + 0.5*C[1].y; let zz = H[2].z + 0.5*C[2].z;
  let xy = 0.5*(H[1].x + H[0].y + C[0].y); let xz = 0.5*(H[2].x + H[0].z + C[0].z); let yz = 0.5*(H[2].y + H[1].z + C[1].z);
  let c = ep[e].x; let n = ep[e].y; let k = ${MATF}u*u32(ep[e].w);
  let eps = vec3f(c*c*xx + n*n*yy + 2.0*c*n*xy, n*n*xx + c*c*yy - 2.0*c*n*xy, zz);
  let e12 = c*n*(yy-xx) + (c*c-n*n)*xy; let e13 = c*xz + n*yz; let e23 = c*yz - n*xz;
  let Es = vec3f(mt[k],mt[k+1u],mt[k+2u]); let m = vec3f(mt[k+3u],mt[k+4u],mt[k+5u]); let G = vec3f(mt[k+6u],mt[k+7u],mt[k+8u]);
  let T = vec3f(mt[k+9u],mt[k+10u],mt[k+11u]); let b = vec3f(mt[k+12u],mt[k+13u],mt[k+14u]); let rf = vec3f(mt[k+15u],mt[k+16u],mt[k+17u]);
  let tau = 2.0*G*vec3f(e12,e13,e23); // 12 13 23, undamaged
  let closed = nrm(eps, vec3f(1.0), m, Es) < vec3f(0.0);
  var ok = 1.0 - dmg(s.xyz, rf);
  var en = max(select(ok, vec3f(1.0), closed), vec3f(1e-4));
  let eff = max(nrm(eps, en, m, Es)/en, vec3f(0.0));
  let sh = vec3f(tau.x*tau.x + tau.y*tau.y, tau.x*tau.x + tau.z*tau.z, tau.y*tau.y + tau.z*tau.z);
  let now = sqrt(eff*eff + b*b*sh)/T;
  let r = max(s.xyz, now);
  ok = 1.0 - dmg(r, rf); en = max(select(ok, vec3f(1.0), closed), vec3f(1e-4));
  let yc = -vec3f(mt[k+18u],mt[k+19u],mt[k+20u]); let s0 = nrm(eps, en, m, Es); let sn = select(s0, yc + 0.05*(s0 - yc), s0 < yc); let ts = tau*vec3f(ok.x*ok.y, ok.x*ok.z, ok.y*ok.z);
  let big = max(max(dot(H[0],H[0]), dot(H[1],H[1])), dot(H[2],H[2]));
  let lost = min(ok.x, min(ok.y, ok.z));
  if (!(big < 4.0) || (lost <= 0.0 && big > 1.0)) { st[e] = vec4f(r, -1.0); for (var i = 0u; i < 21u; i++) { o[21u*e+i] = 0.0; } return; }
  st[e] = vec4f(r, max(now.x, max(now.y, now.z)));
  // back to x y z
  let sxx = c*c*sn.x + n*n*sn.y - 2.0*c*n*ts.x; let syy = n*n*sn.x + c*c*sn.y + 2.0*c*n*ts.x; let sxy = c*n*(sn.x-sn.y) + (c*c-n*n)*ts.x;
  let sxz = c*ts.y - n*ts.z; let syz = n*ts.y + c*ts.z;
  let S = mat3x3f(vec3f(sxx,sxy,sxz), vec3f(sxy,syy,syz), vec3f(sxz,syz,sn.z));
  let PK = (H*S + S)*p.V; let hg = p.kh*(min(Es.x, min(Es.y, Es.z))*p.V*lost*lost/64.0);
  for (var j = 0u; j < 3u; j++) { let v = PK[j]; o[21u*e+3u*j] = v.x; o[21u*e+3u*j+1u] = v.y; o[21u*e+3u*j+2u] = v.z; }
  for (var j = 0u; j < 4u; j++) { let v = q[j]*hg[j]; o[21u*e+9u+3u*j] = v.x; o[21u*e+10u+3u*j] = v.y; o[21u*e+11u+3u*j] = v.z; }
}
@group(0) @binding(7) var<storage, read_write> v: array<vec4f>; // w: which components are gripped, as a small float
@group(0) @binding(8) var<storage, read_write> rf: array<vec4f>;
@group(0) @binding(9) var<storage, read> ns: array<vec4f>; // grip multiplier xyz, mass
@compute @workgroup_size(64) fn node(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= p.nN) { return; }
  var f = vec3f();
  for (var a = 0u; a < 8u; a++) {
    let e = conn[8u*p.nE + 8u*i + a]; if (e == 0xffffffffu) { continue; }
    let sg = vec3f(f32(a & 1u), f32((a>>1u)&1u), f32(a>>2u))*2.0 - 1.0; let gr = sg*p.g; let k = 21u*e;
    f -= vec3f(o[k],o[k+1u],o[k+2u])*gr.x + vec3f(o[k+3u],o[k+4u],o[k+5u])*gr.y + vec3f(o[k+6u],o[k+7u],o[k+8u])*gr.z;
    f -= vec3f(o[k+9u],o[k+10u],o[k+11u])*(sg.x*sg.y) + vec3f(o[k+12u],o[k+13u],o[k+14u])*(sg.y*sg.z) + vec3f(o[k+15u],o[k+16u],o[k+17u])*(sg.x*sg.z) + vec3f(o[k+18u],o[k+19u],o[k+20u])*(sg.x*sg.y*sg.z);
  }
  let nd = ns[i]; var w = v[i].xyz*(1.0 - p.alpha*p.dt) + f*(p.dt/nd.w);
  let mask = u32(v[i].w);
  if (mask == 8u) { // driven along nd.xyz, free across it
    w += nd.xyz*(p.vel.x - dot(w, nd.xyz));
    rf[i] += vec4f(nd.xyz*dot(f, nd.xyz), 0.0);
  } else if (mask != 0u) {
    let hold = vec3<bool>((mask&1u)!=0u, (mask&2u)!=0u, (mask&4u)!=0u);
    w = select(w, nd.xyz*p.vel.x, hold);
    rf[i] += vec4f(select(vec3f(), f, hold), 0.0);
  }
  v[i] = vec4f(w, v[i].w);
  u[i] = vec4f(u[i].xyz + w*p.dt, 0.0);
}`;

export class GpuFracture {
  readonly nE: number; readonly nN: number; readonly dt: number;
  /** Nodes that a grip moves. 0: the part is held but nothing loads it. */
  readonly driven: number;
  /** Grid cell of each element, element of each cell (-1 empty). */
  readonly cell: Int32Array; readonly elemOf: Int32Array;
  readonly u: GPUBuffer; readonly conn: GPUBuffer; readonly st: GPUBuffer; readonly out: GPUBuffer; readonly ep: GPUBuffer; readonly mt: GPUBuffer;
  t = 0; travel = 0; steps = 0;
  readonly model: BreakModel; readonly o: BreakOptions;
  private v: GPUBuffer; private rf: GPUBuffer; private uni: GPUBuffer; private read4: GPUBuffer; private readV: GPUBuffer; private uniStride: number; private pipes: GPUComputePipeline[]; private binds: GPUBindGroup[];
  private fixed: Uint32Array; private ns: Float32Array; private since = 0; private busy = false; private all: GPUBuffer[] = [];
  static readonly BATCH = 256;

  constructor(readonly device: GPUDevice, m: BreakModel, o: BreakOptions) {
    this.model = m; this.o = o;
    const { nx, ny, nz } = m, mx = nx + 1, my = ny + 1, n = nx * ny * nz, [hx, hy, hz] = m.h;
    const cells: number[] = []; for (let c = 0; c < n; c++) if (m.mat[c]! >= 0) cells.push(c);
    this.cell = Int32Array.from(cells); this.nE = cells.length; this.elemOf = new Int32Array(n).fill(-1); cells.forEach((c, e) => { this.elemOf[c] = e; });
    if (!this.nE) throw new Error("no material");
    const nodeOf = new Int32Array(mx * my * (nz + 1)).fill(-1), corners = new Uint32Array(8 * this.nE), where: number[] = [];
    for (let e = 0; e < this.nE; e++) {
      const c = cells[e]!, i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      for (let a = 0; a < 8; a++) { const g = i + (a & 1) + mx * (j + ((a >> 1) & 1) + my * (k + (a >> 2))); if (nodeOf[g]! < 0) { nodeOf[g] = where.length; where.push(g); } corners[8 * e + a] = nodeOf[g]!; }
    }
    this.nN = where.length;
    const back = new Uint32Array(8 * this.nN).fill(0xffffffff), mass = new Float64Array(this.nN), V = hx * hy * hz;
    for (let e = 0; e < this.nE; e++) for (let a = 0; a < 8; a++) { const q = corners[8 * e + a]!; back[8 * q + a] = e; mass[q]! += (m.density * V * Math.max(0.02, m.phi[cells[e]!]!)) / 8; }
    this.ns = new Float32Array(4 * this.nN); const v0 = new Float32Array(4 * this.nN), fixed: number[] = [];
    for (let q = 0; q < this.nN; q++) {
      const g = where[q]!, x = [m.origin[0] + hx * (g % mx), m.origin[1] + hy * (Math.floor(g / mx) % my), m.origin[2] + hz * Math.floor(g / (mx * my))] as const;
      const gr = m.grip(x); let mask = 0; if (gr && "dir" in gr) { const l = Math.hypot(...gr.dir); mask = 8; gr.dir.forEach((w, d) => { this.ns[4 * q + d] = w / l; }); } else if (gr) gr.forEach((w, d) => { if (w !== null) { mask |= 1 << d; this.ns[4 * q + d] = w; } });
      this.ns[4 * q + 3] = mass[q]!; v0[4 * q + 3] = mask; if (mask) fixed.push(q);
    }
    if (!fixed.length) throw new Error("nothing is gripped");
    this.fixed = Uint32Array.from(fixed); this.driven = fixed.filter((q) => this.ns[4 * q] !== 0 || this.ns[4 * q + 1] !== 0 || this.ns[4 * q + 2] !== 0).length;
    // Table; stable step from the stiffest direction of the softest-mass cell (E and mass both follow fill).
    const tab = new Float32Array(MATF * m.palette.length), hi = [hx, hy, hz];
    m.palette.forEach((w, q) => {
      const r = (a: number, b: number) => Math.sqrt(w.E[b]! / w.E[a]!);
      // Crack band: axis 3 is z exactly; 1 and 2 turn in plane, where cells are taken as square.
      const L = [Math.sqrt(hx * hy), Math.sqrt(hx * hy), hz];
      tab.set([...w.E, w.nu[0] * r(0, 1), w.nu[1] * r(0, 2), w.nu[2] * r(1, 2), ...w.G, ...w.T, w.T[0] / w.S[0], w.T[1] / w.S[1], w.T[2] / w.S[2], ...[0, 1, 2].map((d) => { const f = (2 * w.Gc[d]! * w.E[d]!) / (w.T[d]! ** 2 * L[d]!); if (!(f > 1.05)) throw new Error(`crack band: voxel ${L[d]} mm is too large for Gc ${w.Gc[d]}, T ${w.T[d]}`); return f; })], MATF * q);
      tab.set(w.crush ?? [1e9, 1e9, 1e9], MATF * q + 18);
    });
    let rate = 0;
    for (let e = 0; e < this.nE; e++) {
      const c = cells[e]!, w = m.palette[m.mat[c]!]!, rho = m.density * Math.max(0.02, m.phi[c]!);
      const nu = Math.max(...w.nu), P = (1 - nu) / ((1 + nu) * (1 - 2 * nu));
      rate = Math.max(rate, (Math.max(...w.E) * P * (1 / hx ** 2 + 1 / hy ** 2 + 1 / hz ** 2)) / rho);
    }
    this.dt = (0.9 * (o.safety ?? 1)) / Math.sqrt(rate);
    const ep = new Float32Array(4 * this.nE);
    for (let e = 0; e < this.nE; e++) { const a = m.angle[cells[e]!]!; ep[4 * e] = Math.cos(a); ep[4 * e + 1] = Math.sin(a); ep[4 * e + 3] = m.mat[cells[e]!]!; }
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const mk = (d: Float32Array | Uint32Array | number, usage = S) => { const size = typeof d === "number" ? d : d.byteLength; const b = device.createBuffer({ size: Math.max(16, size), usage }); if (typeof d !== "number") device.queue.writeBuffer(b, 0, d as Float32Array<ArrayBuffer>); this.all.push(b); return b; };
    const conn = new Uint32Array(8 * (this.nE + this.nN)); conn.set(corners); conn.set(back, 8 * this.nE);
    this.u = mk(16 * this.nN); this.conn = mk(conn); this.st = mk(16 * this.nE); this.out = mk(84 * this.nE); this.v = mk(v0); this.rf = mk(16 * this.nN);
    this.ep = mk(ep); this.mt = mk(tab); const nsB = mk(this.ns);
    this.read4 = mk(16 * this.nN, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST); this.readV = mk(16 * this.nN, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.uniStride = 256; this.uni = mk(this.uniStride * GpuFracture.BATCH, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const module = device.createShaderModule({ code: WGSL });
    const L = (ids: [number, GPUBufferBindingType][]) => device.createBindGroupLayout({ entries: ids.map(([binding, type]) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset: binding === 0, ...(binding === 0 ? { minBindingSize: 96 } : {}) } })) });
    const ro = "read-only-storage" as const, rw = "storage" as const;
    const l1 = L([[0, "uniform"], [1, rw], [2, ro], [3, ro], [4, ro], [5, rw], [6, rw]]), l2 = L([[0, "uniform"], [1, rw], [2, ro], [6, rw], [7, rw], [8, rw], [9, ro]]);
    this.pipes = [[l1, "element"], [l2, "node"]].map(([l, entryPoint]) => device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [l as GPUBindGroupLayout] }), compute: { module, entryPoint: entryPoint as string } }));
    const B: Record<number, GPUBuffer> = { 1: this.u, 2: this.conn, 3: this.ep, 4: this.mt, 5: this.st, 6: this.out, 7: this.v, 8: this.rf, 9: nsB };
    const bg = (l: GPUBindGroupLayout, ids: number[]) => device.createBindGroup({ layout: l, entries: [{ binding: 0, resource: { buffer: this.uni, size: 96 } }, ...ids.map((b) => ({ binding: b, resource: { buffer: B[b]! } }))] });
    this.binds = [bg(l1, [1, 2, 3, 4, 5, 6]), bg(l2, [1, 2, 6, 7, 8, 9])];
    this.kh = [0, 1, 2, 3].map((a) => { const f = (d: number) => 1 / hi[d]! ** 2; return a === 3 ? (4 / 9) * ((f(0) + f(1) + f(2)) / 3) : (4 / 3) * 0.5 * (a === 0 ? f(0) + f(1) : a === 1 ? f(1) + f(2) : f(0) + f(2)); });
  }
  private kh: number[];
  /** Speed multiplier at time t: smooth start. */
  private speed(t: number): number { const s = Math.min(1, t / this.o.ramp); return this.o.speed * s * s * (3 - 2 * s); }
  /** Advance n <= BATCH steps. Submits. */
  step(n: number): void {
    n = Math.min(n, GpuFracture.BATCH);
    const { hx, hy, hz } = { hx: this.model.h[0], hy: this.model.h[1], hz: this.model.h[2] }, buf = new ArrayBuffer(this.uniStride * n), V = hx * hy * hz;
    for (let s = 0; s < n; s++) {
      const f = new Float32Array(buf, s * this.uniStride, 24), w = new Uint32Array(buf, s * this.uniStride, 24), sp = this.speed(this.t + 0.5 * this.dt);
      f[0] = this.dt; f.set([1 / (4 * hx), 1 / (4 * hy), 1 / (4 * hz)], 4); f[7] = V; f[8] = this.o.damping ?? 0; w[9] = this.nE; w[10] = this.nN; f.set(this.kh, 12); f[16] = sp;
      this.t += this.dt; this.travel += sp * this.dt;
    }
    this.device.queue.writeBuffer(this.uni, 0, buf);
    const enc = this.device.createCommandEncoder(), pass = enc.beginComputePass();
    for (let s = 0; s < n; s++) {
      pass.setPipeline(this.pipes[0]!); pass.setBindGroup(0, this.binds[0]!, [s * this.uniStride]); pass.dispatchWorkgroups(Math.ceil(this.nE / 64));
      pass.setPipeline(this.pipes[1]!); pass.setBindGroup(0, this.binds[1]!, [s * this.uniStride]); pass.dispatchWorkgroups(Math.ceil(this.nN / 64));
    }
    pass.end(); this.device.queue.submit([enc.finish()]); this.steps += n; this.since += n;
  }
  /** Forces averaged since the last read; null while one is in flight or nothing was stepped. */
  async read(): Promise<BreakRead | null> {
    if (this.busy || !this.since) return null;
    this.busy = true;
    const n = this.since, t = this.t, travel = this.travel; this.since = 0;
    const enc = this.device.createCommandEncoder(); enc.copyBufferToBuffer(this.rf, 0, this.read4, 0, 16 * this.nN); enc.copyBufferToBuffer(this.v, 0, this.readV, 0, 16 * this.nN); enc.clearBuffer(this.rf); this.device.queue.submit([enc.finish()]);
    await Promise.all([this.read4.mapAsync(GPUMapMode.READ), this.readV.mapAsync(GPUMapMode.READ)]);
    const r = new Float32Array(this.read4.getMappedRange()), v = new Float32Array(this.readV.getMappedRange());
    let force = 0, held = 0, kinetic = 0, dir = [0, 0, 0];
    for (const q of this.fixed) for (let d = 0; d < 3; d++) dir[d]! += this.ns[4 * q + d]!;
    const len = Math.hypot(...dir) || 1; dir = dir.map((x) => x / len);
    for (const q of this.fixed) {
      const moving = this.ns[4 * q] !== 0 || this.ns[4 * q + 1] !== 0 || this.ns[4 * q + 2] !== 0;
      let a = 0; for (let d = 0; d < 3; d++) a += (dir[d]! * r[4 * q + d]!) / n;
      if (moving) force -= a; else held += a;
    }
    for (let q = 0; q < this.nN; q++) kinetic += 0.5 * this.ns[4 * q + 3]! * (v[4 * q]! ** 2 + v[4 * q + 1]! ** 2 + v[4 * q + 2]! ** 2);
    this.read4.unmap(); this.readV.unmap(); this.busy = false;
    return { t, travel, force, held, kinetic };
  }
  async readBuffer(b: GPUBuffer, bytes: number): Promise<Float32Array> {
    const r = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(b, 0, r, 0, bytes); this.device.queue.submit([enc.finish()]); await r.mapAsync(GPUMapMode.READ); const x = new Float32Array(r.getMappedRange()).slice(); r.destroy(); return x;
  }
  /** Displacements of nodes, 4 floats each. */
  displacements() { return this.readBuffer(this.u, 16 * this.nN); }
  /** Per element: worst r = demand/strength seen on planes 1, 2, 3; current worst, or -1 if deleted. */
  states() { return this.readBuffer(this.st, 16 * this.nE); }
  destroy() { for (const b of this.all) b.destroy(); }
}
