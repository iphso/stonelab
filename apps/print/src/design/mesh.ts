// A density field as a surface while it grows (naive surface nets), and the wall, pin and load around every view.
import type { CanvasTarget } from "webgpu-compute-kit";
import { H, HALF, NX, NY, NZ, PAD, SIZE, type Case } from "./cases.js";
/** Vertices: part-centred xyz, normal, tint (0 plain to 1 at its limit). Triangles expanded. */
export function surface(rho: ArrayLike<number>, tint: ArrayLike<number> | null, iso = 0.5): Float32Array {
  const mx = NX + 2, my = NY + 2, mz = NZ + 2, hx = SIZE[0] / NX, hy = SIZE[1] / NY, hz = SIZE[2] / NZ, V = new Float32Array(mx * my * mz);
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) V[i + 1 + mx * (j + 1 + my * (k + 1))] = rho[i + NX * (j + NY * k)]! - iso;
  for (let c = 0; c < V.length; c++) { const i = c % mx, j = Math.floor(c / mx) % my, k = Math.floor(c / (mx * my)); if (i === 0 || j === 0 || k === 0 || i === mx - 1 || j === my - 1 || k === mz - 1) V[c] = -iso; }
  const id = new Int32Array(V.length).fill(-1), pos: number[] = [], tn: number[] = [], S = [1, mx, mx * my], clamp = (v: number, n: number) => Math.min(n - 1, Math.max(0, v));
  for (let k = 0; k + 1 < mz; k++) for (let j = 0; j + 1 < my; j++) for (let i = 0; i + 1 < mx; i++) {
    const c = i + mx * (j + my * k); let m = 0; for (let a = 0; a < 8; a++) if (V[c + (a & 1) + mx * ((a >> 1) & 1) + mx * my * (a >> 2)]! >= 0) m |= 1 << a;
    if (m === 0 || m === 255) continue;
    let x = 0, y = 0, z = 0, n = 0;
    for (let a = 0; a < 8; a++) for (let d = 0; d < 3; d++) { const b = a | (1 << d); if (b === a || ((m >> a) & 1) === ((m >> b) & 1)) continue; const va = V[c + (a & 1) + mx * ((a >> 1) & 1) + mx * my * (a >> 2)]!, vb = V[c + (b & 1) + mx * ((b >> 1) & 1) + mx * my * (b >> 2)]!, t = va / (va - vb); x += (a & 1) + (d === 0 ? t : 0); y += ((a >> 1) & 1) + (d === 1 ? t : 0); z += (a >> 2) + (d === 2 ? t : 0); n++; }
    id[c] = pos.length / 3; const X = i + x / n, Y = j + y / n, Z = k + z / n; pos.push(Math.min(SIZE[0], Math.max(0, (X - 0.5) * hx)) - SIZE[0] / 2, Math.min(SIZE[1], Math.max(0, (Y - 0.5) * hy)) - SIZE[1] / 2, Math.min(SIZE[2], Math.max(0, (Z - 0.5) * hz)) - SIZE[2] / 2);
    tn.push(tint ? tint[clamp(Math.round(X) - 1, NX) + NX * (clamp(Math.round(Y) - 1, NY) + NY * clamp(Math.round(Z) - 1, NZ))]! : 0);
  }
  const nor = new Float32Array(pos.length), tri: number[] = [];
  const face = (a: number, b: number, c: number) => { tri.push(a, b, c); const u = [0, 1, 2].map((d) => pos[3 * b + d]! - pos[3 * a + d]!), v = [0, 1, 2].map((d) => pos[3 * c + d]! - pos[3 * a + d]!), n = [u[1]! * v[2]! - u[2]! * v[1]!, u[2]! * v[0]! - u[0]! * v[2]!, u[0]! * v[1]! - u[1]! * v[0]!]; for (const q of [a, b, c]) for (let d = 0; d < 3; d++) nor[3 * q + d]! += n[d]!; };
  for (let k = 1; k + 1 < mz; k++) for (let j = 1; j + 1 < my; j++) for (let i = 1; i + 1 < mx; i++) {
    const c = i + mx * (j + my * k);
    for (let d = 0; d < 3; d++) { const a = V[c]! >= 0, b = V[c + S[d]!]! >= 0; if (a === b) continue; const s1 = S[(d + 1) % 3]!, s2 = S[(d + 2) % 3]!, q = [id[c - s1 - s2]!, id[c - s2]!, id[c]!, id[c - s1]!]; if (q.some((v) => v < 0)) continue; if (a) { face(q[0]!, q[1]!, q[2]!); face(q[0]!, q[2]!, q[3]!); } else { face(q[0]!, q[2]!, q[1]!); face(q[0]!, q[3]!, q[2]!); } }
  }
  const out = new Float32Array(7 * tri.length); tri.forEach((v, t) => { const l = Math.hypot(nor[3 * v]!, nor[3 * v + 1]!, nor[3 * v + 2]!) || 1; for (let d = 0; d < 3; d++) { out[7 * t + d] = pos[3 * v + d]!; out[7 * t + 3 + d] = nor[3 * v + d]! / l; } out[7 * t + 6] = tn[v]!; });
  return out;
}
/** What the optimizer sees, drawn on the shape's top face (or on the cut): strokes along the larger pull (-4) or push (-5), marks where plastic left (-7) and where the last print cracked (-6). */
export function strokes(rho: ArrayLike<number>, top: number, principal: (c: number) => readonly [number, number, number], was: ArrayLike<number> | null, cracked: ArrayLike<number> | null): Float32Array {
  const m = maker(), K = Math.min(NZ, Math.max(1, Math.round(top / H))), found: [number, number, number, readonly [number, number, number]][] = []; let hi = 0;
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    let k = -1, gone = -1, hot = 0; for (let q = K - 1; q >= 0; q--) { const c = i + NX * (j + NY * q); if (k < 0 && rho[c]! > 0.5) k = q; if (gone < 0 && was && was[c]! > 0.55 && rho[c]! < 0.45) gone = q; if (cracked) hot = Math.max(hot, cracked[c]!); }
    const x = H * (i + 0.5), y = H * (j + 0.5);
    if (gone > k) m.box([x - 0.35, y - 0.35, H * (gone + 1) - 0.35], [x + 0.35, y + 0.35, H * (gone + 1) + 0.35], -7);
    if (k >= 0 && hot > 0.25) m.box([x - 0.4, y - 0.4, H * (k + 1)], [x + 0.4, y + 0.4, H * (k + 1) + 0.8], -6);
    if (k < 0 || (i + 2 * (j % 2)) % 2 || j % 2) continue;
    const p = principal(i + NX * (j + NY * k)); hi = Math.max(hi, Math.abs(p[2])); found.push([x, y, H * (k + 1) + 0.25, p]);
  }
  const s = found.map((f) => Math.abs(f[3][2])).sort((a, b) => a - b), ref = s[Math.floor(0.9 * s.length)] || hi || 1;
  for (const [x, y, z, p] of found) { const l = Math.min(1, Math.sqrt(Math.abs(p[2]) / ref)); if (l > 0.12) m.bar([x, y, z], [p[0], p[1], 0], 1.35 * l, 0.1 + 0.22 * l, p[2] > 0 ? -4 : -5); }
  return m.done();
}
/** A nozzle whose tip is at the part's corner (0, 0, 0), pointing along -up. */
export function nozzle(up: readonly [number, number, number]): Float32Array { const m = maker(); m.rod([0, 0, 0], [...up], 4, 0.4, 2.2, -3); m.rod([up[0] * 4, up[1] * 4, up[2] * 4], [...up], 5, 2.2, 2.2, -3); return m.done(); }
type P3 = number[];
const unit = (a: readonly number[]): P3 => { const l = Math.hypot(...a) || 1; return a.map((x) => x / l); }, cross = (a: P3, b: P3): P3 => [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
function maker() {
  const v: number[] = [], C = SIZE.map((x) => x / 2);
  const tri = (p: P3[], n: P3, t: number) => p.forEach((q) => v.push(q[0]! - C[0]!, q[1]! - C[1]!, q[2]! - C[2]!, n[0]!, n[1]!, n[2]!, t));
  const box = (a: P3, b: P3, t: number) => { for (let d = 0; d < 3; d++) for (const s of [0, 1]) { const e = (d + 1) % 3, f = (d + 2) % 3, at = (x: number, y: number) => { const p = [0, 0, 0]; p[d] = s ? b[d]! : a[d]!; p[e] = x ? b[e]! : a[e]!; p[f] = y ? b[f]! : a[f]!; return p; }, n = [0, 0, 0]; n[d] = s ? 1 : -1; tri([at(0, 0), at(1, 0), at(1, 1)], n, t); tri([at(0, 0), at(1, 1), at(0, 1)], n, t); } };
  /** Cone or cylinder from o along d, radius r0 to r1, both ends closed. */
  const rod = (o: P3, dir: P3, len: number, r0: number, r1: number, t: number) => {
    const d = unit(dir), A = unit(cross(d, Math.abs(d[2]!) > 0.8 ? [1, 0, 0] : [0, 0, 1])), B = cross(d, A), N = 20, pt = (s: number, r: number, th: number) => [0, 1, 2].map((i) => o[i]! + d[i]! * s + r * (A[i]! * Math.cos(th) + B[i]! * Math.sin(th)));
    for (let i = 0; i < N; i++) { const p = (2 * Math.PI * i) / N, q = (2 * Math.PI * (i + 1)) / N, n = [0, 1, 2].map((e) => A[e]! * Math.cos((p + q) / 2) + B[e]! * Math.sin((p + q) / 2)), m = d.map((x) => -x); tri([pt(0, r0, p), pt(0, r0, q), pt(len, r1, q)], n, t); tri([pt(0, r0, p), pt(len, r1, q), pt(len, r1, p)], n, t); tri([pt(0, 0, 0), pt(0, r0, p), pt(0, r0, q)], m, t); tri([pt(len, 0, 0), pt(len, r1, p), pt(len, r1, q)], d, t); }
  };
  /** A thin four-sided bar centred on c. */
  const bar = (c: P3, dir: P3, half: number, r: number, t: number) => {
    const d = unit(dir), A = unit(cross(d, Math.abs(d[2]!) > 0.8 ? [1, 0, 0] : [0, 0, 1])), B = cross(d, A), at = (s: number, a: number, b: number) => [0, 1, 2].map((i) => c[i]! + d[i]! * s + r * (a * A[i]! + b * B[i]!));
    for (const [n, p, q] of [[A, [1, -1], [1, 1]], [A.map((x) => -x), [-1, 1], [-1, -1]], [B, [1, 1], [-1, 1]], [B.map((x) => -x), [-1, -1], [1, -1]]] as [P3, P3, P3][]) { tri([at(-half, p[0]!, p[1]!), at(half, p[0]!, p[1]!), at(half, q[0]!, q[1]!)], n, t); tri([at(-half, p[0]!, p[1]!), at(half, q[0]!, q[1]!), at(-half, q[0]!, q[1]!)], n, t); }
    for (const s of [-1, 1]) tri([at(s * half, 1, 1), at(s * half, -1, 1), at(s * half, -1, -1)], d.map((x) => s * x), t), tri([at(s * half, 1, 1), at(s * half, -1, -1), at(s * half, 1, -1)], d.map((x) => s * x), t);
  };
  return { box, rod, bar, done: () => new Float32Array(v) };
}
/** What holds it. Tint -1: ground, -3: steel. */
export function props(k: Case): Float32Array {
  const m = maker(), [X, , Z] = SIZE;
  if (k.rest) { m.box([-6, -9, -5], [X + 6, -5, Z + 5], -1); for (const x of k.mounts) m.rod([x, -2.5, -2], [0, 0, 1], Z + 4, 2.5, 2.5, -3); }
  else { m.box([-6, -5, -5], [X + 6, -1.2, Z + 5], -1); for (const x of k.mounts) m.box([x - HALF, -1.2, 1], [x + HALF, 0, Z - 1], -3); }
  return m.done();
}
/** From the point of force, along +-d: where the arrow starts and ends. `push`: it stands behind the point and presses. */
export const ARROW = 36;
export function pusher(k: Case, push: boolean): Float32Array {
  const m = maker(), d = unit(k.dir), o = [k.pin[0], k.pin[1], SIZE[2] / 2], on = (s: number) => o.map((x, i) => x + d[i]! * s), side = Math.abs(d[2]!) > 0.8, b = on(-PAD), edge = push && !side && (b[0]! < 0 || b[0]! > SIZE[0] || b[1]! > SIZE[1]);
  if (edge) { const c = on(-PAD / 2 - 3); m.rod([c[0]!, c[1]!, -2], [0, 0, 1], SIZE[2] + 4, 3, 3, -3); } else if (!side) m.rod([o[0]!, o[1]!, -4], [0, 0, 1], SIZE[2] + 8, 1.8, 1.8, -3);
  const near = side ? 9 : edge ? 9 : 4, tip = push ? -near : ARROW, tail = push ? -ARROW : near, h = 8;
  m.rod(on(tail), d, tip - tail - h, 1.1, 1.1, -2); m.rod(on(tip - h), d, h, 3, 0, -2);
  return m.done();
}
const WGSL = /* wgsl */ `
struct U { vp: mat4x4f, cut: vec4f };
@group(0) @binding(0) var<uniform> u: U;
struct O { @builtin(position) p: vec4f, @location(0) n: vec3f, @location(1) t: f32, @location(2) r: vec3f };
@vertex fn vs(@location(0) x: vec3f, @location(1) n: vec3f, @location(2) t: f32) -> O { var o: O; o.p = u.vp*vec4f(x.x, x.z, -x.y, 1.0); o.n = vec3f(n.x, n.z, -n.y); o.t = t; o.r = x; return o; }
@fragment fn fs(i: O, @builtin(front_facing) f: bool) -> @location(0) vec4f {
  var c = mix(vec3f(0.50,0.51,0.55), vec3f(0.62,0.47,0.20), smoothstep(0.0,0.5,i.t)); c = mix(c, vec3f(0.98,0.93,0.78), smoothstep(0.5,1.0,i.t));
  if (i.t > -0.5 && dot(u.cut.xyz, i.r) > u.cut.w) { discard; } if (i.t > 1.5) { c = vec3f(0.16,0.68,0.45); }
  if (i.t < -6.5) { c = vec3f(0.45,0.40,0.52); } else if (i.t < -5.5) { c = vec3f(0.96,0.26,0.20); } else if (i.t < -4.5) { c = vec3f(0.30,0.62,0.98); } else if (i.t < -3.5) { c = vec3f(1.0,0.62,0.20); } else if (i.t < -2.5) { c = vec3f(0.56,0.58,0.62); } else if (i.t < -1.5) { c = vec3f(0.88,0.45,0.35); } else if (i.t < -0.5) { c = vec3f(0.17,0.14,0.11); } 
  let n = select(-normalize(i.n), normalize(i.n), i.t < -0.5); let l = 0.45 + 0.40*max(0.0, dot(n, normalize(vec3f(0.35,0.8,0.6)))) + 0.18*max(0.0, dot(n, normalize(vec3f(-0.7,0.1,0.3))));
  return vec4f(c*l, 1.0);
}`;
export class MeshRenderer {
  private pipe: GPURenderPipeline; private unis: GPUBuffer[] = []; private binds: GPUBindGroup[] = [];
  constructor(private device: GPUDevice, target: CanvasTarget) {
    const m = device.createShaderModule({ code: WGSL });
    this.pipe = device.createRenderPipeline({ layout: "auto", vertex: { module: m, entryPoint: "vs", buffers: [{ arrayStride: 28, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }, { shaderLocation: 2, offset: 24, format: "float32" }] }] }, fragment: { module: m, entryPoint: "fs", targets: [{ format: target.format }] }, primitive: { topology: "triangle-list" }, depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" }, multisample: { count: 4 } });
  }
  upload(v: Float32Array): { b: GPUBuffer; n: number } { const b = this.device.createBuffer({ size: Math.max(28, v.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }); if (v.length) this.device.queue.writeBuffer(b, 0, v as Float32Array<ArrayBuffer>); return { b, n: v.length / 7 }; }
  draw(pass: GPURenderPassEncoder, i: number, vp: Float32Array, cut: readonly number[], meshes: ({ b: GPUBuffer; n: number } | null)[]): void {
    while (this.unis.length <= i) { const u = this.device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); this.unis.push(u); this.binds.push(this.device.createBindGroup({ layout: this.pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: u } }] })); }
    const f = new Float32Array(20); f.set(vp); f.set(cut, 16); this.device.queue.writeBuffer(this.unis[i]!, 0, f);
    pass.setPipeline(this.pipe); pass.setBindGroup(0, this.binds[i]!); for (const m of meshes) if (m?.n) { pass.setVertexBuffer(0, m.b); pass.draw(m.n); }
  }
}
