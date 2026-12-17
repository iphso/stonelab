import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuFracture, type BreakModel, type BreakRead, type OrthoBreak } from "../../../src/solid/gpuFracture";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => { if (hasGpu) ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } })); });
const iso = (E: number, nu: number, T: number, Gc: number, weld = 1): OrthoBreak => { const G = E / (2 * (1 + nu)); return { E: [E, E, E], G: [G, G, G], nu: [nu, nu, nu], T: [T, T * weld, T * weld], S: [T / Math.sqrt(3), (T * weld) / Math.sqrt(3), (T * weld) / Math.sqrt(3)], Gc: [Gc, Gc, Gc] }; };
/** A solid block; x ends gripped (only along x unless `full`), `weak` slice uses palette 1. */
function bar(L: readonly [number, number, number], h: number, palette: OrthoBreak[], o: { angle?: number; weak?: number; grip?: BreakModel["grip"] } = {}): BreakModel {
  const n = L.map((x) => Math.round(x / h)) as [number, number, number], N = n[0] * n[1] * n[2], mat = new Int32Array(N);
  if (o.weak !== undefined) for (let c = 0; c < N; c++) if (Math.abs((c % n[0]) * h + h / 2 - L[0] / 2) < o.weak / 2) mat[c] = 1;
  return { nx: n[0], ny: n[1], nz: n[2], h: [h, h, h], origin: [0, 0, 0], mat, angle: new Float32Array(N).fill(o.angle ?? 0), phi: new Float32Array(N).fill(1), palette, density: 1.24e-3,
    grip: o.grip ?? ((x) => (x[0] < 1e-6 ? [0, x[1] < 1e-6 ? 0 : null, x[2] < 1e-6 ? 0 : null] : x[0] > L[0] - 1e-6 ? [1, null, null] : undefined)) };
}
async function pull(m: BreakModel, speed: number, until: number, damping: number, ramp = 0.2): Promise<{ log: BreakRead[]; s: GpuFracture; work: number; peak: number }> {
  const s = new GpuFracture(device, m, { speed, ramp, damping }), log: BreakRead[] = []; let work = 0, px = 0;
  while (s.travel < until) { s.step(64); const r = (await s.read())!; work += r.force * (r.travel - px); px = r.travel; log.push(r); }
  return { log, s, work, peak: Math.max(...log.map((r) => r.force)) };
}

describe.skipIf(!hasGpu)("breaking a voxel part", () => {
  it("a rigid rotation is free of stress", async () => {
    const m = bar([4, 2, 2], 0.5, [iso(3000, 0.35, 1e6, 1e9)], { grip: (x) => (x[0] < 0 ? undefined : x[0] < 1e-6 && x[1] < 1e-6 && x[2] < 1e-6 ? [0, 0, 0] : undefined) });
    const s = new GpuFracture(device, m, { speed: 0, ramp: 1 }), u = new Float32Array(4 * s.nN), conn = new Uint32Array((await s.readBuffer(s.conn, 32 * s.nE)).buffer), a = 0.8;
    for (let e = 0; e < s.nE; e++) for (let q = 0; q < 8; q++) { const c = s.cell[e]!, i = c % m.nx + (q & 1), j = Math.floor(c / m.nx) % m.ny + ((q >> 1) & 1), k = Math.floor(c / (m.nx * m.ny)) + (q >> 2), n = conn[8 * e + q]!, x = 0.5 * i, y = 0.5 * j, z = 0.5 * k; u.set([Math.cos(a) * x - Math.sin(a) * y - x, Math.sin(a) * x + Math.cos(a) * y - y, 0 * z], 4 * n); }
    device.queue.writeBuffer(s.u, 0, u); s.step(1);
    const f = await s.readBuffer(s.out, 84 * s.nE), big = f.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    console.log("stress x volume after 46 deg", big); expect(big).toBeLessThan(3000 * 0.125 * 3e-6);
  });
  it("cantilever: bending stiffness of beam theory, hourglass modes included", async () => {
    const L = 24, b = 2, t = 2, E = 3000, res: number[] = [];
    for (const h of [0.5, 0.25]) {
      const m = bar([L, b, t], h, [iso(E, 0.35, 1e6, 1e9)], { grip: (x) => (x[0] < 1e-6 ? [0, 0, 0] : x[0] > L - 1e-6 ? [null, null, -1] : undefined) });
      const { log } = await pull(m, 0.1, 0.3, 1.5, 1); const l = log.slice(-Math.floor(log.length / 2));
      // slope over the second half: small oscillation, no static offset
      const mx = l.reduce((a, r) => a + r.travel, 0) / l.length, mf = l.reduce((a, r) => a + r.force, 0) / l.length; res.push(l.reduce((a, r) => a + (r.travel - mx) * (r.force - mf), 0) / l.reduce((a, r) => a + (r.travel - mx) ** 2, 0));
    }
    const I = (b * t ** 3) / 12, G = E / 2.7, k = 1 / (L ** 3 / (3 * E * I) + L / ((5 / 6) * G * b * t));
    console.log("cantilever N/mm", res, "Timoshenko", k); res.forEach((r) => expect(Math.abs(r / k - 1)).toBeLessThan(0.04));
  });
  it("uniaxial: modulus, strength, and fracture energy that does not follow the grid", async () => {
    const L = 4, b = 2, E = 3000, T = 40, Gc = 2, out: number[] = [];
    for (const h of [0.5, 0.25]) {
      const { log, work, peak, s } = await pull(bar([L, b, b], h, [iso(E, 0.35, 1.5 * T, Gc * 2.25), iso(E, 0.35, T, Gc)], { weak: 1e-3 + h }), 0.4, 0.16, 5);
      // Slope between two points: the damping and start-up inertia are a constant offset by then.
      const p0 = log.find((q) => q.travel > 0.02)!, p1 = log.find((q) => q.travel > 0.045)!, r = { force: p1.force - p0.force, travel: p1.travel - p0.travel };
      console.log(`h ${h}: k ${r.force / r.travel} (EA/L ${(E * b * b) / L}) peak ${peak / (b * b)} MPa of ${T}; work/area ${work / (b * b)} of ${Gc}; left ${log.at(-1)!.force} N; kinetic ${log.at(-1)!.kinetic} mJ; ${s.steps} steps`);
      expect(Math.abs((r.force / r.travel) / ((E * b * b) / L) - 1)).toBeLessThan(0.03); expect(Math.abs(peak / (b * b) / T - 1)).toBeLessThan(0.04); expect(Math.abs(work / (b * b) / Gc - 1)).toBeLessThan(0.1);
      expect(Math.abs(log.at(-1)!.force)).toBeLessThan(0.02 * peak); out.push(work);
    }
    expect(Math.abs(out[0]! / out[1]! - 1)).toBeLessThan(0.05);
  });
  it("off-axis: the weak weld plane governs at the criterion's load", async () => {
    const T = 50, w = 0.5, b = 3;
    for (const deg of [0, 45, 90]) {
      const a = (deg * Math.PI) / 180, { peak } = await pull(bar([12, b, b], 0.5, [iso(3000, 0.35, T, 1, w)], { angle: a }), 0.6, 0.35, 3);
      // plane 2: normal (-sin, cos): sn = s sin^2, tau = s sin cos; T/S = sqrt 3. Plane 1 likewise.
      const c = Math.cos(a), s = Math.sin(a), want = Math.min(T / Math.hypot(c * c, Math.sqrt(3) * s * c), (w * T) / Math.hypot(s * s, Math.sqrt(3) * s * c));
      console.log(`${deg} deg: ${peak / (b * b)} MPa, criterion ${want}`); expect(Math.abs(peak / (b * b) / want - 1)).toBeLessThan(0.05);
    }
  });
  it("timing", async () => {
    const m = bar([60, 10, 15], 0.5, [iso(3000, 0.35, 50, 2)]), s = new GpuFracture(device, m, { speed: 0.5, ramp: 1 }); s.step(16); await s.read();
    const t = performance.now(); for (let i = 0; i < 16; i++) s.step(256); await s.read(); const ms = performance.now() - t;
    console.log(`${s.nE} elements, ${(ms / 4096).toFixed(3)} ms/step, ${((s.nE * 4096) / ms / 1e6).toFixed(2)} G element-steps/s`);
  });
  it("compression along an axis stops at the crush limit, tension does not", async () => {
    const q = { ...iso(3000, 0.35, 200, 1e3), crush: [70, 70, 70] as const }, m = (s: 1 | -1) => bar([4, 2, 2], 0.5, [q], { grip: (x) => (x[0] < 1e-6 ? [0, x[1] < 1e-6 ? 0 : null, x[2] < 1e-6 ? 0 : null] : x[0] > 4 - 1e-6 ? [s, null, null] : undefined) });
    const push = await pull(m(-1), 0.2, 0.16, 2), tug = await pull(m(1), 0.2, 0.16, 2);
    expect(push.log.at(-1)!.force / 4).toBeGreaterThan(66); expect(push.log.at(-1)!.force / 4).toBeLessThan(74); expect(tug.log.at(-1)!.force / 4).toBeGreaterThan(110);
  });
  it("a grip along a direction leaves the rest free", async () => {
    const r = 1 / Math.sqrt(2), m = bar([6, 2, 2], 0.5, [iso(3000, 0.35, 1e6, 1e9)], { grip: (x) => (x[0] < 1e-6 ? [0, 0, 0] : x[0] > 6 - 1e-6 && x[1] > 2 - 1e-6 ? { dir: [0, 1, 1] } : undefined) }), a = await pull(m, 0.05, 0.02, 2), u = await a.s.displacements();
    let along = 0, across = 0, n = 0; for (let i = 0; i < u.length; i += 4) { const d = (u[i + 1]! + u[i + 2]!) * r; if (d > 0.0199) { along += d; across += Math.abs(u[i + 1]! - u[i + 2]!); n++; } }
    expect(n).toBeGreaterThan(4); expect(along / n).toBeCloseTo(a.s.travel, 3); expect(across / n).toBeLessThan(0.5 * a.s.travel); expect(a.log.at(-1)!.force).toBeGreaterThan(0); expect(Math.abs(a.log.at(-1)!.held / a.log.at(-1)!.force - 1)).toBeLessThan(0.1);
  });
});
