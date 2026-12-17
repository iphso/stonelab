/// <reference lib="webworker" />
import { requestComputeDevice } from "webgpu-compute-kit";
import { evaluate, reconstruct, SCENARIOS, type Kind, type Material, type Reconstruction, type Result } from "@stonelab/physics/manufacturing/fdm/compare";
import { solveVoxelsGpu } from "@stonelab/physics/solid/gpuVoxel";
import { STRIDE, type ToMain } from "./protocol.js";
import { solveVoxels } from "@stonelab/physics/solid/voxel";

const PLA: Material = { name: "PLA", E: 3e9, nu: 0.35, density: 1240 };
const MACHINE = { bed: [250, 210, 210] as const, maxFlow: 15, maxSpeed: 200, nozzleDiameter: 0.4, nozzleT: [190, 250] as const };
const SEG = 3e-3;
const post = (m: ToMain, t: Transferable[] = []) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, t);
const parts: { r: Reconstruction; seg: Float32Array; n: number; on: boolean }[] = [];
let device: GPUDevice | null = null, gen = 0, chain: Promise<void> = Promise.resolve();

const ready = requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"] }).then((d) => { device = d.device; const i = d.adapter.info as GPUAdapterInfo & { isFallbackAdapter?: boolean }; post({ type: "gpu", ok: true, soft: !!i.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${i.architecture} ${i.device} ${i.description}`), name: [i.vendor, i.architecture].filter(Boolean).join(" ") }); }, () => post({ type: "gpu", ok: false, soft: true, name: "" }));

function segments(r: Reconstruction): { seg: Float32Array; n: number; box: number[] } {
  const b = r.beads, out: number[] = [], box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < b.n; i++) {
    const o = 6 * i, L = Math.hypot(b.p[o + 3]! - b.p[o]!, b.p[o + 4]! - b.p[o + 1]!), m = Math.max(1, Math.ceil(L / SEG));
    const a = ((Math.atan2(b.p[o + 4]! - b.p[o + 1]!, b.p[o + 3]! - b.p[o]!) % Math.PI) + Math.PI) % Math.PI;
    for (let q = 0; q < m; q++) {
      for (const s of [q / m, (q + 1) / m]) for (let k = 0; k < 3; k++) { const v = b.p[o + k]! + s * (b.p[o + 3 + k]! - b.p[o + k]!) - (k === 2 ? b.height[i]! / 2 : 0); out.push(v); box[k] = Math.min(box[k]!, v - b.height[i]! / 2); box[3 + k] = Math.max(box[3 + k]!, v + b.height[i]! / 2); }
      out.push(b.width[i]!, b.height[i]!, b.t0[i]! + (q / m) * (b.t1[i]! - b.t0[i]!), b.t0[i]! + ((q + 1) / m) * (b.t1[i]! - b.t0[i]!), a, b.feature[i]!, 0, 0, 0, 0, 0, 0, 0, 0);
    }
  }
  return { seg: new Float32Array(out), n: out.length / STRIDE, box };
}

function paint(p: (typeof parts)[number], res: Result): Float32Array {
  const s = p.seg.slice(), f = res.field, mx = f.nx + 1, my = f.ny + 1, { u, stress } = res.response;
  const cl = (v: number, n: number) => Math.min(n - 1, Math.max(0, v));
  for (let q = 0; q < p.n; q++) {
    const o = STRIDE * q;
    const ix = (k: number, v: number) => Math.floor((v - f.origin[k]!) / f.h);
    const c = cl(ix(0, (s[o]! + s[o + 3]!) / 2), f.nx) + f.nx * (cl(ix(1, (s[o + 1]! + s[o + 4]!) / 2), f.ny) + f.ny * cl(ix(2, s[o + 2]!), f.nz));
    const [xx, yy, zz, yz, xz, xy] = stress.subarray(6 * c, 6 * c + 6) as unknown as [number, number, number, number, number, number];
    s[o + 12] = Math.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (yz * yz + xz * xz + xy * xy));
    // Largest normal traction on planes containing the bead: across = in-plane normal, z = layer normal.
    const a = s[o + 10]!, n0 = -Math.sin(a), n1 = Math.cos(a), nn = n0 * n0 * xx + n1 * n1 * yy + 2 * n0 * n1 * xy, nz = n0 * xz + n1 * yz;
    s[o + 13] = Math.max(0, (nn + zz) / 2 + Math.hypot((nn - zz) / 2, nz));
    for (const [e, w] of [[0, 14], [3, 17]] as const) {
      const n = cl(Math.round((s[o + e]! - f.origin[0]) / f.h), mx) + mx * (cl(Math.round((s[o + e + 1]! - f.origin[1]) / f.h), my) + my * cl(Math.round((s[o + e + 2]! - f.origin[2]) / f.h), f.nz + 1));
      for (let d = 0; d < 3; d++) s[o + w + d] = u[3 * n + d]!;
    }
  }
  return s;
}

async function add(id: number, text: string) {
  // Voxel = the smallest stated layer height, coarsened until the part fits a laptop GPU.
  let h = 3e-4;
  const m = [...text.matchAll(/^;\s*(?:HEIGHT|LAYER_HEIGHT):\s*([\d.]+)/gim)].map((x) => Number(x[1])).filter((v) => v > 0.03).sort((a, b) => a - b);
  if (m.length) h = m[m.length >> 1]! * 1e-3;
  const cells = (r: Reconstruction) => r.deposit.phi.length;
  const want = h;
  // A quick coarse pass sizes the grid before committing to a fine one.
  const probe = reconstruct(text, { h: Math.max(h, 1e-3), material: PLA }), full = cells(probe) * (Math.max(h, 1e-3) / h) ** 3;
  if (full > 8e5) h *= Math.cbrt(full / 8e5);
  const r = reconstruct(text, { h, material: PLA, machine: MACHINE }), g = segments(r);
  parts[id] = { r, seg: g.seg, n: g.n, on: true };
  const copy = g.seg.slice();
  const warnings = [...r.warnings, ...r.unmodelled.map(([k, v]) => `${k} ignored (${v}x)`)];
  if (h > want * 1.01) warnings.unshift(`voxels ${(h * 1e3).toFixed(2)} mm are taller than the ${(want * 1e3).toFixed(2)} mm layers: overhang check and stiffness are coarse`);
  post({ type: "part", id, seg: copy, n: g.n, box: g.box, duration: r.duration, mass: r.mass, unsupported: r.unsupported, dropped: r.dropped, findings: r.feasibility.findings, features: r.beads.features, warnings, h, sources: r.beads.n }, [copy.buffer]);
}

async function evalAll(kind: Kind, mine: number, jobs: Record<number, number>) {
  await ready;
  const solve = async (p: Parameters<typeof solveVoxels>[0]) => (device ? solveVoxelsGpu(device, p, { tol: 1e-5, maxPasses: 8 }) : solveVoxels(p, { tol: 1e-5 }));
  for (const [q, sc] of SCENARIOS.entries()) for (let id = 0; id < parts.length; id++) {
    if (mine !== gen) return;
    const p = parts[id]; if (!p || q >= (jobs[id] ?? 0)) continue;
    const t = performance.now();
    try {
      const res = await evaluate(p.r, PLA, kind, sc, solve, 10);
      if (mine !== gen) return;
      const seg = sc === SCENARIOS[0] ? paint(p, res) : undefined;
      if (!(res.response.relResidual <= 1e-5)) { post({ type: "error", id, message: `solve stopped at residual ${res.response.relResidual.toExponential(1)}; result not used` }); continue; }
      post({ type: "result", id, gen: mine, k: { scenario: sc, stiffness: res.stiffness }, seg, ms: performance.now() - t, residual: res.response.relResidual }, seg ? [seg.buffer] : []);
    } catch (e) { post({ type: "error", id, message: (e as Error).message }); }
  }
  post({ type: "done", gen: mine });
}

self.onmessage = (ev: MessageEvent<{ type: "add"; id: number; text: string } | { type: "eval"; kind: Kind; gen: number; jobs: Record<number, number> }>) => {
  const m = ev.data;
  if (m.type === "eval") gen = m.gen;
  chain = chain.then(async () => { try { await (m.type === "add" ? add(m.id, m.text) : evalAll(m.kind, m.gen, m.jobs)); } catch (e) { post({ type: "error", id: m.type === "add" ? m.id : undefined, message: (e as Error).message }); } });
};
