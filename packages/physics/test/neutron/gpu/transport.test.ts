// GPU transport vs the CPU reference on the same neutpack, geometry, seed and
// histories. f32 vs f64 parts histories after a while, so the check is
// statistical: TBR and per-layer heating within 4 combined standard errors.
// Needs a neutpack from export_neutpack.py ($NEUTPACK, else $STONELAB_DATA/neutpack/VITAMIN-J-175_leg3);
// skipped without one.
import { existsSync, readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { ACT_GC, BlanketGeometry, GpuTransport, activationTrackFromFlux, parseNeutpack, REGIONS, tbr, transportReference, type ActivationSidecar } from "../../../src/neutron/index.js";
import { dataPath } from "../../data";

const PACK = process.env.NEUTPACK ?? dataPath("neutpack/VITAMIN-J-175_leg3");
let device: GPUDevice;

describe.skipIf(!existsSync(`${PACK}/manifest.json`))("neutron transport, GPU vs CPU", () => {
  beforeAll(async () => {
    ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
  });

  it("agrees on TBR and layer heating", async () => {
    const bin = readFileSync(`${PACK}/data.bin`);
    const pack = parseNeutpack(JSON.parse(readFileSync(`${PACK}/manifest.json`, "utf8")),
      bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
    const geom = new BlanketGeometry();
    const N = 40000;
    const cpu = transportReference(pack, geom, N, { seed: 7, batches: 20 });
    // coarse activation groups: 8 bands of fine groups (the tally is what's tested, not the bands)
    const act = { G: pack.G, Gc: ACT_GC, coarseOf: Int32Array.from({ length: pack.G }, (_, g) => Math.min(ACT_GC - 1, Math.floor((g * ACT_GC) / pack.G))) } as ActivationSidecar;
    const gpuT = new GpuTransport(device, pack, geom, undefined, 4096, 2, undefined, null, { activation: act });
    const t0 = performance.now();
    const gpu = await gpuT.run(N, 7);
    const sec = (performance.now() - t0) / 1000;
    const c = tbr(cpu);
    const gm = gpu.batchTBR.reduce((a, b) => a + b, 0) / gpu.batchTBR.length;
    const gse = Math.sqrt(gpu.batchTBR.reduce((a, b) => a + (b - gm) ** 2, 0) / (gpu.batchTBR.length - 1) / gpu.batchTBR.length);
    const g = gpu.tritium[REGIONS.indexOf("channel")]! + gpu.tritium[REGIONS.indexOf("blanket")]!;
    console.log(JSON.stringify({ cpuTBR: c, gpuTBR: { mean: g, stderr: gse }, gpuHistPerSec: N / sec,
      tfTrack: { cpu: cpu.fastTrackCoil, gpu: gpu.fastTrackCoil },
      heating_ratio: Object.fromEntries(REGIONS.map((r, i) => [r, cpu.heatingEV[i]! > 0 ? gpu.heatingEV[i]! / cpu.heatingEV[i]! : null])) }, null, 1));
    expect(Math.abs(g - c.mean)).toBeLessThan(4 * Math.hypot(c.stderr, gse));
    for (const r of ["fw", "vv_in", "channel", "be", "vv_out", "blanket"]) {
      const i = REGIONS.indexOf(r as (typeof REGIONS)[number]);
      expect(gpu.heatingEV[i]! / cpu.heatingEV[i]!).toBeGreaterThan(0.95);
      expect(gpu.heatingEV[i]! / cpu.heatingEV[i]!).toBeLessThan(1.05);
    }
    // coarse-group track per region: the activation tally against the CPU's per-group flux
    const ref = activationTrackFromFlux(cpu.flux, pack.G, act);
    for (const r of ["fw", "vv_in", "channel", "be", "vv_out", "blanket"]) {
      const i = REGIONS.indexOf(r as (typeof REGIONS)[number]);
      for (const c of [0, 2, 4]) {
        const a = gpu.actTrack[i * ACT_GC + c]!, b = ref[i * ACT_GC + c]!;
        expect(Math.abs(a / b - 1)).toBeLessThan(0.05);
      }
    }
    gpuT.destroy();
  }, 600_000);

  it("spectral diagnostic: leaves every other tally bit-identical, its face rows add up to the TF tally", async () => {
    const bin = readFileSync(`${PACK}/data.bin`);
    const pack = parseNeutpack(JSON.parse(readFileSync(`${PACK}/manifest.json`, "utf8")),
      bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
    // a thin inboard build, so the coil face sees fast neutrons within 400k histories
    const geom = new BlanketGeometry({ blanket_in_cm: 20, shield_in_cm: 25 });
    const spec = { r0: geom.shield.rmin - 66, h: 3, n: 40 };
    const a = new GpuTransport(device, pack, geom, undefined, 1 << 16, 2, undefined, null, { photons: false });
    const b = new GpuTransport(device, pack, geom, undefined, 1 << 16, 2, undefined, null, { photons: false, spectra: spec });
    const ta = await a.run(400_000, 5, undefined, false), tb = await b.run(400_000, 5, undefined, false);
    a.destroy(); b.destroy();
    expect(Array.from(tb.tritium)).toEqual(Array.from(ta.tritium));
    expect(Array.from(tb.heatingEV)).toEqual(Array.from(ta.heatingEV));
    expect(tb.fastTrackCoil).toBe(ta.fastTrackCoil);
    expect(ta.spectra ?? null).toBeNull();
    const G = pack.G, sp = tb.spectra!;
    expect(sp.length).toBe((4 + spec.n) * G);
    const edges = pack.groupEdgesEV;
    let fast = 0;
    for (let g = 0; g < G; g++) if (edges[G - 1 - g]! >= 0.1e6) fast += sp[g]!;
    expect(fast).toBeGreaterThan(0);
    // f32 atomics per dispatch vs the f32 workgroup sum: same scores, different rounding
    expect(Math.abs(fast / tb.fastTrackCoil - 1)).toBeLessThan(1e-3);
    // the profile's coil bins inside the face (|Z| < 1 m, 3 cm) carry no more than the coil row
    let prof = 0, coil = 0;
    for (let g = 0; g < G; g++) { coil += sp[3 * G + g]!; for (let i = 0; i < 22; i++) prof += sp[(4 + i) * G + g]!; }
    expect(prof).toBeLessThanOrEqual(coil * (1 + 1e-4));
  }, 600_000);
});
