import { beforeAll, describe, expect, it } from "vitest";
import { readBuffers, requestComputeDevice } from "webgpu-compute-kit";
import { initialScalars, initialVelocity } from "../../../src/solver3d/init.js";
import { MASK } from "../../../src/solver3d/geometry.js";
import { Solver3D } from "../../../src/solver3d/solver.js";
import { pSat, THERMO } from "../../../src/solver3d/thermo.js";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const wSat = (T: number) => (0.622 * pSat(T)) / (THERMO.P_ATM - pSat(T));

describe.skipIf(!hasGpu)("solver3d condensation fog on the GPU", () => {
  it("a supersaturated still volume relaxes to saturation on activated CCN, conserving water and enthalpy", async () => {
    const T0 = 15, w0 = 1.1 * wSat(T0), h = 0.02;
    const s = new Solver3D(device, {
      grid: { nx: 16, ny: 16, nz: 8, h, hz: h },
      geometry: { tube: { radius: 0.13 } },
      fluid: { nu: 1.6e-5, rho: 1.2 },
      sgs: { model: "none" },
      scalars: [
        { name: "T", kappa: 2.2e-5, wall: { type: "neumann", flux: 0 }, initial: T0 },
        { name: "w", kappa: 2.6e-5, wall: { type: "neumann", flux: 0 }, initial: w0 },
      ],
      // no mist (lwc 0), no wall deposition (u* 0, no gravity, no phoresis): the fog's only exchange is the vapour
      mist: { lwc: 0, mmd: 10e-6, bins: 1, uStar: 0, phoresis: false, inletT: T0, inletW: w0, slotT: 0, slotW: 1, fog: {} },
      time: { tEnd: 10, dt: 5e-3 },
    });
    await s.setState(initialVelocity(s.config, s.geom, s.mask), initialScalars(s.config, s.n));
    const cells: number[] = [];
    for (let i = 0; i < s.n; i++) if (s.mask[i]! & MASK.CENTRE) cells.push(i);
    const state = async () => {
      const { scalars } = await s.readState();
      const [fb] = await readBuffers(device, [{ buffer: s.fog!.current, byteLength: 32 * s.n, byteOffset: s.fog!.offset }]);
      let W = 0, H = 0, S = 0, Nf = 0, Nc = 0;
      for (const i of cells) {
        const T = scalars[4 * i]!, w = scalars[4 * i + 1]!, M = fb![8 * i + 4]!;
        W += w + M;
        H += THERMO.CP_A * T + w * (THERMO.L0 + THERMO.CP_V * T) + M * THERMO.CP_L * T;
        S += w / wSat(T);
        Nf += fb![8 * i]!;
        Nc += fb![8 * i + 3]!;
      }
      const k = cells.length;
      return { W: W / k, H: H / k, S: S / k, Nf: Nf / k, Nccn: Nc / k };
    };
    const a = await state();
    expect(a.S).toBeCloseTo(1.1, 3);
    s.advance(600); // 3 s
    const b = await state();
    // relaxed to (just above) saturation: the fog drops' equilibrium is S_eq ~ 1 + 1e-4
    expect(b.S).toBeLessThan(1.003);
    expect(b.S).toBeGreaterThan(0.999);
    // activated CCN became fog drops, number conserved (no deposition, no evaporation below the haze floor)
    // stonelab.ccn.activated(CT_EXHAUST_MODES, s = 0.1, 15 C): 0.8995 of the CCN (all activate in the first steps)
    expect(Math.abs(b.Nf / a.Nccn - 0.8995)).toBeLessThan(0.02);
    expect(Math.abs(b.Nf + b.Nccn - a.Nccn) / a.Nccn).toBeLessThan(1e-3);
    // water (vapour + fog liquid) and moist enthalpy per kg dry air are conserved
    expect(Math.abs(b.W - a.W) / (w0 - wSat(T0))).toBeLessThan(2e-3);
    const latent = THERMO.L0 * (w0 - wSat(T0));
    expect(Math.abs(b.H - a.H) / latent).toBeLessThan(1e-2);
    s.destroy();
  });
});
