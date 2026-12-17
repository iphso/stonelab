import { describe, expect, it } from "vitest";
import { WindowManager, DEFAULT_WINDOW } from "../../src/fire/window.js";
import type { FireSolver } from "../../src/fire/solver.js";

// WindowManager.check reads the solver's activity back (active: level per block, activeHot: fire
// next to it). A stand-in device serves those read-backs from arrays: a copy into a read buffer
// carries its source's data, mapAsync resolves at once.
function standIn(data: Map<object, Uint32Array>): GPUDevice {
  return {
    createBuffer: (d: GPUBufferDescriptor) => {
      const b = { size: d.size, data: new Uint32Array(d.size / 4), mapAsync: async () => {}, getMappedRange: () => b.data.buffer, unmap() {}, destroy() {} };
      return b;
    },
    createCommandEncoder: () => {
      const copies: [object, { data: Uint32Array }][] = [];
      return { copyBufferToBuffer: (src: object, _o: number, dst: { data: Uint32Array }) => copies.push([src, dst]), finish: () => copies };
    },
    queue: { submit: (cmds: [object, { data: Uint32Array }][][]) => { for (const c of cmds) for (const [src, dst] of c) dst.data.set(data.get(src)!.subarray(0, dst.data.length)); } },
  } as unknown as GPUDevice;
}

/** A window of `dims` cells of `dx` m at the origin, its blocks (8 cells) active / hot where `fire` says. */
function window(dims: [number, number, number], dx: number, fire: (i: number, j: number, k: number) => boolean) {
  const bd = dims.map((d) => d / 8) as [number, number, number];
  const active = new Uint32Array(bd[0] * bd[1] * bd[2]), hot = new Uint32Array(active.length);
  for (let k = 0; k < bd[2]; k++) for (let j = 0; j < bd[1]; j++) for (let i = 0; i < bd[0]; i++) {
    const f = fire(i, j, k), id = i + bd[0] * (j + bd[1] * k);
    active[id] = f ? 3 : 0;
    hot[id] = f ? 1 : 0;
  }
  const buffers = { active: { size: active.byteLength }, activeHot: { size: hot.byteLength } };
  const solver = { time: 10, origin: [0, 0, 0], grid: { dims, dx, cells: dims[0] * dims[1] * dims[2] }, buffers } as unknown as FireSolver;
  return { solver, device: standIn(new Map<object, Uint32Array>([[buffers.active, active], [buffers.activeHot, hot]])) };
}

describe("window", () => {
  const dims: [number, number, number] = [64, 32, 64], dx = 0.0625;
  const budget = dims[0] * dims[1] * dims[2];

  it("a fire wider than its budget gets cells twice the size, not cut at its sides", async () => {
    // fire in every block up to half the height: it reaches all four sides
    const { solver, device } = window(dims, dx, (_i, j) => j < 2);
    const plan = await new WindowManager({ ...DEFAULT_WINDOW, budget, smokeBudget: budget, maxDx: 0.2 }).check(device, solver);
    expect(plan?.dx).toBeCloseTo(2 * dx);
    // the new window holds the old one's footprint (the fire) and stays within the budget
    expect(plan!.dims[0] * plan!.dims[1] * plan!.dims[2]).toBeLessThanOrEqual(budget);
    expect(plan!.origin[0]).toBeLessThanOrEqual(0);
    expect(plan!.origin[0] + plan!.dims[0] * plan!.dx!).toBeGreaterThanOrEqual(dims[0] * dx);
    expect(plan!.origin[2] + plan!.dims[2] * plan!.dx!).toBeGreaterThanOrEqual(dims[2] * dx);
  });

  it("without maxDx the window keeps its cells", async () => {
    const { solver, device } = window(dims, dx, (_i, j) => j < 2);
    const plan = await new WindowManager({ ...DEFAULT_WINDOW, budget, smokeBudget: budget, maxDx: 0 }).check(device, solver);
    expect(plan?.dx).toBeUndefined();
  });

  it("a flare reaching the top doesn't coarsen it", async () => {
    // a column of fire in the middle, floor to roof: it touches no side
    const { solver, device } = window(dims, dx, (i, _j, k) => i >= 3 && i <= 4 && k >= 3 && k <= 4);
    const plan = await new WindowManager({ ...DEFAULT_WINDOW, budget, smokeBudget: budget, maxDx: 0.2 }).check(device, solver);
    expect(plan?.dx).toBeUndefined();
  });
});
