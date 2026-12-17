// Between the page and its worker. No code that runs on import.

/** Floats per segment: p0 3, p1 3, width, height, t0, t1, angle, feature, then results: vm, weld, u0 3, u1 3. */
export const STRIDE = 20;
export type ToMain =
  | { type: "part"; id: number; seg: Float32Array; n: number; box: number[]; duration: number; mass: number; unsupported: number; dropped: number; findings: { check: string; worst: number; limit: number; unit: string }[]; features: string[]; warnings: string[]; h: number; sources: number }
  | { type: "result"; id: number; gen: number; k: { scenario: { kappa: number; stretch: number }; stiffness: number }; seg?: Float32Array; ms: number; residual: number }
  | { type: "done"; gen: number } | { type: "error"; id?: number; message: string } | { type: "gpu"; ok: boolean; soft: boolean; name: string };

