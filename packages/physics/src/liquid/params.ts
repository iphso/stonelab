import { uniformStruct } from "webgpu-compute-kit";

/** Per-step uniforms shared by every simulation kernel. The WGSL `struct Params` is
 * generated from this same list (see shaders.ts), so the two can't drift apart. */
export const SIM_PARAMS = uniformStruct([
  ["dims", "vec3u"],
  ["numParticles", "u32"],
  ["domain", "vec3f"],
  ["dx", "f32"],
  ["invDx", "f32"],
  ["dt", "f32"],
  ["dtPrev", "f32"],
  // Body acceleration (m/s^2): gravity, plus any sideways "shake" the user adds.
  ["gravity", "vec3f"],
  ["flipRatio", "f32"],
  // eta_phi * m0 (Eq. 13's denominator).
  ["etaM0", "f32"],
  // epsilon_rho in Eq. 15: floor on the face density so beta stays bounded.
  ["rhoFloor", "f32"],
  // Global jitter strength gamma (Eq. 10); attenuated per particle (Algorithm 1, line 25).
  ["jitter", "f32"],
  ["step", "u32"],
  ["seed", "u32"],
  ["maxSubsteps", "u32"],
  ["numCells", "u32"],
  ["offV", "u32"],
  ["offW", "u32"],
  ["numFaces", "u32"],
  // epsilon_m in Eq. 9: faces with less deposited mass are "under-sampled" (extrapolated).
  ["massEps", "f32"],
  // Volume-drift correction gain (a Tide extension, not in the paper -- see classifySource).
  ["densityCorrection", "f32"],
  // Reference mass m0 (Sec. 3.6).
  ["m0", "f32"],
  // Interactive "hand": particles within handRadius of hand are blended toward handVel by
  // up to handStrength per step (0 when nothing is being dragged).
  ["hand", "vec3f"],
  ["handRadius", "f32"],
  ["handVel", "vec3f"],
  ["handStrength", "f32"],
  // Air density relative to the liquid (0: air is empty space, the free-surface case).
  ["airDensity", "f32"],
  // Surface tension sigma / rho_liquid (m^3/s^2); 0 disables (see shaders.ts, "Surface tension").
  ["surfaceTension", "f32"],
  // Simulated time at the start of the step (s): the sea's wave generation (scene.sea).
  ["time", "f32"],
  // The tank's place in the sea (m, wrapped: ocean.ts wrapOrigin): the waves are the world's.
  ["seaOrigin", "vec2f"],
] as const);

export type SimParamValues = Parameters<typeof SIM_PARAMS.pack>[0];

/** Slots in Tide's small diagnostics buffer (the pressure solver keeps its own scalars). */
export const SCALAR = {
  MAX_SPEED: 0,
  COUNT: 4,
} as const;

