// FdtdSolver's kernels, with the grid's sizes and the workgroup's shape baked in (like fire's):
// one thread per node (node = i + (nx+1)(j + (ny+1)k)) or per cell, a 3D tile of them to a
// workgroup (WORKGROUP; tunable per solver).
// Two dispatches per step: H (whose thread 0 also advances the clock and records the probe), then
// E. yee.ts has the layout and the equations; yeeStepReference is the CPU twin of the pair.
import type { Dims } from "../grid/grid.js";
import type { YeeBoundary } from "./yee.js";

export type Workgroup = readonly [number, number, number];
/** The default tile. Timing other shapes in headless Chrome on an Apple GPU gave results that
 * varied 5-10x run to run, so none is claimed better; FdtdOptions.workgroup is there to tune on
 * a real GPU with timestamp queries. */
export const WORKGROUP: Workgroup = [4, 4, 4];

/** Workgroups covering an (x, y, z) grid of threads. */
export function dispatchGrid(threads: readonly [number, number, number], workgroup: Workgroup = WORKGROUP): [number, number, number] {
  return [0, 1, 2].map((a) => Math.ceil(threads[a]! / workgroup[a]!)) as [number, number, number];
}

/** Params uniform: 16 x 4 bytes (writeParams in solver.ts) */
const PARAMS = /* wgsl */ `
struct Params {
  srcNode: u32,       // node of the source edge
  srcComponent: u32,  // 0 x, 1 y, 2 z
  waveform: u32,      // 0 continuous (ramped in), 1 Gaussian pulse, 2 off
  rampSteps: u32,
  amplitude: f32,     // V/m added per step at full drive
  cyclesPerStep: f32, // f dt
  pulseCentre: f32,   // steps after the source (re)starts
  pulseWidth: f32,    // steps (1/e half-width)
  average: f32,       // weight of each step in the running mean of E^2
  hCoefficient: f32,  // dt / (mu0 dx)
  srcPlane: u32,      // 0: the one edge srcNode; 1: every live edge of srcComponent at z = srcK
  volumeComponent: u32, // the component volume's E component: 0 x, 1 y, 2 z
  probeNode: u32,       // the spectrum probe: E.(probeComponent) at probeNode after every step,
  probeComponent: u32,  // into a ring of probeLength samples
  probeLength: u32,
  srcK: u32,
};
// Advanced by the H update's thread 0, before that step's E update reads it: E sees
// sourceStep - 1 and phaseBefore, the values for its own step.
struct Clock {
  step: u32,          // H updates so far
  sourceStep: u32,    // H updates since the source (re)started
  phase: f32,         // source phase in cycles, [0, 1), for the next step
  phaseBefore: f32,   // the phase this step's E update uses
};
`;

/** Index arithmetic for the boundary: neighbours wrap across a periodic axis (whose node n_a
 * duplicates node 0 and is left alone), clamp elsewhere (where the coefficients make them inert). */
function prelude(dims: Dims, boundary: YeeBoundary = {}): string {
  const [nx, ny, nz] = dims;
  const px = boundary.x === "periodic";
  const py = boundary.y === "periodic";
  return /* wgsl */ `${PARAMS}
const NX: u32 = ${nx}u;
const NY: u32 = ${ny}u;
const NZ: u32 = ${nz}u;
fn node(i: u32, j: u32, k: u32) -> u32 {
  return i + (NX + 1u) * (j + (NY + 1u) * k);
}
fn ip(i: u32) -> u32 { return ${px ? "(i + 1u) % NX" : "min(i + 1u, NX)"}; }
fn jp(j: u32) -> u32 { return ${py ? "(j + 1u) % NY" : "min(j + 1u, NY)"}; }
fn im(i: u32) -> u32 { return ${px ? "(i + NX - 1u) % NX" : "max(i, 1u) - 1u"}; }
fn jm(j: u32) -> u32 { return ${py ? "(j + NY - 1u) % NY" : "max(j, 1u) - 1u"}; }
// the duplicate last node of a periodic axis carries nothing
const LAST_I: u32 = ${px ? "NX - 1u" : "NX"};
const LAST_J: u32 = ${py ? "NY - 1u" : "NY"};
`;
}

const size = (w: Workgroup) => `@workgroup_size(${w[0]}, ${w[1]}, ${w[2]})`;
export const nodeThreads = (dims: Dims): [number, number, number] => [dims[0] + 1, dims[1] + 1, dims[2] + 1];
export const cellThreads = (dims: Dims): [number, number, number] => [dims[0], dims[1], dims[2]];

export function updateHSource(dims: Dims, workgroup: Workgroup = WORKGROUP, boundary: YeeBoundary = {}): string {
  const absorbing = boundary.z === "absorbing";
  return /* wgsl */ `${prelude(dims, boundary)}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> E: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> H: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> clock: Clock;
@group(0) @binding(4) var<storage, read_write> probe: array<f32>;
${absorbing ? "@group(0) @binding(5) var<storage, read_write> murBefore: array<vec2<f32>>;" : ""}

@compute ${size(workgroup)}
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  let k = gid.z;
  if (i > NX || j > NY || k > NZ) {
    return;
  }
  let n = node(i, j, k);
  if (n == 0u) {
    // E as the last step left it is sample clock.step - 1; then on to this step
    if (clock.step > 0u) {
      let e = E[p.probeNode];
      var v = e.x;
      if (p.probeComponent == 1u) {
        v = e.y;
      } else if (p.probeComponent == 2u) {
        v = e.z;
      }
      probe[(clock.step - 1u) % p.probeLength] = v;
    }
    clock.step = clock.step + 1u;
    clock.sourceStep = clock.sourceStep + 1u;
    clock.phaseBefore = clock.phase;
    clock.phase = fract(clock.phase + p.cyclesPerStep);
  }
  let e = E[n];
  ${absorbing ? `// Mur needs the tangential E on and next to each z face as it was before this step
  let plane = i + (NX + 1u) * j;
  let face = (NX + 1u) * (NY + 1u);
  if (k == 0u) { murBefore[plane] = e.xy; }
  if (k == 1u) { murBefore[face + plane] = e.xy; }
  if (k == NZ - 1u) { murBefore[2u * face + plane] = e.xy; }
  if (k == NZ) { murBefore[3u * face + plane] = e.xy; }` : ""}
  let eip = E[node(ip(i), j, k)];
  let ejp = E[node(i, jp(j), k)];
  let ekp = E[node(i, j, min(k + 1u, NZ))];
  let curl = vec3<f32>(
    (ejp.z - e.z) - (ekp.y - e.y),
    (ekp.x - e.x) - (eip.z - e.z),
    (eip.y - e.y) - (ejp.x - e.x),
  );
  // a component whose position is outside the box stays 0
  let live = vec3<f32>(
    select(0.0, 1.0, j < NY && k < NZ && i <= LAST_I),
    select(0.0, 1.0, i < NX && k < NZ && j <= LAST_J),
    select(0.0, 1.0, i < NX && j < NY),
  );
  H[n] = vec4<f32>(H[n].xyz - p.hCoefficient * curl * live, 0.0);
}
`;
}

export function updateESource(dims: Dims, workgroup: Workgroup = WORKGROUP, boundary: YeeBoundary = {}): string {
  return /* wgsl */ `${prelude(dims, boundary)}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> E: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> H: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> coefficients: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> meanSquare: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> clock: Clock;

const TAU: f32 = 6.283185307179586;

fn drive() -> f32 {
  let s = f32(clock.sourceStep - 1u);
  let carrier = sin(TAU * clock.phaseBefore);
  if (p.waveform == 0u) {
    let r = clamp(s / max(f32(p.rampSteps), 1.0), 0.0, 1.0);
    return p.amplitude * r * r * (3.0 - 2.0 * r) * carrier;
  }
  if (p.waveform == 1u) {
    let x = (s - p.pulseCentre) / p.pulseWidth;
    return p.amplitude * exp(-x * x) * carrier;
  }
  return 0.0;
}

@compute ${size(workgroup)}
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  let k = gid.z;
  if (i > NX || j > NY || k > NZ) {
    return;
  }
  let n = node(i, j, k);
  let h = H[n];
  let him = H[node(im(i), j, k)];
  let hjm = H[node(i, jm(j), k)];
  let hkm = H[node(i, j, max(k, 1u) - 1u)];
  let curl = vec3<f32>(
    (h.z - hjm.z) - (h.y - hkm.y),
    (h.x - hkm.x) - (h.z - him.z),
    (h.y - him.y) - (h.x - hjm.x),
  );
  let ca = coefficients[2u * n].xyz;
  let cb = coefficients[2u * n + 1u].xyz;
  var e = ca * E[n].xyz + cb * curl;
  let driven = select(n == p.srcNode, k == p.srcK && cb[p.srcComponent] != 0.0, p.srcPlane == 1u);
  if (driven) {
    e[p.srcComponent] = e[p.srcComponent] + drive();
  }
  E[n] = vec4<f32>(e, 0.0);
  meanSquare[n] = vec4<f32>(mix(meanSquare[n].xyz, e * e, p.average), 0.0);
}
`;
}

/** Cell-centred field volumes for rendering and coupling: rms |E| (V/m, from the running mean
 * of E^2 on the cell's 12 edges), and one instantaneous component (mean of its 4 edges, signed). */
export function volumeSource(dims: Dims, workgroup: Workgroup = WORKGROUP): string {
  return /* wgsl */ `${prelude(dims)}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> E: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> meanSquare: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> rms: array<f32>;
@group(0) @binding(4) var<storage, read_write> component: array<f32>;

@compute ${size(workgroup)}
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  let k = gid.z;
  if (i >= NX || j >= NY || k >= NZ) {
    return;
  }
  let cell = i + NX * (j + NY * k);
  // the cell's edges along x, y and z: 4 each (var: indexed with a loop counter)
  var x = array<u32, 4>(node(i, j, k), node(i, j + 1u, k), node(i, j, k + 1u), node(i, j + 1u, k + 1u));
  var y = array<u32, 4>(node(i, j, k), node(i + 1u, j, k), node(i, j, k + 1u), node(i + 1u, j, k + 1u));
  var z = array<u32, 4>(node(i, j, k), node(i + 1u, j, k), node(i, j + 1u, k), node(i + 1u, j + 1u, k));
  var s = 0.0;
  for (var q = 0u; q < 4u; q = q + 1u) {
    s = s + meanSquare[x[q]].x + meanSquare[y[q]].y + meanSquare[z[q]].z;
  }
  rms[cell] = sqrt(s / 4.0);
  var v = 0.0;
  for (var q = 0u; q < 4u; q = q + 1u) {
    if (p.volumeComponent == 0u) {
      v = v + E[x[q]].x;
    } else if (p.volumeComponent == 1u) {
      v = v + E[y[q]].y;
    } else {
      v = v + E[z[q]].z;
    }
  }
  component[cell] = v / 4.0;
}
`;
}

/** First-order Mur on the z faces, after the E update: each face's tangential E from the wave
 * arriving at it (yee.ts yeeStepReference), wherever the edge next in is live. `mur` holds the
 * factors at z = 0 and z = nz (murFactor). One thread per (i, j). */
export function murSource(dims: Dims, mur: [number, number], workgroup: Workgroup = WORKGROUP, boundary: YeeBoundary = {}): string {
  return /* wgsl */ `${prelude(dims, boundary)}
@group(0) @binding(0) var<storage, read_write> E: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> coefficients: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> murBefore: array<vec2<f32>>;

const MUR_LOW: f32 = ${mur[0]};
const MUR_HIGH: f32 = ${mur[1]};

@compute ${size(workgroup)}
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let j = gid.y;
  if (i > NX || j > NY || gid.z != 0u) {
    return;
  }
  let plane = i + (NX + 1u) * j;
  let face = (NX + 1u) * (NY + 1u);
  // z = 0 from the edge at k = 1; z = nz from the edge at k = nz - 1
  let liveLow = coefficients[2u * node(i, j, 1u) + 1u].xy != vec2<f32>(0.0);
  let liveHigh = coefficients[2u * node(i, j, NZ - 1u) + 1u].xy != vec2<f32>(0.0);
  let low = murBefore[face + plane] + MUR_LOW * (E[node(i, j, 1u)].xy - murBefore[plane]);
  let high = murBefore[2u * face + plane] + MUR_HIGH * (E[node(i, j, NZ - 1u)].xy - murBefore[3u * face + plane]);
  let n0 = node(i, j, 0u);
  let n1 = node(i, j, NZ);
  E[n0] = vec4<f32>(select(E[n0].xy, low, liveLow), E[n0].zw);
  E[n1] = vec4<f32>(select(E[n1].xy, high, liveHigh), E[n1].zw);
}
`;
}
