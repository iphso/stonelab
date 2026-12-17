// How the simulated water's surface compares with the open sea's, wavelength by wavelength:
// the slope power per octave of each, on the same patch (the tank's middle, clear of its
// relaxation zone) and the same grid (the render field's columns), and their ratio -- log10,
// 0 where the tank has as much detail as the sea round it.
//   npm run sea-spectrum -- [--seconds=12] [--from=6] [--every=0.5] [--stir=s] [--lags] [--one-way]
//
// The tank: its rendered surface (LiquidRenderer.surfaceHeights). The sea: what the renderer
// draws there if the tank weren't -- the swell (exact, at the same time and place) and the
// detail's spectrum (ocean.ts detailSpectrum, synthesized with random phases: the renderer's
// own detail is one such draw) --, both windowed and transformed the same way. "residual" is
// the tank less the swell: what the simulation adds of its own.
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import { LOOKS } from "@stonelab/render/liquid/looks";
import { wrapOrigin } from "@stonelab/physics/liquid/ocean";
import { createSimulation, defaultCamera, domainOf } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const num = (k: string, d: number) => (typeof args[k] === "string" ? Number(args[k]) : d);
const seconds = num("seconds", 12);
const from = num("from", 6);
const every = num("every", 0.5);
const stir = num("stir", 0);

/** In-place radix-2 complex FFT (n a power of two). */
function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j]!, re[i]!];
      [im[i], im[j]] = [im[j]!, im[i]!];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len)
      for (let k = 0; k < len / 2; k++) {
        const [c, s] = [Math.cos(a * k), Math.sin(a * k)];
        const [p, q] = [i + k, i + k + len / 2];
        const tr = re[q]! * c - im[q]! * s;
        const ti = re[q]! * s + im[q]! * c;
        re[q] = re[p]! - tr;
        im[q] = im[p]! - ti;
        re[p] = re[p]! + tr;
        im[p] = im[p]! + ti;
      }
  }
}

/** 2-D FFT of an n x n real field (x fastest): its power |F|^2. */
function power2d(field: Float64Array, n: number): Float64Array {
  const re = new Float64Array(field);
  const im = new Float64Array(n * n);
  const rr = new Float64Array(n);
  const ri = new Float64Array(n);
  for (let pass = 0; pass < 2; pass++)
    for (let a = 0; a < n; a++) {
      for (let b = 0; b < n; b++) {
        const i = pass === 0 ? a * n + b : b * n + a;
        rr[b] = re[i]!;
        ri[b] = im[i]!;
      }
      fft(rr, ri);
      for (let b = 0; b < n; b++) {
        const i = pass === 0 ? a * n + b : b * n + a;
        re[i] = rr[b]!;
        im[i] = ri[b]!;
      }
    }
  return re.map((r, i) => r * r + im[i]! * im[i]!);
}

const device = await nodeDevice();
const { solver, scene } = createSimulation(device, "ocean", {});
const renderer = new LiquidRenderer(device, "rgba8unorm", solver, scene.glass, { look: LOOKS.ocean });
await renderer.ready;
const ocean = renderer.ocean!;
renderer.wakes!.feedback = !args["one-way"];
const domain = domainOf(solver);
const camera = defaultCamera(domain, scene.view, true);
const target = device.createTexture({ size: [64, 64], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });

// The patch: the tank's middle, clear of the relaxation zone and the forcing's ramp, in render
// columns, Hann-windowed.
const { nx: rx, voxel } = await renderer.surfaceHeights();
const margin = ocean.zone + 0.4;
// (Zero-padded to a power of two for the transform.)
const m = Math.floor((domain[0] - 2 * margin) / voxel);
let n = 1;
while (n < m) n *= 2;
const i0 = Math.round(rx / 2 - m / 2);
const x0 = (i0 + 0.5) * voxel;
const hann = Float64Array.from({ length: m }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 0.5)) / m));
console.log(`patch: ${m}^2 columns of ${(voxel * 100).toFixed(2)} cm (${(m * voxel).toFixed(2)} m), from x = z = ${x0.toFixed(2)} m`);

// Octave bands of wavelength, from the patch's size down to two columns.
const bands: [number, number][] = [];
for (let hi = (m * voxel) / 2; hi / 2 >= 2 * voxel - 1e-9; hi /= 2) bands.push([hi / 2, hi]);

/** Slope power in each band of a patch's (windowed) heights. */
function bandPower(h: Float64Array): number[] {
  let mean = 0;
  for (const v of h) mean += v;
  mean /= h.length;
  const w = new Float64Array(n * n);
  for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) w[j * n + i] = (h[j * m + i]! - mean) * hann[i]! * hann[j]!;
  const p = power2d(w, n);
  const out = bands.map(() => 0);
  const dk = (2 * Math.PI) / (n * voxel);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const kx = (i < n / 2 ? i : i - n) * dk;
      const kz = (j < n / 2 ? j : j - n) * dk;
      const k = Math.hypot(kx, kz);
      if (k === 0) continue;
      const lambda = (2 * Math.PI) / k;
      const b = bands.findIndex(([lo, hi]) => lambda > lo && lambda <= hi);
      if (b >= 0) out[b] = out[b]! + k * k * p[j * n + i]!;
    }
  return out;
}

// The detail: random-phase draws from its spectrum on a periodic tile the patch's size (each
// snapshot a fresh draw, as the renderer's detail moves on).
let seed = 12345;
const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
function detailDraw(): Float64Array {
  const L = n * voxel;
  const dk = (2 * Math.PI) / L;
  const re = new Float64Array(n * n);
  const im = new Float64Array(n * n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const kx = (i < n / 2 ? i : i - n) * dk;
      const kz = (j < n / 2 ? j : j - n) * dk;
      // The two-sided spectrum: half of each wave's variance at k, half at -k.
      const a = Math.sqrt((0.5 * (ocean.detailSpectrum(kx, kz) + ocean.detailSpectrum(-kx, -kz)) * dk * dk) / 2);
      re[j * n + i] = a * gauss();
      im[j * n + i] = a * gauss();
    }
  // Inverse transform of the rows, then the columns (conj trick: FFT of the conjugate).
  const rr = new Float64Array(n);
  const ri = new Float64Array(n);
  for (let pass = 0; pass < 2; pass++)
    for (let a = 0; a < n; a++) {
      for (let b = 0; b < n; b++) {
        const i = pass === 0 ? a * n + b : b * n + a;
        rr[b] = re[i]!;
        ri[b] = -im[i]!;
      }
      fft(rr, ri);
      for (let b = 0; b < n; b++) {
        const i = pass === 0 ? a * n + b : b * n + a;
        re[i] = rr[b]!;
        im[i] = -ri[b]!;
      }
    }
  // The real part of a complex Gaussian field has the variance put in (half from each part).
  const out = new Float64Array(m * m);
  for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) out[j * m + i] = re[j * n + i]! * Math.SQRT2;
  return out;
}

const sums = { tank: bands.map(() => 0), sea: bands.map(() => 0), residual: bands.map(() => 0), swell: bands.map(() => 0), detail: bands.map(() => 0) };
let snapshots = 0;
let next = from;
while (solver.simTime < seconds) {
  if (stir > 0) {
    const a = 2.5 * solver.simTime;
    solver.hand =
      solver.simTime < stir
        ? { position: [domain[0] / 2 + 0.5 * Math.cos(a), scene.sea!.level - 0.05, domain[2] / 2 + 0.5 * Math.sin(a)], velocity: [-1.25 * Math.sin(a), 0, 1.25 * Math.cos(a)], radius: 0.16, strength: 0.35 }
        : { ...solver.hand, strength: 0 };
  }
  solver.advanceFrame(1 / 60);
  renderer.render({ getCurrentTexture: () => target }, camera, 1);
  if (solver.simTime < next) continue;
  next += every;
  const { heights } = await renderer.surfaceHeights();
  const t = solver.simTime;
  const ramp = Math.min(1, Math.max(0, t / ocean.ramp)) ** 2 * (3 - 2 * Math.min(1, Math.max(0, t / ocean.ramp)));
  const [ox, oz] = wrapOrigin(solver.seaOrigin);
  const tank = new Float64Array(m * m);
  const swell = new Float64Array(m * m);
  for (let j = 0; j < m; j++)
    for (let i = 0; i < m; i++) {
      tank[j * m + i] = heights[(i0 + j) * rx + i0 + i]!;
      const [x, z] = [x0 + i * voxel + ox, x0 + j * voxel + oz];
      let s = 0;
      for (const w of ocean.swell) s += w.amplitude * Math.cos(w.kx * x + w.kz * z - w.omega * t + w.phase);
      swell[j * m + i] = ramp * s;
    }
  const detail = detailDraw().map((v) => ramp * v);
  const add = (into: number[], p: number[]) => p.forEach((v, b) => (into[b] = into[b]! + v));
  add(sums.tank, bandPower(tank));
  add(sums.swell, bandPower(swell));
  add(sums.detail, bandPower(detail));
  add(sums.sea, bandPower(swell.map((v, i) => v + detail[i]!)));
  add(sums.residual, bandPower(tank.map((v, i) => v - swell[i]!)));
  if (args.lags) {
    // The tank against the swell a time tau earlier: where the correlation peaks.
    const row: string[] = [];
    for (let tau = -0.4; tau <= 0.401; tau += 0.1) {
      let [st, ss, tt] = [0, 0, 0];
      const tm = tank.reduce((s, v) => s + v, 0) / tank.length;
      for (let j = 0; j < m; j++)
        for (let i = 0; i < m; i++) {
          const [x, z] = [x0 + i * voxel + ox, x0 + j * voxel + oz];
          let s = 0;
          for (const w of ocean.swell) s += w.amplitude * Math.cos(w.kx * x + w.kz * z - w.omega * (t - tau) + w.phase);
          const d = tank[j * m + i]! - tm;
          st += s * d;
          ss += s * s;
          tt += d * d;
        }
      row.push(`${tau.toFixed(1)}:${(st / Math.sqrt(ss * tt)).toFixed(2)}`);
    }
    console.log(`t ${t.toFixed(2)} corr(tank, swell(t - tau)) ${row.join(" ")}`);
    // The best lag in strips across x (the waves run mostly along +x): growing along it, the
    // simulated waves are slower; the same everywhere, they start late.
    const strips: string[] = [];
    const sw = Math.floor(m / 6);
    for (let s0 = 0; s0 + sw <= m; s0 += sw) {
      let best = [0, -2];
      for (let tau = -0.3; tau <= 0.501; tau += 0.02) {
        let [st, ss, tt, tm, cnt] = [0, 0, 0, 0, 0];
        for (let j = 0; j < m; j++) for (let i = s0; i < s0 + sw; i++) { tm += tank[j * m + i]!; cnt++; }
        tm /= cnt;
        for (let j = 0; j < m; j++)
          for (let i = s0; i < s0 + sw; i++) {
            const [x, z] = [x0 + i * voxel + ox, x0 + j * voxel + oz];
            let s = 0;
            for (const w of ocean.swell) s += w.amplitude * Math.cos(w.kx * x + w.kz * z - w.omega * (t - tau) + w.phase);
            const d = tank[j * m + i]! - tm;
            st += s * d;
            ss += s * s;
            tt += d * d;
          }
        const c = st / Math.sqrt(ss * tt);
        if (c > best[1]!) best = [tau, c];
      }
      strips.push(`x${(x0 + (s0 + sw / 2) * voxel).toFixed(2)}:${best[0]!.toFixed(2)}s/${best[1]!.toFixed(2)}`);
    }
    console.log(`   strips (best lag / corr) ${strips.join(" ")}`);
  }
  snapshots++;
}

// Per snapshot, as a slope variance (the window's mean square normalizes it).
const norm = 1 / (snapshots * (n * m) ** 2 * (hann.reduce((s, v) => s + v * v, 0) / m) ** 2);
const fmt = (v: number) => (v * norm).toExponential(2).padStart(9);
const ratio = (a: number, b: number) => (b > 0 ? Math.log10(a / b) : NaN).toFixed(2).padStart(6);
console.log(`${snapshots} snapshots, t = ${from}..${seconds} s; slope variance per band (rad^2), and log10 tank / sea`);
console.log(`  wavelength      tank       sea     swell    detail  residual  log10`);
bands.forEach(([lo, hi], b) => {
  const band = `${(lo * 100).toFixed(1)}-${(hi * 100).toFixed(1)} cm`.padEnd(13);
  console.log(`  ${band} ${fmt(sums.tank[b]!)} ${fmt(sums.sea[b]!)} ${fmt(sums.swell[b]!)} ${fmt(sums.detail[b]!)} ${fmt(sums.residual[b]!)} ${ratio(sums.tank[b]!, sums.sea[b]!)}`);
});
