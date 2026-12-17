// Lifted from Loom (src/tree/rng.ts): a replayable seeded RNG (range, gauss, int, fork) and Perlin/fBm/Worley in 3D.
// Deterministic randomness and noise for the showcase tree. Everything the generator draws
// comes from one seeded stream (or from position-hashed noise), so a seed is a specimen.

/** mulberry32: small, fast, good enough for geometry. */
export class Rng {
  private s: number;
  constructor(seed: number) { this.s = seed >>> 0 || 0x9e3779b9; }
  next(): number {
    let t = (this.s = (this.s + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  range(a: number, b: number): number { return a + (b - a) * this.next(); }
  /** Approximately normal (sum of three uniforms). */
  gauss(sigma = 1): number { return (this.next() + this.next() + this.next() - 1.5) * 2 * sigma; }
  int(n: number): number { return Math.floor(this.next() * n); }
  /** The stream's position, to replay it (a measuring pass that must not change what follows). */
  get state(): number { return this.s; }
  set state(v: number) { this.s = v >>> 0; }
  fork(salt: number): Rng { return new Rng(Math.imul((this.next() * 4294967296) >>> 0, 0x85ebca6b) ^ salt); }
}

function hash3(x: number, y: number, z: number, seed: number): number {
  let h = Math.imul(x, 0x8da6b343) ^ Math.imul(y, 0xd8163841) ^ Math.imul(z, 0xcb1ab31f) ^ seed;
  h = Math.imul(h ^ (h >>> 13), 0x5bd1e995);
  h ^= h >>> 15;
  return h >>> 0;
}

const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);

// 12 gradient directions (cube edge midpoints) for Perlin noise.
const GX = [1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const GY = [1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1];
const GZ = [0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1];
function grad(ix: number, iy: number, iz: number, x: number, y: number, z: number, seed: number): number {
  const g = hash3(ix, iy, iz, seed) % 12;
  return GX[g]! * x + GY[g]! * y + GZ[g]! * z;
}

/** Perlin gradient noise in roughly [-1, 1]. */
export function perlin3(x: number, y: number, z: number, seed = 0): number {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const u = fade(fx), v = fade(fy), w = fade(fz);
  const n000 = grad(ix, iy, iz, fx, fy, fz, seed), n100 = grad(ix + 1, iy, iz, fx - 1, fy, fz, seed);
  const n010 = grad(ix, iy + 1, iz, fx, fy - 1, fz, seed), n110 = grad(ix + 1, iy + 1, iz, fx - 1, fy - 1, fz, seed);
  const n001 = grad(ix, iy, iz + 1, fx, fy, fz - 1, seed), n101 = grad(ix + 1, iy, iz + 1, fx - 1, fy, fz - 1, seed);
  const n011 = grad(ix, iy + 1, iz + 1, fx, fy - 1, fz - 1, seed), n111 = grad(ix + 1, iy + 1, iz + 1, fx - 1, fy - 1, fz - 1, seed);
  const x00 = n000 + u * (n100 - n000), x10 = n010 + u * (n110 - n010);
  const x01 = n001 + u * (n101 - n001), x11 = n011 + u * (n111 - n011);
  const y0 = x00 + v * (x10 - x00), y1 = x01 + v * (x11 - x01);
  return y0 + w * (y1 - y0);
}

export function fbm3(x: number, y: number, z: number, octaves: number, seed = 0, lac = 2.03, gain = 0.5): number {
  let a = 1, s = 0, n = 0;
  for (let o = 0; o < octaves; o++) {
    s += a * perlin3(x, y, z, seed + o * 1013);
    n += a; a *= gain; x *= lac; y *= lac; z *= lac;
  }
  return s / n;
}

/** Worley noise: distances to the nearest and second nearest feature point (unit cells). */
/**
 * Worley noise: out[0], out[1] = distances to the nearest and second nearest feature point
 * (unit cells); out[2] = |z| share of the direction between those two points (1 when they
 * are stacked along z, i.e. the cell boundary between them is horizontal).
 */
export function worley3(x: number, y: number, z: number, seed: number, out: Float64Array): void {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  let d1 = 1e9, d2 = 1e9, ax = 0, ay = 0, az = 0, bx = 0, by = 0, bz = 0;
  for (let k = -1; k <= 1; k++) for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
    const cx = ix + i, cy = iy + j, cz = iz + k;
    const h = hash3(cx, cy, cz, seed);
    const px = cx + (h & 1023) / 1023, py = cy + ((h >>> 10) & 1023) / 1023, pz = cz + ((h >>> 20) & 1023) / 1023;
    const dx = px - x, dy = py - y, dz = pz - z;
    const d = dx * dx + dy * dy + dz * dz;
    if (d < d1) { d2 = d1; bx = ax; by = ay; bz = az; d1 = d; ax = px; ay = py; az = pz; }
    else if (d < d2) { d2 = d; bx = px; by = py; bz = pz; }
  }
  out[0] = Math.sqrt(d1); out[1] = Math.sqrt(d2);
  const ex = bx - ax, ey = by - ay, ez = bz - az;
  out[2] = Math.abs(ez) / (Math.sqrt(ex * ex + ey * ey + ez * ez) || 1);
}
