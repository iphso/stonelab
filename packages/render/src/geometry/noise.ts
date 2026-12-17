// Lifted from Loom (src/rocks/noise.ts) into the shared geometry library; Loom can import it from here.
// Small deterministic noise for the rock generator: an integer hash, 3D gradient noise and fBm.
// Everything here runs in workers and in tests, so it is plain arithmetic with no tables.

/** 32-bit integer hash (lowbias32) of up to four integers. */
export function hash(a: number, b = 0, c = 0, d = 0): number {
  let h = (a | 0) ^ Math.imul(b | 0, 0x27d4eb2d) ^ Math.imul(c | 0, 0x165667b1) ^ Math.imul(d | 0, 0x9e3779b1);
  h ^= h >>> 16; h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15; h = Math.imul(h, 0x846ca68b);
  h ^= h >>> 16;
  return h >>> 0;
}
/** Hash to [0, 1). */
export const hash01 = (a: number, b = 0, c = 0, d = 0) => hash(a, b, c, d) / 4294967296;

/** A seeded stream of uniform numbers (mulberry32). */
export function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function grad(seed: number, i: number, j: number, k: number, x: number, y: number, z: number): number {
  const h = hash(i, j, k, seed);
  // 12 cube-edge gradients, as in improved Perlin noise
  switch (h % 12) {
    case 0: return x + y; case 1: return -x + y; case 2: return x - y; case 3: return -x - y;
    case 4: return x + z; case 5: return -x + z; case 6: return x - z; case 7: return -x - z;
    case 8: return y + z; case 9: return -y + z; case 10: return y - z; default: return -y - z;
  }
}
const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** 3D gradient noise, roughly in [-1, 1]. */
export function noise3(seed: number, x: number, y: number, z: number): number {
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
  const fx = x - i, fy = y - j, fz = z - k;
  const u = fade(fx), v = fade(fy), w = fade(fz);
  const a = lerp(grad(seed, i, j, k, fx, fy, fz), grad(seed, i + 1, j, k, fx - 1, fy, fz), u);
  const b = lerp(grad(seed, i, j + 1, k, fx, fy - 1, fz), grad(seed, i + 1, j + 1, k, fx - 1, fy - 1, fz), u);
  const c = lerp(grad(seed, i, j, k + 1, fx, fy, fz - 1), grad(seed, i + 1, j, k + 1, fx - 1, fy, fz - 1), u);
  const d = lerp(grad(seed, i, j + 1, k + 1, fx, fy - 1, fz - 1), grad(seed, i + 1, j + 1, k + 1, fx - 1, fy - 1, fz - 1), u);
  return lerp(lerp(a, b, v), lerp(c, d, v), w);
}

/** fBm of `oct` octaves, gain 0.5, lacunarity ~2 (rotated a little per octave). */
export function fbm3(seed: number, x: number, y: number, z: number, oct: number): number {
  let s = 0, a = 0.5, n = 0;
  for (let o = 0; o < oct; o++) {
    s += a * noise3(seed + o * 101, x, y, z);
    n += a;
    // rotate and scale: breaks the axis-aligned lattice between octaves
    const nx = 1.6 * x + 1.2 * z, nz = -1.2 * x + 1.6 * z, ny = 2.0 * y;
    x = nx + 0.37; y = ny + 0.71; z = nz + 0.13;
    a *= 0.5;
  }
  return s / n;
}

/** Ridged fBm in [0, 1]: sharp crests where the noise crosses zero. */
export function ridged3(seed: number, x: number, y: number, z: number, oct: number): number {
  let s = 0, a = 0.5, n = 0;
  for (let o = 0; o < oct; o++) {
    const r = 1 - Math.abs(noise3(seed + o * 131, x, y, z));
    s += a * r * r;
    n += a;
    const nx = 1.6 * x + 1.2 * z, nz = -1.2 * x + 1.6 * z, ny = 2.0 * y;
    x = nx + 0.19; y = ny + 0.53; z = nz + 0.89;
    a *= 0.5;
  }
  return s / n;
}

/** 2D Worley distances (F1, F2) and the nearest feature's hash, for column and plate lattices. */
export function worley2(seed: number, x: number, y: number, jitter: number, out: number[] = [0, 0, 0, 0, 0]): number[] {
  const ix = Math.floor(x), iy = Math.floor(y);
  let f1 = 1e9, f2 = 1e9, id = 0, cx = 0, cy = 0;
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    const gx = ix + dx, gy = iy + dy;
    const h = hash(gx, gy, seed);
    const px = gx + 0.5 + jitter * ((h & 0xffff) / 65536 - 0.5);
    const py = gy + 0.5 + jitter * ((h >>> 16) / 65536 - 0.5);
    const d = Math.hypot(px - x, py - y);
    if (d < f1) { f2 = f1; f1 = d; id = h; cx = px; cy = py; } else if (d < f2) f2 = d;
  }
  out[0] = f1; out[1] = f2; out[2] = id; out[3] = cx; out[4] = cy;
  return out;
}
