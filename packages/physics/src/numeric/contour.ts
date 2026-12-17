/** Iso-lines of a scalar field on a rectilinear grid by marching squares, joined into polylines.
 * Field f is row-major with x fastest: f[j * nx + i] = f(x[i], y[j]). Saddle cells are resolved
 * with the cell-centre average. */

export type Polyline = [number, number][];

export function contourLines(x: ArrayLike<number>, y: ArrayLike<number>, f: ArrayLike<number>, level: number): Polyline[] {
  const nx = x.length, ny = y.length;
  const segs: [number, number, number, number][] = [];
  // Node values relative to the level; a node exactly on it is nudged up by a hair so every cell
  // sharing that node classifies it the same way (otherwise the line breaks at the node).
  const g = new Float64Array(nx * ny);
  let scale = 0;
  for (let k = 0; k < nx * ny; k++) scale = Math.max(scale, Math.abs(f[k] - level));
  for (let k = 0; k < nx * ny; k++) { const v = f[k] - level; g[k] = v === 0 ? 1e-12 * (scale || 1) : v; }
  const interp = (i0: number, j0: number, i1: number, j1: number): [number, number] => {
    const a = g[j0 * nx + i0], b = g[j1 * nx + i1];
    const t = a / (a - b);
    return [x[i0] + t * (x[i1] - x[i0]), y[j0] + t * (y[j1] - y[j0])];
  };
  for (let j = 0; j < ny - 1; j++)
    for (let i = 0; i < nx - 1; i++) {
      const v0 = g[j * nx + i], v1 = g[j * nx + i + 1], v2 = g[(j + 1) * nx + i + 1], v3 = g[(j + 1) * nx + i];
      const code = (v0 > 0 ? 1 : 0) | (v1 > 0 ? 2 : 0) | (v2 > 0 ? 4 : 0) | (v3 > 0 ? 8 : 0);
      if (code === 0 || code === 15) continue;
      // Edge points: e0 bottom (0-1), e1 right (1-2), e2 top (3-2), e3 left (0-3).
      const e = [
        () => interp(i, j, i + 1, j),
        () => interp(i + 1, j, i + 1, j + 1),
        () => interp(i, j + 1, i + 1, j + 1),
        () => interp(i, j, i, j + 1),
      ];
      // A level exactly on a grid node makes zero-length segments there; drop them so every
      // joint has exactly two segments.
      const add = (a: number, b: number) => { const p = e[a](), q = e[b](); if (p[0] !== q[0] || p[1] !== q[1]) segs.push([p[0], p[1], q[0], q[1]]); };
      const centre = (v0 + v1 + v2 + v3) / 4 > 0;
      switch (code) {
        case 1: case 14: add(3, 0); break;
        case 2: case 13: add(0, 1); break;
        case 3: case 12: add(3, 1); break;
        case 4: case 11: add(1, 2); break;
        case 6: case 9: add(0, 2); break;
        case 7: case 8: add(3, 2); break;
        case 5: if (centre) { add(3, 2); add(0, 1); } else { add(3, 0); add(1, 2); } break;
        case 10: if (centre) { add(3, 0); add(1, 2); } else { add(3, 2); add(0, 1); } break;
      }
    }
  // Join segments sharing endpoints.
  // Integer keys (1e-9 units): toFixed would print a tiny negative as "-0.000000000" and miss its match.
  const key = (a: number, b: number) => `${Math.round(a * 1e9) + 0},${Math.round(b * 1e9) + 0}`;
  const ends = new Map<string, number[]>();
  segs.forEach((s, k) => {
    for (const kk of [key(s[0], s[1]), key(s[2], s[3])]) { const l = ends.get(kk) ?? []; l.push(k); ends.set(kk, l); }
  });
  const used = new Uint8Array(segs.length);
  const lines: Polyline[] = [];
  for (let k0 = 0; k0 < segs.length; k0++) {
    if (used[k0]) continue;
    used[k0] = 1;
    const line: Polyline = [[segs[k0][0], segs[k0][1]], [segs[k0][2], segs[k0][3]]];
    for (const dir of [1, -1]) {
      for (;;) {
        const end = dir === 1 ? line[line.length - 1] : line[0];
        const cand = (ends.get(key(end[0], end[1])) ?? []).find((k) => !used[k]);
        if (cand === undefined) break;
        used[cand] = 1;
        const s = segs[cand];
        const p: [number, number] = key(s[0], s[1]) === key(end[0], end[1]) ? [s[2], s[3]] : [s[0], s[1]];
        if (dir === 1) line.push(p); else line.unshift(p);
      }
    }
    lines.push(line);
  }
  // The on-level nudge leaves loops ~1e-12 across around such nodes; drop them.
  const span = Math.max(Math.abs(x[nx - 1] - x[0]), Math.abs(y[ny - 1] - y[0]));
  return lines.filter((l) => {
    let len = 0;
    for (let k = 1; k < l.length; k++) len += Math.hypot(l[k][0] - l[k - 1][0], l[k][1] - l[k - 1][1]);
    return len > 1e-9 * span;
  });
}
