// Workpiece for 3-axis milling: a z-height field (one dexel per xy cell). Exact for a tool that only
// removes from above, which is all a 3-axis flat or ball end mill can do; it cannot hold undercuts.

export class HeightField {
  readonly top: Float32Array;
  constructor(
    readonly x0: number, readonly y0: number,
    /** Cell size, mm. */
    readonly h: number,
    readonly nx: number, readonly ny: number,
    readonly bottom: number, top: number,
  ) {
    this.top = new Float32Array(nx * ny).fill(top);
  }

  static block(min: [number, number, number], max: [number, number, number], h: number): HeightField {
    const nx = Math.round((max[0] - min[0]) / h), ny = Math.round((max[1] - min[1]) / h);
    return new HeightField(min[0], min[1], h, nx, ny, min[2], max[2]);
  }

  /** Top of material at (x, y); -Infinity outside the stock. */
  at(x: number, y: number): number {
    const i = Math.floor((x - this.x0) / this.h), j = Math.floor((y - this.y0) / this.h);
    if (i < 0 || j < 0 || i >= this.nx || j >= this.ny) return -Infinity;
    return this.top[j * this.nx + i]!;
  }

  volume(): number {
    let v = 0;
    for (let k = 0; k < this.top.length; k++) v += Math.max(0, this.top[k]! - this.bottom);
    return v * this.h * this.h;
  }

  /** Remove everything a flat end mill of radius R with its tip at (cx, cy, zb) occupies. Returns mm^3. */
  cutFlat(cx: number, cy: number, zb: number, R: number): number {
    return this.cut(cx, cy, zb, R, 0);
  }

  /** Remove everything a cutter of radius R and corner radius rc (0 flat, R ball) with its tip at (cx, cy, zb)
   *  occupies. Returns mm^3. */
  cut(cx: number, cy: number, zb: number, R: number, rc: number): number {
    const { h, nx, ny, x0, y0, top } = this;
    const i0 = Math.max(0, Math.floor((cx - R - x0) / h)), i1 = Math.min(nx - 1, Math.floor((cx + R - x0) / h));
    const j0 = Math.max(0, Math.floor((cy - R - y0) / h)), j1 = Math.min(ny - 1, Math.floor((cy + R - y0) / h));
    const R2 = R * R, Rf = R - rc;
    let removed = 0;
    for (let j = j0; j <= j1; j++) {
      const dy = y0 + (j + 0.5) * h - cy, dy2 = dy * dy;
      if (dy2 > R2) continue;
      for (let i = i0; i <= i1; i++) {
        const dx = x0 + (i + 0.5) * h - cx;
        if (dx * dx + dy2 > R2) continue;
        let z = zb;
        if (rc > 0) { const d = Math.sqrt(dx * dx + dy2) - Rf; if (d > 0) z += rc - Math.sqrt(Math.max(0, rc * rc - d * d)); }
        const zf = Math.max(z, this.bottom), k = j * nx + i, t = top[k]!;
        if (t > zf) { removed += t - zf; top[k] = zf; }
      }
    }
    return removed * h * h;
  }
}
