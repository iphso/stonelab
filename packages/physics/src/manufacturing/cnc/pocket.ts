// Our own pocket-clearing programs (no CAM code involved), so one nominal pocket can be cut several ways.
// The pocket is x in [0, W], y in [0, H], z in [-depth, 0]; corners are left at the tool radius.
// All strategies use M3 (clockwise spindle) and end with the same full-depth finishing contour, so the
// pockets come out the same and only the roughing differs.

export interface Pocket { W: number; H: number; depth: number }
export interface Cutting {
  D: number; flutes: number; rpm: number;
  /** Target chip thickness (max undeformed), mm. */
  hex: number;
  /** Axial depth per level, mm (ignored by "adaptive", which goes full depth). */
  ap: number;
  /** Radial step, mm. */
  ae: number;
  /** Ramp angle for entries, degrees. */
  ramp: number;
}

export type Strategy = "zigzag" | "offset" | "adaptive";

const f3 = (x: number) => (Math.abs(x) < 5e-5 ? "0" : x.toFixed(4).replace(/\.?0+$/, ""));

/** Feed (mm/min) for a target max chip thickness at radial step ae (radial chip thinning). */
export function feedFor(c: Cutting, ae: number): number {
  const r = Math.min(1, ae / c.D);
  const thin = r >= 0.5 ? 1 : 2 * Math.sqrt(r * (1 - r));
  return (c.hex / thin) * c.flutes * c.rpm;
}

class Out {
  lines: string[] = [];
  x = 0; y = 0; z = 0;
  g(s: string) { this.lines.push(s); }
  rapid(x: number, y: number, z: number) { this.g(`G0 X${f3(x)} Y${f3(y)} Z${f3(z)}`); this.x = x; this.y = y; this.z = z; }
  line(x: number, y: number, z: number, F: number) { this.g(`G1 X${f3(x)} Y${f3(y)} Z${f3(z)} F${Math.round(F)}`); this.x = x; this.y = y; this.z = z; }
  /** Helical ramp from the current z down to z1 on a circle of radius r around (cx, cy), CCW. */
  helix(cx: number, cy: number, r: number, z1: number, angleDeg: number, F: number) {
    const drop = 2 * Math.PI * r * Math.tan((angleDeg * Math.PI) / 180);
    this.line(cx + r, cy, this.z, F);
    let z = this.z;
    while (z > z1 + 1e-9) {
      const zn = Math.max(z1, z - drop);
      this.g(`G3 X${f3(cx + r)} Y${f3(cy)} Z${f3(zn)} I${f3(-r)} J0 F${Math.round(F)}`);
      z = zn;
    }
    this.g(`G3 X${f3(cx + r)} Y${f3(cy)} I${f3(-r)} J0`); // flat floor turn
    this.z = z1; this.x = cx + r; this.y = cy;
  }
}

/** Rounded rectangle centred at (cx, cy), half sizes a, b, corner radius rc <= min(a, b); point at s in [0, 1), CCW from the middle of the right side. */
function rrect(cx: number, cy: number, a: number, b: number, rc: number, s: number): [number, number] {
  const sx = a - rc, sy = b - rc;
  const segs = [sy, (Math.PI / 2) * rc, 2 * sx, (Math.PI / 2) * rc, 2 * sy, (Math.PI / 2) * rc, 2 * sx, (Math.PI / 2) * rc, sy];
  const total = segs.reduce((p, q) => p + q, 0);
  let d = s * total;
  const arcAt = (ox: number, oy: number, a0: number, t: number): [number, number] => [cx + ox + rc * Math.cos(a0 + t / Math.max(rc, 1e-12)), cy + oy + rc * Math.sin(a0 + t / Math.max(rc, 1e-12))];
  if (d <= segs[0]!) return [cx + a, cy + d]; d -= segs[0]!;
  if (d <= segs[1]!) return arcAt(sx, sy, 0, d); d -= segs[1]!;
  if (d <= segs[2]!) return [cx + sx - d, cy + b]; d -= segs[2]!;
  if (d <= segs[3]!) return arcAt(-sx, sy, Math.PI / 2, d); d -= segs[3]!;
  if (d <= segs[4]!) return [cx - a, cy + sy - d]; d -= segs[4]!;
  if (d <= segs[5]!) return arcAt(-sx, -sy, Math.PI, d); d -= segs[5]!;
  if (d <= segs[6]!) return [cx - sx + d, cy - b]; d -= segs[6]!;
  if (d <= segs[7]!) return arcAt(sx, -sy, (3 * Math.PI) / 2, d); d -= segs[7]!;
  return [cx + a, cy - sy + Math.min(d, sy)];
}

function perimeter(a: number, b: number, rc: number) { return 4 * (a - rc) + 4 * (b - rc) + 2 * Math.PI * rc; }

/** Wall-finishing contour at the tool radius, CCW (climb with M3), at z. */
function finish(o: Out, p: Pocket, c: Cutting, z: number, F: number) {
  const R = c.D / 2, a = p.W / 2 - R, b = p.H / 2 - R, cx = p.W / 2, cy = p.H / 2;
  const n = Math.ceil(perimeter(a, b, 0) / 0.5);
  for (let k = 0; k <= n; k++) { const [x, y] = rrect(cx, cy, a, b, 0, k / n); o.line(x, y, z, F); }
}

export function pocketNc(strategy: Strategy, p: Pocket, c: Cutting): string {
  const o = new Out();
  const R = c.D / 2, cx = p.W / 2, cy = p.H / 2;
  const A = p.W / 2 - R, Bh = p.H / 2 - R; // centre-path half sizes at the walls
  const leave = 0.2; // radial stock left for the finishing contour
  o.g(`(${strategy} pocket ${p.W}x${p.H}x${p.depth}, D${c.D} ${c.flutes}fl, S${c.rpm})`);
  o.g("G21 G90 G17 G94");
  o.g(`T1 M6`);
  o.g(`S${c.rpm} M3`);
  o.rapid(cx, cy, 5);
  o.rapid(cx, cy, 1);
  o.g("(ROUGH)");
  const Fslot = feedFor(c, c.D), Fae = feedFor(c, c.ae), Fplunge = Fslot * 0.3;
  const a1 = A - leave, b1 = Bh - leave;
  if (strategy === "zigzag" || strategy === "offset") {
    const levels = Math.ceil(p.depth / c.ap - 1e-9);
    for (let l = 1; l <= levels; l++) {
      const z = -Math.min(p.depth, l * c.ap);
      if (strategy === "zigzag") {
        // Ramp down along the first row, then rows along x stepping by ae in y.
        const y0 = cy - b1, x0 = cx - a1, x1 = cx + a1;
        o.rapid(x0, y0, o.z > 0 ? 1 : o.z + 0.5);
        const rampLen = Math.min(x1 - x0, (o.z - z) / Math.tan((c.ramp * Math.PI) / 180));
        o.line(x0 + rampLen, y0, z, Fplunge);
        o.line(x0, y0, z, Fslot);
        let y = y0, dir = 1;
        o.line(x1, y, z, Fslot);
        while (y < cy + b1 - 1e-9) {
          y = Math.min(cy + b1, y + c.ae);
          o.line(o.x, y, z, Fslot);
          dir = -dir;
          o.line(dir > 0 ? x1 : x0, y, z, Fslot);
        }
        // Clean-up loop at the leave offset.
        const n = Math.ceil(perimeter(a1, b1, 0) / 0.5);
        for (let k = 0; k <= n; k++) { const [x, yy] = rrect(cx, cy, a1, b1, 0, k / n); o.line(x, yy, z, Fae); }
      } else {
        // Inside-out offsets: ramp into a slot along the long axis, then loops growing by ae.
        const core = Math.max(0, a1 - b1);
        o.rapid(cx - core, cy, o.z > 0 ? 1 : o.z + 0.5);
        const rampLen = Math.max(core * 2, 1e-3);
        o.line(cx + core, cy, z, Fplunge);
        o.line(cx - core, cy, z, Fslot);
        o.line(cx + core, cy, z, Fslot);
        for (let r = c.ae; ; r += c.ae) {
          const rr = Math.min(r, b1), a = core + rr;
          o.line(cx + a, cy, z, Fslot);
          const n = Math.ceil(perimeter(a, rr, rr) / 0.5);
          for (let k = 1; k <= n; k++) { const [x, y] = rrect(cx, cy, a, rr, rr, k / n); o.line(x, y, z, Fae); }
          if (rr >= b1 - 1e-9) break;
        }
        void rampLen;
        // Square the corners at the leave offset.
        const n = Math.ceil(perimeter(a1, b1, 0) / 0.5);
        for (let k = 0; k <= n; k++) { const [x, y] = rrect(cx, cy, a1, b1, 0, k / n); o.line(x, y, z, Fae); }
      }
      o.line(o.x, o.y, Math.min(o.z + 0.5, 1), Fslot);
    }
  } else {
    // Constant-engagement spiral at full depth: helical bore, then a rounded-rectangle spiral whose offset
    // grows by ae per turn, corner radius shrinking once the short side reaches the wall.
    const z = -p.depth;
    const rh = 0.3 * c.D;
    o.helix(cx, cy, rh, z, c.ramp, Fplunge);
    const core = Math.max(0, a1 - b1);
    let r = R * 0 + rh; // offset of the current turn beyond the core segment's half-width 0
    // Move along x to the start of the spiral.
    const steps = 360;
    let turn = 0;
    o.line(cx + core + r, cy, z, Fae);
    for (;;) {
      const r0 = r, r1 = r + c.ae;
      for (let k = 1; k <= steps; k++) {
        const t = k / steps, rt = r0 + (r1 - r0) * t;
        const bb = Math.min(rt, b1), aa = Math.min(core + rt, a1);
        const rc = Math.max(0, Math.min(bb, aa) - Math.max(0, rt - b1));
        const [x, y] = rrect(cx, cy, aa, bb, Math.min(rc, bb, aa), t);
        o.line(x, y, z, Fae);
      }
      r = r1; turn++;
      if ((r >= b1 + b1 && core + r >= a1) || turn > 200) break;
    }
    const n = Math.ceil(perimeter(a1, b1, 0) / 0.5);
    for (let k = 0; k <= n; k++) { const [x, y] = rrect(cx, cy, a1, b1, 0, k / n); o.line(x, y, z, Fae); }
  }
  // Finishing contour, full depth, light radial cut.
  o.g("(FINISH)");
  o.line(o.x, o.y, -p.depth, Fae);
  finish(o, p, c, -p.depth, feedFor(c, leave));
  o.rapid(o.x, o.y, 5);
  o.g("M5");
  o.g("M30");
  return o.lines.join("\n") + "\n";
}
