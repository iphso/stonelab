// FieldCloseup: an engineer's wall cross-section. A GridField drawn over a zoomed (R, Z)
// box with NaN-aware bilinear interpolation (no nearest-cell blocks), the exact layer
// boundaries as crisp lines with labels, a marker + value at a point of interest, and a
// through-wall profile plot (value vs depth along a line) with the layers banded.
// Thin layers (1 cm at metres of radius) that a 3D view cannot resolve read here.

import { pointInRegion, type Region2D } from "./profile.js";
import { normalizedValue, sampleColormap, type FieldRange, type GridField } from "./field.js";
import { fmt } from "./units.js";

export interface CloseupLayer {
  id: string;
  label: string;
  region: Region2D;
}

export interface CloseupSpec {
  field: GridField;
  range: FieldRange;
  layers: CloseupLayer[];
  /** Model-space box to show (equal scale; widened to fit the panel's aspect). */
  box: { rmin: number; rmax: number; zmin: number; zmax: number };
  /** Marker, e.g. the peak. */
  marker?: { r: number; z: number; label: string };
  /** Profile line, model units; depth is measured from `from`. */
  profile?: { from: [number, number]; to: [number, number]; title: string };
  title?: string;
  /** Draw the field only inside this region (crisp edges on the exact boundary); pixels inside
   * it where the grid has no data take the nearest scored cell. */
  clip?: Region2D;
  /** Model length unit for axes (default "cm"). */
  lengthUnit?: string;
}

/** NaN-aware bilinear interpolation between cell centres. */
export function sampleGridBilinear(f: GridField, r: number, z: number): number {
  const g = f.grid;
  const fx = (r - g.r0) / g.h - 0.5, fz = (z - g.z0) / g.h - 0.5;
  const i0 = Math.floor(fx), j0 = Math.floor(fz);
  const tx = fx - i0, tz = fz - j0;
  let acc = 0, wsum = 0;
  for (let dj = 0; dj < 2; dj++) {
    for (let di = 0; di < 2; di++) {
      const i = i0 + di, j = j0 + dj;
      if (i < 0 || j < 0 || i >= g.nr || j >= g.nz) continue;
      const v = f.values[j * g.nr + i]!;
      if (!Number.isFinite(v)) continue;
      const w = (di ? tx : 1 - tx) * (dj ? tz : 1 - tz);
      acc += w * v;
      wsum += w;
    }
  }
  // inside the data if most of the weight is (keeps edges crisp instead of smearing outward)
  return wsum > 0.35 ? acc / wsum : NaN;
}

const CSS = `
.eng-closeup { position: relative; font: 11px/1.3 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--eng-fg, #e6e8ee); }
.eng-closeup canvas { display: block; width: 100%; height: 100%; }
`;
let styled = false;

export class FieldCloseup {
  readonly host: HTMLElement;
  private canvas: HTMLCanvasElement;
  private spec: CloseupSpec | null = null;

  constructor(host: HTMLElement) {
    if (!styled) {
      styled = true;
      const s = document.createElement("style");
      s.textContent = CSS;
      document.head.appendChild(s);
    }
    this.host = host;
    host.classList.add("eng-closeup");
    this.canvas = document.createElement("canvas");
    host.appendChild(this.canvas);
    new ResizeObserver(() => this.draw()).observe(host);
  }

  set(spec: CloseupSpec | null): void {
    this.spec = spec;
    this.draw();
  }

  private draw(): void {
    const spec = this.spec;
    const cw = this.host.clientWidth, ch = this.host.clientHeight;
    if (!spec || cw < 50 || ch < 50) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.canvas.width = Math.floor(cw * dpr);
    this.canvas.height = Math.floor(ch * dpr);
    const ctx = this.canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    const unit = spec.lengthUnit ?? "cm";
    // layout: map on the left (or top when tall), profile plot beside it
    const wide = cw / ch > 1.3;
    const pad = 8, titleH = spec.title ? 16 : 0;
    const barH = 24;
    const map = wide
      ? { x: pad, y: pad + titleH, w: Math.round((cw - 3 * pad) * 0.54), h: ch - 2 * pad - titleH - barH }
      : { x: pad, y: pad + titleH, w: cw - 2 * pad, h: Math.round((ch - 3 * pad - titleH) * 0.58) - barH };
    const plot = wide
      ? { x: map.x + map.w + pad, y: pad + titleH, w: cw - map.w - 3 * pad, h: ch - 2 * pad - titleH }
      : { x: pad, y: map.y + map.h + barH + pad, w: cw - 2 * pad, h: ch - map.h - barH - 3 * pad - titleH };
    if (spec.title) {
      ctx.fillStyle = "rgba(230,232,238,0.95)";
      ctx.font = "600 11.5px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(spec.title, pad, pad + 10);
    }

    // ---- map: equal-scale transform, box widened to the panel's aspect
    const b = spec.box;
    let bw = b.rmax - b.rmin, bh = b.zmax - b.zmin;
    const cr = (b.rmin + b.rmax) / 2, cz = (b.zmin + b.zmax) / 2;
    if (bw / bh < map.w / map.h) bw = (bh * map.w) / map.h;
    else bh = (bw * map.h) / map.w;
    const s = map.w / bw;
    const X = (r: number) => map.x + (r - (cr - bw / 2)) * s;
    const Y = (z: number) => map.y + ((cz + bh / 2) - z) * s;
    const lut: [number, number, number][] = [];
    for (let k = 0; k < 256; k++) lut.push(sampleColormap(spec.field.colormap, k / 255));
    const pw = Math.floor(map.w * dpr), ph = Math.floor(map.h * dpr);
    const img = ctx.createImageData(pw, ph);
    const g = spec.field.grid;
    const nearest = (r: number, z: number): number => {
      const ci = Math.floor((r - g.r0) / g.h), cj = Math.floor((z - g.z0) / g.h);
      let best = NaN, bd = Infinity;
      for (let dj = -4; dj <= 4; dj++) for (let di = -4; di <= 4; di++) {
        const i = ci + di, j = cj + dj;
        if (i < 0 || j < 0 || i >= g.nr || j >= g.nz) continue;
        const v = spec.field.values[j * g.nr + i]!;
        if (Number.isFinite(v) && di * di + dj * dj < bd) { bd = di * di + dj * dj; best = v; }
      }
      return best;
    };
    for (let py = 0; py < ph; py++) {
      const z = cz + bh / 2 - ((py + 0.5) / dpr) / s;
      // scanline even-odd intervals of the clip region at this height
      let xs: number[] | null = null;
      if (spec.clip) {
        xs = [];
        for (const loop of [spec.clip.outer, ...spec.clip.holes]) {
          for (let i = 0, n = loop.length / 2, j = n - 1; i < n; j = i++) {
            const az = loop[2 * j + 1]!, bz = loop[2 * i + 1]!;
            if ((az > z) !== (bz > z)) xs.push(loop[2 * j]! + ((z - az) * (loop[2 * i]! - loop[2 * j]!)) / (bz - az));
          }
        }
        xs.sort((a, b) => a - b);
      }
      for (let px = 0; px < pw; px++) {
        const r = cr - bw / 2 + ((px + 0.5) / dpr) / s;
        let v: number;
        if (xs) {
          let inside = false;
          for (const x of xs) { if (x > r) break; inside = !inside; }
          v = inside ? sampleGridBilinear(spec.field, r, z) : NaN;
          if (inside && !Number.isFinite(v)) v = nearest(r, z);
        } else v = sampleGridBilinear(spec.field, r, z);
        const o = 4 * (py * pw + px);
        if (!Number.isFinite(v)) {
          img.data[o] = 20; img.data[o + 1] = 22; img.data[o + 2] = 28; img.data[o + 3] = 255;
          continue;
        }
        const c = lut[Math.max(0, Math.min(255, Math.round(normalizedValue(spec.field, spec.range, v) * 255)))]!;
        img.data[o] = c[0] * 255; img.data[o + 1] = c[1] * 255; img.data[o + 2] = c[2] * 255; img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, Math.round(map.x * dpr), Math.round(map.y * dpr));
    ctx.save();
    ctx.beginPath();
    ctx.rect(map.x, map.y, map.w, map.h);
    ctx.clip();
    // layer boundaries
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 1;
    for (const L of spec.layers) {
      for (const loop of [L.region.outer, ...L.region.holes]) {
        ctx.beginPath();
        for (let i = 0; i < loop.length; i += 2) {
          const x = X(loop[i]!), y = Y(loop[i + 1]!);
          if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();
      }
    }
    // layer runs along the profile line (for labels and plot bands)
    const runs: { label: string; d0: number; d1: number }[] = [];
    const prof = spec.profile;
    let total = 0;
    const samples: { d: number; v: number }[] = [];
    if (prof) {
      const [r0, z0] = prof.from, [r1, z1] = prof.to;
      total = Math.hypot(r1 - r0, z1 - z0);
      const N = 400;
      let cur: string | null = null;
      for (let k = 0; k <= N; k++) {
        const t = k / N, r = r0 + (r1 - r0) * t, z = z0 + (z1 - z0) * t, d = t * total;
        samples.push({ d, v: sampleGridBilinear(spec.field, r, z) });
        const L = spec.layers.find((l) => pointInRegion(l.region, r, z));
        const lab = L?.label ?? null;
        if (lab !== cur) {
          if (runs.length) runs[runs.length - 1]!.d1 = d;
          if (lab) runs.push({ label: lab, d0: d, d1: d });
          cur = lab;
        } else if (runs.length && lab) runs[runs.length - 1]!.d1 = d;
      }
      // profile line on the map
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(127,220,255,0.9)";
      ctx.beginPath();
      ctx.moveTo(X(r0), Y(z0));
      ctx.lineTo(X(r1), Y(z1));
      ctx.stroke();
      ctx.setLineDash([]);
      // labels: at each run's centre, lifted toward the top of the map, vertical when narrow
      ctx.font = "600 10.5px ui-sans-serif, system-ui, sans-serif";
      for (const run of runs) {
        const t = (run.d0 + run.d1) / 2 / total;
        const r = r0 + (r1 - r0) * t;
        const x = X(r), y = map.y + 18;
        const wpx = (run.d1 - run.d0) * s;
        const tw = ctx.measureText(run.label).width;
        ctx.save();
        ctx.translate(x, y);
        if (tw + 6 > wpx) ctx.rotate(-Math.PI / 2);
        ctx.fillStyle = "rgba(0,0,0,0.55)";
        const bx = tw + 6 > wpx ? -tw - 2 : -tw / 2 - 3;
        ctx.fillRect(bx, -7, tw + 6, 14);
        ctx.fillStyle = "#fff";
        ctx.textBaseline = "middle";
        ctx.fillText(run.label, bx + 3, 0);
        ctx.restore();
      }
    }
    // marker
    const m = spec.marker;
    if (m) {
      const x = X(m.r), y = Y(m.z);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.moveTo(x - 11, y); ctx.lineTo(x - 3, y);
      ctx.moveTo(x + 3, y); ctx.lineTo(x + 11, y);
      ctx.stroke();
      ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
      const tw = ctx.measureText(m.label).width;
      const lx = Math.min(map.x + map.w - tw - 8, x + 12), ly = y + 22;
      ctx.fillStyle = "rgba(0,0,0,0.7)";
      ctx.fillRect(lx - 4, ly - 11, tw + 8, 16);
      ctx.fillStyle = "#fff";
      ctx.fillText(m.label, lx, ly + 1);
    }
    ctx.restore();
    ctx.strokeStyle = "rgba(255,255,255,0.15)";
    ctx.strokeRect(map.x + 0.5, map.y + 0.5, map.w - 1, map.h - 1);
    // colour bar under the map
    {
      const y = map.y + map.h + 6, x0 = map.x + 34, w = map.w - 68;
      for (let k = 0; k < w; k++) {
        const c = lut[Math.round((k / Math.max(1, w - 1)) * 255)]!;
        ctx.fillStyle = `rgb(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0})`;
        ctx.fillRect(x0 + k, y, 1, 8);
      }
      ctx.fillStyle = "rgba(200,205,215,1)";
      ctx.font = "10px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(fmt(spec.range.min, 4), map.x, y + 8);
      const hiTxt = `${fmt(spec.range.max, 4)} ${spec.field.unit}`;
      ctx.fillText(hiTxt, x0 + w + 4, y + 8);
    }
    // scale bar (1 cm or a round length near a fifth of the width)
    {
      const target = bw / 5, mag = 10 ** Math.floor(Math.log10(target));
      const len = [1, 2, 5, 10].map((q) => q * mag).filter((q) => q <= target).pop() ?? mag;
      const x0 = map.x + 10, y0 = map.y + map.h - 10;
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, y0); ctx.lineTo(x0 + len * s, y0);
      ctx.moveTo(x0, y0 - 4); ctx.lineTo(x0, y0 + 1);
      ctx.moveTo(x0 + len * s, y0 - 4); ctx.lineTo(x0 + len * s, y0 + 1);
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.font = "10px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(`${fmt(len, 2)} ${unit}`, x0 + len * s + 6, y0 + 3);
    }

    // ---- profile plot
    if (prof && samples.length) {
      const fin = samples.filter((p) => Number.isFinite(p.v));
      if (!fin.length) return;
      const dStart = fin[0]!.d, dEnd = fin[fin.length - 1]!.d;
      let vmin = Math.min(...fin.map((p) => p.v)), vmax = Math.max(...fin.map((p) => p.v));
      const padV = (vmax - vmin) * 0.08 || 1;
      vmin -= padV; vmax += padV;
      const L = { x: plot.x + 42, y: plot.y + 32, w: plot.w - 52, h: plot.h - 60 };
      const PX = (d: number) => L.x + ((d - dStart) / (dEnd - dStart || 1)) * L.w;
      const PY = (v: number) => L.y + L.h - ((v - vmin) / (vmax - vmin)) * L.h;
      ctx.fillStyle = "rgba(230,232,238,0.95)";
      ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(prof.title, plot.x, plot.y + 10);
      // layer bands
      runs.forEach((run, i) => {
        const a = Math.max(run.d0, dStart), z = Math.min(run.d1, dEnd);
        if (z - a < 0.15) return;
        ctx.fillStyle = i % 2 ? "rgba(255,255,255,0.035)" : "rgba(255,255,255,0.085)";
        ctx.fillRect(PX(a), L.y, PX(z) - PX(a), L.h);
        ctx.fillStyle = "rgba(200,205,215,0.9)";
        ctx.font = "10px ui-sans-serif, system-ui, sans-serif";
        const tw = ctx.measureText(run.label).width;
        const cx = (PX(a) + PX(z)) / 2;
        // labels above the plot box, staggered when bands are narrow
        const stag = tw > PX(z) - PX(a) + 4 && i % 2 ? 11 : 0;
        ctx.fillText(run.label, cx - tw / 2, L.y - 4 - stag);
      });
      // axes
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.lineWidth = 1;
      ctx.strokeRect(L.x + 0.5, L.y + 0.5, L.w, L.h);
      ctx.fillStyle = "rgba(160,166,178,1)";
      ctx.font = "10px ui-sans-serif, system-ui, sans-serif";
      const vStep = niceStep((vmax - vmin) / 4);
      for (let v = Math.ceil(vmin / vStep) * vStep; v <= vmax; v += vStep) {
        ctx.fillText(fmt(v, 4), plot.x + 2, PY(v) + 3);
        ctx.strokeStyle = "rgba(255,255,255,0.07)";
        ctx.beginPath(); ctx.moveTo(L.x, PY(v)); ctx.lineTo(L.x + L.w, PY(v)); ctx.stroke();
      }
      const dStep = niceStep((dEnd - dStart) / 5);
      for (let d = 0; d <= dEnd - dStart + 1e-9; d += dStep) ctx.fillText(fmt(d, 3), PX(dStart + d) - 4, L.y + L.h + 12);
      ctx.fillText(`depth from the plasma face, ${unit}  ·  ${spec.field.unit}`, L.x, L.y + L.h + 26);
      // curve, coloured by value
      ctx.lineWidth = 2;
      for (let k = 1; k < samples.length; k++) {
        const p = samples[k - 1]!, q = samples[k]!;
        if (!Number.isFinite(p.v) || !Number.isFinite(q.v)) continue;
        const c = sampleColormap(spec.field.colormap, normalizedValue(spec.field, spec.range, q.v));
        ctx.strokeStyle = `rgb(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0})`;
        ctx.beginPath(); ctx.moveTo(PX(p.d), PY(p.v)); ctx.lineTo(PX(q.d), PY(q.v)); ctx.stroke();
      }
      // peak along the profile
      const pk = fin.reduce((a, p) => (p.v > a.v ? p : a));
      ctx.fillStyle = "#fff";
      ctx.beginPath(); ctx.arc(PX(pk.d), PY(pk.v), 3, 0, 2 * Math.PI); ctx.fill();
      const lab = `max on this line ${fmt(pk.v, 4)} ${spec.field.unit}`;
      ctx.font = "600 10.5px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(lab, Math.min(PX(pk.d) + 8, L.x + L.w - ctx.measureText(lab).width - 2), PY(pk.v) + 14);
    }
  }
}

function niceStep(x: number): number {
  const mag = 10 ** Math.floor(Math.log10(x || 1));
  return [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= x) ?? x;
}
