// Plan-view field plots on a non-uniform grid (one rectangle per cell, to physical scale) with a
// colour bar and a hover read-out, and the channel flow-split bar chart.
import type { Slice } from "./types.js";

// Viridis (perceptually uniform, readable under colour-vision deficiency), 9 anchors.
const VIRIDIS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"].map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
function colour(t: number): string {
  const x = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1), i = Math.min(Math.floor(x), VIRIDIS.length - 2), f = x - i;
  const a = VIRIDIS[i]!, b = VIRIDIS[i + 1]!;
  return `rgb(${a.map((v, k) => Math.round(v + f * (b[k]! - v))).join(",")})`;
}
const css = (n: string) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

/** Rounded tick values spanning [lo, hi]. */
function ticks(lo: number, hi: number, n = 5): number[] {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0)!;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) out.push(+v.toPrecision(12));
  return out;
}

function setup(cv: HTMLCanvasElement, h: number) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 400;
  cv.style.height = `${h}px`;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const ctx = cv.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w };
}

export function drawField(cv: HTMLCanvasElement, tip: HTMLElement, xf: Float64Array, yf: Float64Array, s: Slice): void {
  const nx = xf.length - 1, ny = yf.length - 1;
  // Crop to the cells that carry data (drops the air padding around port stubs).
  let i0 = nx, i1 = -1, j0 = ny, j1 = -1, lo = Infinity, hi = -Infinity;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = s.data[i + nx * j]!;
    if (Number.isNaN(v)) continue;
    i0 = Math.min(i0, i); i1 = Math.max(i1, i); j0 = Math.min(j0, j); j1 = Math.max(j1, j);
    lo = Math.min(lo, v); hi = Math.max(hi, v);
  }
  if (i1 < 0) return;
  const X0 = xf[i0]!, X1 = xf[i1 + 1]!, Y0 = yf[j0]!, Y1 = yf[j1 + 1]!;
  const bar = 46, pad = 4;
  const w0 = cv.clientWidth || 400, plotW = w0 - bar - 2 * pad;
  const sc = plotW / (X1 - X0), plotH = Math.max(60, Math.min(520, (Y1 - Y0) * sc));
  const { ctx } = setup(cv, plotH + 2 * pad + 16);
  const sx = (x: number) => pad + (x - X0) * sc, sy = (y: number) => pad + plotH - ((y - Y0) / (Y1 - Y0)) * plotH;
  ctx.fillStyle = css("--bg");
  ctx.fillRect(pad, pad, plotW, plotH);
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
    const v = s.data[i + nx * j]!;
    if (Number.isNaN(v)) continue;
    ctx.fillStyle = colour((v - lo) / (hi - lo || 1));
    const x = sx(xf[i]!), y = sy(yf[j + 1]!);
    ctx.fillRect(x, y, sx(xf[i + 1]!) - x + 0.5, sy(yf[j]!) - y + 0.5);
  }
  // Colour bar with ticks.
  const bx = pad + plotW + 8, bw = 10;
  for (let p = 0; p < plotH; p++) { ctx.fillStyle = colour(1 - p / plotH); ctx.fillRect(bx, pad + p, bw, 1.5); }
  ctx.fillStyle = css("--ink2"); ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle";
  const fmt = (v: number) => (hi - lo < 0.5 ? v.toFixed(3) : hi - lo < 5 ? v.toFixed(2) : v.toFixed(1));
  for (const t of ticks(lo, hi, 4)) ctx.fillText(fmt(t), bx + bw + 3, pad + plotH - ((t - lo) / (hi - lo || 1)) * plotH);
  ctx.textBaseline = "top"; ctx.fillStyle = css("--ink3");
  ctx.fillText(`${((X1 - X0) * 1e3).toFixed(1)} × ${((Y1 - Y0) * 1e3).toFixed(1)} mm · ${s.unit} · range ${fmt(lo)}–${fmt(hi)}`, pad, pad + plotH + 3);
  // Hover read-out.
  const bin = (f: Float64Array, v: number) => { let a = 0, b = f.length - 1; while (b - a > 1) { const m = (a + b) >> 1; if (f[m]! <= v) a = m; else b = m; } return a; };
  cv.onmousemove = (e) => {
    const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const x = X0 + (mx - pad) / sc, y = Y0 + ((pad + plotH - my) / plotH) * (Y1 - Y0);
    if (x < X0 || x > X1 || y < Y0 || y > Y1) { tip.style.display = "none"; return; }
    const v = s.data[bin(xf, x) + nx * bin(yf, y)]!;
    if (Number.isNaN(v)) { tip.style.display = "none"; return; }
    tip.textContent = `${fmt(v)} ${s.unit} at (${(x * 1e3).toFixed(1)}, ${(y * 1e3).toFixed(1)}) mm`;
    tip.style.display = "block";
    tip.style.left = `${Math.min(mx + 14, r.width - tip.offsetWidth)}px`; tip.style.top = `${my + 34}px`;
  };
  cv.onmouseleave = () => (tip.style.display = "none");
}

/** Per-channel flow relative to the mean: thin bars from 0, a reference line at 1. */
export function drawSplit(cv: HTMLCanvasElement, tip: HTMLElement, q: number[]): void {
  const H = 170, { ctx, w } = setup(cv, H);
  const L = 34, B = 22, T = 8, plotW = w - L - 8, plotH = H - B - T;
  const top = Math.max(1.2, ...q) * 1.05;
  const y = (v: number) => T + plotH - (v / top) * plotH;
  ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = css("--ink3"); ctx.strokeStyle = css("--line"); ctx.lineWidth = 1;
  ctx.textBaseline = "middle"; ctx.textAlign = "right";
  for (const t of ticks(0, top, 4)) { ctx.beginPath(); ctx.moveTo(L, y(t)); ctx.lineTo(w - 8, y(t)); ctx.stroke(); ctx.fillText(t.toFixed(1), L - 5, y(t)); }
  const slot = plotW / q.length, bw = Math.max(3, Math.min(28, slot * 0.6));
  ctx.fillStyle = css("--bar");
  q.forEach((v, i) => {
    const x = L + slot * (i + 0.5) - bw / 2, r = Math.min(4, bw / 2);
    ctx.beginPath(); ctx.roundRect(x, y(v), bw, y(0) - y(v), [r, r, 0, 0]); ctx.fill();
  });
  ctx.strokeStyle = css("--ink2"); ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(L, y(1)); ctx.lineTo(w - 8, y(1)); ctx.stroke(); ctx.setLineDash([]);
  ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillStyle = css("--ink3");
  const every = Math.ceil(q.length / 20);
  q.forEach((_, i) => { if (i % every === 0) ctx.fillText(String(i + 1), L + slot * (i + 0.5), T + plotH + 5); });
  cv.onmousemove = (e) => {
    const r = cv.getBoundingClientRect(), i = Math.floor((e.clientX - r.left - L) / slot);
    if (i < 0 || i >= q.length) { tip.style.display = "none"; return; }
    tip.textContent = `channel ${i + 1}: ${q[i]!.toFixed(3)} × mean`;
    tip.style.display = "block"; tip.style.left = `${Math.min(e.clientX - r.left + 12, r.width - tip.offsetWidth)}px`; tip.style.top = `${e.clientY - r.top + 30}px`;
  };
  cv.onmouseleave = () => (tip.style.display = "none");
}
