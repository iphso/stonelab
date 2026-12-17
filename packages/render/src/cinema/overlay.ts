// The film's 2D overlay: title cards, captions, callouts that follow points in 3D, corner marks and a
// legend, drawn into a Canvas 2D context in design units (1600 wide) over whatever renders the frame.
// Ported from a three.js cinema player, where it draws over three.js; here it only needs `project`, a
// world point -> normalised device coordinates, so it draws over WebGPU frames as well.
import { smooth, type Timeline, type Vec3 } from "./timeline.js";

export const DESIGN_W = 1600;
export const DESIGN_H = 900;

export const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
export const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
export const smoother = (x: number) => {
  x = clamp(x, 0, 1);
  return x * x * x * (x * (x * 6 - 15) + 10);
};
/** 0 -> 1 over `fin` seconds from t0, 1 -> 0 over `fout` seconds up to t1. */
export const window01 = (t: number, t0: number, t1: number, fin = 0.5, fout = 0.5) => Math.min(smooth((t - t0) / fin), 1 - smooth((t - (t1 - fout)) / fout));
export function mulberry32(a: number): () => number {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function hash01(i: number, k = 0): number {
  let x = Math.imul(i ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(k + 0x27d4eb2f, 0xc2b2ae35);
  x ^= x >>> 15;
  x = Math.imul(x, 0x2c1b3c6d);
  x ^= x >>> 12;
  x = Math.imul(x, 0x297a2d39);
  x ^= x >>> 15;
  return (x >>> 0) / 4294967296;
}

type G = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
/** A string, or a function of film time and the script's context. */
export type Text<C = unknown> = string | ((t: number, ctx: C) => string);
type PointLike = Vec3 | { x: number; y: number; z: number };

export interface Theme {
  font: string;
  mono: string;
  ink: string;
  ink2: string;
  ink3: string;
  panel: string;
  rule: string;
}
export const DEFAULT_THEME: Theme = {
  font: '-apple-system, "Segoe UI", system-ui, sans-serif',
  mono: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
  ink: "#e8e8ec",
  ink2: "#8a8a94",
  ink3: "#55555e",
  panel: "rgba(14,14,18,0.80)",
  rule: "rgba(255,255,255,0.09)",
};

export interface Status {
  color?: string;
  label?: string;
}

/** Timed items carry absolute film times t0 / t1 once resolved (see `resolveTimes`). */
export interface Callout<C = any> {
  at: PointLike | ((t: number, ctx: C) => PointLike | null);
  shot?: string;
  in?: number;
  out?: number;
  t0: number;
  t1: number;
  n: number;
  label: Text<C>;
  detail?: Text<C>;
  status?: string;
  statusLabel?: string;
  color?: string;
  side?: "left" | "right";
  dy?: number;
  style?: "compact";
  maxLines?: number;
  maxWidth?: number;
  offset?: number;
  column?: number;
  fadeIn?: number;
  fadeOut?: number;
}
export interface Caption<C = any> {
  t0: number;
  t1: number;
  kicker?: Text<C>;
  kickerColor?: string;
  title: Text<C>;
  line?: Text<C>;
  status?: string;
  color?: string;
}
export interface TitleCard {
  t0: number;
  t1: number;
  kicker?: string;
  kickerColor?: string;
  title: string;
  sub?: string;
  meta?: string;
}

export interface OverlaySpec<C = any> {
  titles: TitleCard[];
  captions: Caption<C>[];
  callouts: Callout<C>[];
  corner?: (t: number, ctx: C) => [string?, string?];
  legend?: { color: string; label: string }[] | ((t: number, ctx: C) => { color: string; label: string }[]);
  status?: Record<string, Status>;
  theme?: Partial<Theme>;
  /** Extra drawing in design units, after everything else. */
  overlay?: (g: G, t: number, ui: { ctx: C; W: number; H: number; compact: boolean; font: (w: number | string, s: number, mono?: boolean) => string; theme: Theme }) => void;
}

/** Absolute times for an item given relative to a shot (`shot`, `in`, `out`) or not at all. */
export function resolveTimes<T extends { shot?: string; in?: number; out?: number; t0?: number; t1?: number }>(timeline: Timeline, c: T): T & { t0: number; t1: number } {
  const base = c.shot ? timeline.at(c.shot) : 0;
  const t0 = c.t0 ?? base + (c.in ?? 0);
  const t1 = c.t1 ?? (c.out != null ? base + c.out : c.shot ? timeline.byId[c.shot]!.t1 : timeline.duration);
  return { ...c, t0, t1 };
}

function roundRect(g: G, x: number, y: number, w: number, h: number, r: number) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}
function wrap(g: G, text: string, maxW: number, maxLines: number): string[] {
  const words = String(text).split(/\s+/);
  const lines: string[] = [];
  let cur = "";
  for (const w of words) {
    const t = cur ? cur + " " + w : w;
    if (g.measureText(t).width <= maxW || !cur) cur = t;
    else {
      lines.push(cur);
      cur = w;
    }
  }
  if (cur) lines.push(cur);
  if (lines.length > maxLines) {
    const l = lines.slice(0, maxLines);
    let s = l[maxLines - 1]!;
    while (s.length > 1 && g.measureText(s + "…").width > maxW) s = s.slice(0, -1);
    l[maxLines - 1] = s.replace(/[\s,;:.–-]+$/, "") + "…";
    return l;
  }
  return lines;
}

interface Placed<C> {
  c: Callout<C>;
  a: number;
  x: number;
  y: number;
  col: string;
  sLabel?: string;
  label?: string;
  detail?: string | null;
  lines?: string[];
  w?: number;
  h?: number;
  side?: "left" | "right";
  bx?: number;
  by?: number;
  eff?: number;
}

export interface DrawOptions {
  /** Pixel size of the context. */
  width: number;
  height: number;
  /** Narrow layout: callouts collapse to numbered dots, captions grow. */
  compact: boolean;
  /** World point -> normalised device coordinates (x, y in -1..1, z in -1..1 when visible). */
  project: (p: Vec3) => Vec3;
}

export class Overlay<C = any> {
  readonly theme: Theme;
  /** Callouts drawn clearly in the last frame (for a list beside a compact player). */
  visibleCallouts: Callout<C>[] = [];

  constructor(
    readonly spec: OverlaySpec<C>,
    readonly timeline: Timeline,
    readonly ctx: C,
  ) {
    this.theme = { ...DEFAULT_THEME, ...(spec.theme ?? {}) };
  }

  txt(v: Text<C> | undefined, t: number): string | undefined {
    return typeof v === "function" ? v(t, this.ctx) : v;
  }

  captionAt(t: number): Caption<C> | null {
    let c: Caption<C> | null = null;
    for (const k of this.spec.captions) if (t >= k.t0 && t < k.t1) c = k;
    return c;
  }

  /** Clears the context and draws the overlay at film time t. */
  draw(g: G, t: number, o: DrawOptions): void {
    const W = o.width;
    const H = o.height;
    const U = W / DESIGN_W;
    const T = this.theme;
    const S = this.spec;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, W, H);
    g.setTransform(U, 0, 0, U, 0, 0); // design units: 1600 wide
    const DH = H / U;
    const compact = o.compact;
    const font = (w: number | string, s: number, mono?: boolean) => `${w} ${s}px ${mono ? T.mono : T.font}`;
    g.textBaseline = "alphabetic";
    // corner marks
    if (S.corner && !compact) {
      const cA = this.timeline.param("hud", t, 1);
      if (cA > 0.01) {
        g.globalAlpha = cA;
        g.font = font(500, compact ? 20 : 12.5, true);
        g.fillStyle = T.ink3;
        g.textAlign = "left";
        const [l, r] = S.corner(t, this.ctx);
        if (l) g.fillText(l.toUpperCase(), 40, 44);
        if (r && !compact) {
          g.textAlign = "right";
          g.fillText(r.toUpperCase(), DESIGN_W - 40, 44);
        }
        g.globalAlpha = 1;
      }
    }
    // title cards
    for (const c of S.titles) {
      const a = window01(t, c.t0, c.t1, 1.1, 0.9);
      if (a <= 0.003) continue;
      const y0 = DH * 0.4;
      const x0 = 96;
      const rise = (1 - smoother(clamp((t - c.t0) / 1.4, 0, 1))) * 14;
      g.globalAlpha = a;
      g.textAlign = "left";
      if (c.kicker) {
        g.font = font(500, compact ? 22 : 14, true);
        g.fillStyle = c.kickerColor || "#5b9dff";
        g.fillText(c.kicker.toUpperCase(), x0, y0 - 66 + rise);
      }
      g.font = font(600, compact ? 84 : 64);
      g.fillStyle = T.ink;
      g.fillText(c.title, x0, y0 + rise);
      if (c.sub) {
        g.font = font(400, compact ? 32 : 22);
        g.fillStyle = "rgba(232,232,236,0.72)";
        wrap(g, c.sub, compact ? 900 : 640, 3).forEach((l, i) => g.fillText(l, x0, y0 + 44 + rise + i * (compact ? 42 : 31)));
      }
      if (c.meta) {
        g.font = font(400, compact ? 32 : 22);
        const nl = c.sub ? wrap(g, c.sub, compact ? 900 : 640, 3).length : 0;
        g.font = font(500, compact ? 20 : 12.5, true);
        g.fillStyle = T.ink3;
        g.fillText(c.meta.toUpperCase(), x0, y0 + 44 + nl * (compact ? 42 : 31) + 22 + rise);
      }
      g.globalAlpha = 1;
    }
    this.drawCallouts(g, t, DH, compact, font, o.project);
    // captions (cross-fade)
    for (const c of S.captions) {
      const a = window01(t, c.t0, c.t1, 0.7, 0.6);
      if (a <= 0.003) continue;
      const x0 = 56;
      const rise = (1 - smoother(clamp((t - c.t0) / 0.9, 0, 1))) * 10;
      const s = compact ? 1.7 : 1;
      g.globalAlpha = a;
      g.textAlign = "left";
      g.font = font(400, 16.5 * s);
      const lines = compact ? [] : wrap(g, this.txt(c.line, t) || "", 760, 2);
      let y = DH - 52 - (lines.length - 1) * 23 + rise;
      // a soft dark scrim behind the caption for legibility on bright frames
      const grd = g.createLinearGradient(0, DH - 230, 0, DH);
      grd.addColorStop(0, "rgba(7,7,8,0)");
      grd.addColorStop(1, `rgba(7,7,8,${0.55 * a})`);
      g.globalAlpha = 1;
      g.fillStyle = grd;
      g.fillRect(0, DH - 230, DESIGN_W, 230);
      g.globalAlpha = a;
      if (lines.length) {
        g.fillStyle = "rgba(232,232,236,0.74)";
        lines.forEach((l, i) => g.fillText(l, x0, y + i * 23));
        y -= 34 * s;
      } else y += 4;
      g.font = font(600, 28 * s);
      g.fillStyle = T.ink;
      g.fillText(this.txt(c.title, t)!, x0, y);
      if (c.kicker && !compact) {
        g.font = font(500, 12 * s, true);
        const k = this.txt(c.kicker, t)!.toUpperCase();
        const ky = y - 36 * s;
        if (c.status) {
          const st = (S.status || {})[c.status] || {};
          const col = c.color || st.color || T.ink3;
          g.fillStyle = col;
          g.beginPath();
          g.arc(x0 + 4, ky - 4 * s, 4 * s, 0, 7);
          g.fill();
          g.fillStyle = col;
          g.fillText(k, x0 + 15 * s, ky);
        } else {
          g.fillStyle = c.kickerColor || T.ink2;
          g.fillText(k, x0, ky);
        }
      }
      g.globalAlpha = 1;
    }
    // legend
    const la = this.timeline.param("legend", t, 0);
    if (la > 0.01 && S.legend) {
      const items = typeof S.legend === "function" ? S.legend(t, this.ctx) : S.legend;
      g.globalAlpha = la;
      g.font = font(500, compact ? 20 : 13);
      g.textAlign = "left";
      const widths = items.map((it) => g.measureText(it.label).width + (compact ? 40 : 30));
      let x = DESIGN_W - 48 - widths.reduce((a, b) => a + b, 0);
      const y = DH - 54;
      items.forEach((it, i) => {
        g.fillStyle = it.color;
        roundRect(g, x, y - (compact ? 14 : 10), compact ? 16 : 11, compact ? 16 : 11, 3);
        g.fill();
        g.fillStyle = T.ink2;
        g.fillText(it.label, x + (compact ? 24 : 17), y);
        x += widths[i]!;
      });
      g.globalAlpha = 1;
    }
    if (S.overlay) {
      g.save();
      S.overlay(g, t, { ctx: this.ctx, W: DESIGN_W, H: DH, compact, font, theme: T });
      g.restore();
    }
  }

  private drawCallouts(g: G, t: number, DH: number, compact: boolean, font: (w: number | string, s: number, mono?: boolean) => string, project: (p: Vec3) => Vec3) {
    const T = this.theme;
    const st = this.spec.status || {};
    const items: Placed<C>[] = [];
    for (const c of this.spec.callouts) {
      const a = window01(t, c.t0, c.t1, c.fadeIn ?? 0.7, c.fadeOut ?? 0.5);
      if (a <= 0.003) continue;
      const p = typeof c.at === "function" ? c.at(t, this.ctx) : c.at;
      if (!p) continue;
      const q = p as { x?: number; y?: number; z?: number } & Partial<Vec3>;
      const v = project([q.x ?? q[0]!, q.y ?? q[1]!, q.z ?? q[2]!]);
      if (v[2] > 1 || v[2] < -1) continue;
      const x = ((v[0] + 1) / 2) * DESIGN_W;
      const y = ((1 - v[1]) / 2) * DH;
      const m = 24;
      const vis = smooth(Math.min(x - m, DESIGN_W - m - x, y - m, DH - m - y) / 40);
      if (vis <= 0) continue;
      const s = (c.status ? st[c.status] : undefined) || {};
      const col = c.color || s.color || T.ink2;
      items.push({ c, a: a * vis, x, y, col, sLabel: c.statusLabel ?? s.label });
    }
    this.visibleCallouts = items.filter((i) => i.a > 0.3).map((i) => i.c);
    if (!items.length) return;
    if (compact) {
      // numbered dots; a list beside the player carries the text
      g.textAlign = "center";
      for (const it of items) {
        g.globalAlpha = it.a;
        g.fillStyle = it.col;
        g.beginPath();
        g.arc(it.x, it.y, 40, 0, 7);
        g.fill();
        g.strokeStyle = "rgba(7,7,8,0.85)";
        g.lineWidth = 5;
        g.stroke();
        g.fillStyle = "#0c0c0e";
        g.font = font(700, 44, true);
        g.fillText(String(it.c.n), it.x, it.y + 15);
      }
      g.globalAlpha = 1;
      return;
    }
    // measure boxes
    const PADX = 12;
    const PADY = 9;
    for (const it of items) {
      const c = it.c;
      const mini = c.style === "compact";
      it.label = this.txt(c.label, t);
      it.detail = mini ? null : this.txt(c.detail, t);
      g.font = font(600, mini ? 14.5 : 16);
      const lw = g.measureText(it.label!).width;
      g.font = font(500, 11, true);
      const sw = it.sLabel && !mini ? g.measureText(it.sLabel.toUpperCase()).width : 0;
      g.font = font(400, 13.5);
      it.lines = it.detail ? wrap(g, it.detail, c.maxWidth ?? 285, c.maxLines ?? 2) : [];
      const dw = Math.max(0, ...it.lines.map((l) => g.measureText(l).width));
      it.w = Math.min(340, Math.max(lw + (mini ? 22 : 0), sw, dw) + 2 * PADX + 3);
      it.h = mini ? 32 : PADY * 2 + (sw ? 18 : 0) + 20 + it.lines.length * 18;
    }
    // sides and columns
    const top = 64;
    const bottom = DH - (this.captionAt(t) ? 178 : 40);
    const groups: Record<"left" | "right", Placed<C>[]> = { left: [], right: [] };
    for (const it of items) {
      it.side = it.c.side || (it.x > DESIGN_W * 0.5 ? "right" : "left");
      groups[it.side].push(it);
    }
    for (const [side, G] of Object.entries(groups) as ["left" | "right", Placed<C>[]][]) {
      if (!G.length) continue;
      const gap = 56;
      if (side === "right") {
        const col = Math.max(...G.map((i) => i.x + (i.c.offset ?? gap)));
        for (const i of G) i.bx = Math.min(DESIGN_W - 32 - i.w!, i.c.column ?? col);
      } else {
        const col = Math.min(...G.map((i) => i.x - (i.c.offset ?? gap)));
        for (const i of G) i.bx = Math.max(32, (i.c.column ?? col) - i.w!);
      }
      // vertical: desired centre at the anchor (+ dy), then resolve overlaps weighted by appearance
      G.forEach((i) => {
        i.by = i.y + (i.c.dy ?? 0) - i.h! / 2;
        i.eff = i.h! * smooth(i.a * 1.4);
      });
      G.sort((a, b) => a.by! - b.by!);
      for (let pass = 0; pass < 3; pass++) {
        for (let k = 0; k < G.length; k++) {
          const lo = k ? G[k - 1]!.by! + G[k - 1]!.eff! + 8 * smooth(G[k - 1]!.a * 1.4) : top;
          G[k]!.by = Math.max(G[k]!.by!, lo);
        }
        for (let k = G.length - 1; k >= 0; k--) {
          const hi = k < G.length - 1 ? G[k + 1]!.by! - 8 * smooth(G[k]!.a * 1.4) - G[k]!.eff! : bottom - G[k]!.h!;
          G[k]!.by = Math.min(G[k]!.by!, hi);
        }
        G.forEach((i) => {
          i.by = Math.max(top, i.by!);
        });
      }
    }
    // draw
    for (const it of items) {
      const c = it.c;
      const mini = c.style === "compact";
      const a = it.a;
      const right = it.side === "right";
      const lineA = smooth(a * 1.6);
      const boxA = smooth((a - 0.3) / 0.7);
      const slide = (1 - boxA) * 10 * (right ? -1 : 1);
      const bx = it.bx! + slide;
      const by = it.by!;
      const ex = right ? bx : bx + it.w!;
      const ey = by + Math.min(it.h! / 2, 22);
      // leader: anchor -> elbow -> box edge, drawn progressively
      const elbowX = ex + (right ? -18 : 18);
      const pts: [number, number][] = [[it.x, it.y], [elbowX, ey], [ex, ey]];
      const seg = [Math.hypot(pts[1]![0] - pts[0]![0], pts[1]![1] - pts[0]![1]), Math.abs(pts[2]![0] - pts[1]![0])];
      const total = seg[0]! + seg[1]!;
      let rem = total * lineA;
      g.globalAlpha = 0.75 * Math.min(1, a * 1.3);
      g.strokeStyle = it.col;
      g.lineWidth = 1.25;
      g.beginPath();
      g.moveTo(...pts[0]!);
      for (let k = 0; k < 2 && rem > 0; k++) {
        const u = Math.min(1, rem / Math.max(seg[k]!, 1e-6));
        g.lineTo(lerp(pts[k]![0], pts[k + 1]![0], u), lerp(pts[k]![1], pts[k + 1]![1], u));
        rem -= seg[k]!;
      }
      g.stroke();
      // anchor
      const pulse = 0.5 + 0.5 * Math.sin(t * 3.1 + c.n);
      g.globalAlpha = Math.min(1, a * 1.5) * (0.25 + 0.2 * pulse);
      g.fillStyle = it.col;
      g.beginPath();
      g.arc(it.x, it.y, 7 + 2.5 * pulse, 0, 7);
      g.fill();
      g.globalAlpha = Math.min(1, a * 1.5);
      g.beginPath();
      g.arc(it.x, it.y, 3.4, 0, 7);
      g.fill();
      g.strokeStyle = "rgba(7,7,8,0.9)";
      g.lineWidth = 1.2;
      g.stroke();
      if (boxA <= 0.01) continue;
      // box
      g.globalAlpha = boxA;
      roundRect(g, bx, by, it.w!, it.h!, 6);
      g.fillStyle = T.panel;
      g.fill();
      g.strokeStyle = T.rule;
      g.lineWidth = 1;
      g.stroke();
      g.save();
      roundRect(g, bx, by, it.w!, it.h!, 6);
      g.clip();
      g.fillStyle = it.col;
      g.fillRect(right ? bx : bx + it.w! - 3, by, 3, it.h!);
      g.restore();
      g.textAlign = "left";
      const tx = bx + PADX + (right ? 3 : 0);
      if (mini) {
        g.fillStyle = it.col;
        g.beginPath();
        g.arc(tx + 4, by + 16, 4, 0, 7);
        g.fill();
        g.font = font(600, 14.5);
        g.fillStyle = T.ink;
        g.fillText(it.label!, tx + 14, by + 21);
      } else {
        let y = by + PADY;
        if (it.sLabel) {
          g.font = font(500, 11, true);
          g.fillStyle = it.col;
          g.fillText(it.sLabel.toUpperCase(), tx, y + 10);
          y += 18;
        }
        g.font = font(600, 16);
        g.fillStyle = T.ink;
        g.fillText(it.label!, tx, y + 15);
        y += 20;
        g.font = font(400, 13.5);
        g.fillStyle = "#a2a2ac";
        it.lines!.forEach((l, k) => g.fillText(l, tx, y + 14 + k * 18));
      }
    }
    g.globalAlpha = 1;
  }
}
