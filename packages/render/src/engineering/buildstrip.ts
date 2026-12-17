// A layer build drawn to scale along one line (a radial build, a wall cross-section),
// edited by dragging the interfaces between layers -- the design object stays the
// single source of truth; the strip only reports "layer X is now t thick".
//
// Drag an editable layer's far interface to change its thickness (layers beyond it
// shift). Double-click a layer to type an exact value. Hover reports the layer id.

import { fmt } from "./units.js";

export interface StripSegment {
  id: string;
  label: string;
  /** Short label used when the full one does not fit. */
  short?: string;
  thickness: number;
  color: string;
  editable?: boolean;
  min?: number;
  max?: number;
  step?: number;
  /** Drawn hatched (e.g. a gap, a void). */
  hatched?: boolean;
}

export interface BuildStripOptions {
  unit: string;
  /** Coordinate of the strip's start (axis tick labels count from it). */
  origin?: number;
  /** Increasing coordinate to the left instead of right. */
  reversed?: boolean;
  onChange?: (id: string, thickness: number) => void;
  onHover?: (id: string | null) => void;
  /** Called on drag start/end (e.g. to coalesce undo or show a "rebuilding" state). */
  onDrag?: (active: boolean) => void;
}

const CSS = `
.eng-strip { position: relative; user-select: none; font: 10.5px/1.2 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--eng-fg, #e6e8ee); }
.eng-strip svg { display: block; overflow: visible; }
.eng-strip .seg { cursor: default; }
.eng-strip .seg.ed { cursor: text; }
.eng-strip .ifc { cursor: ew-resize; }
.eng-strip .ifc:hover line.h, .eng-strip .ifc.on line.h { stroke: var(--eng-accent, #7fdcff); stroke-width: 2; }
.eng-strip input { position: absolute; width: 64px; font: inherit; background: #0d0f14; color: #fff; border: 1px solid var(--eng-accent, #7fdcff); border-radius: 4px; padding: 2px 4px; text-align: right; }
`;
let styled = false;

export class BuildStrip {
  readonly host: HTMLElement;
  private opts: BuildStripOptions;
  private segs: StripSegment[] = [];
  private highlight: string | null = null;
  private drag: { id: string; startX: number; start: number; scale: number } | null = null;
  private height: number;

  constructor(host: HTMLElement, opts: BuildStripOptions, height = 44) {
    if (!styled) {
      styled = true;
      const s = document.createElement("style");
      s.textContent = CSS;
      document.head.appendChild(s);
    }
    this.host = host;
    this.opts = opts;
    this.height = height;
    host.classList.add("eng-strip");
    window.addEventListener("pointermove", (e) => this.onMove(e));
    window.addEventListener("pointerup", () => {
      if (!this.drag) return;
      this.drag = null;
      this.opts.onDrag?.(false);
      this.render();
    });
    new ResizeObserver(() => this.render()).observe(host);
  }

  update(segs: StripSegment[], highlight: string | null = null): void {
    this.segs = segs;
    this.highlight = highlight;
    if (!this.host.querySelector("input")) this.render();
  }

  private total(): number {
    return this.segs.reduce((s, x) => s + x.thickness, 0);
  }

  private onMove(e: PointerEvent): void {
    if (!this.drag) return;
    const seg = this.segs.find((s) => s.id === this.drag!.id);
    if (!seg) return;
    const dx = (e.clientX - this.drag.startX) * (this.opts.reversed ? -1 : 1);
    let v = this.drag.start + dx / this.drag.scale;
    const step = seg.step ?? 0.1;
    v = Math.round(v / step) * step;
    v = Math.max(seg.min ?? 0, Math.min(seg.max ?? Infinity, v));
    if (Math.abs(v - seg.thickness) > 1e-9) this.opts.onChange?.(seg.id, +v.toFixed(6));
  }

  private render(): void {
    const W = Math.max(50, this.host.clientWidth);
    const H = this.height;
    const total = this.total() || 1;
    const scale = W / total;
    const barY = 14, barH = H - 30;
    let x = 0;
    const X = (u: number) => (this.opts.reversed ? W - u : u);
    const parts: string[] = [];
    parts.push(`<defs><pattern id="eng-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" stroke="rgba(255,255,255,0.18)" stroke-width="1.4"/></pattern></defs>`);
    const ifcs: string[] = [];
    for (const s of this.segs) {
      const w = s.thickness * scale;
      const x0 = Math.min(X(x), X(x + w));
      const hl = s.id === this.highlight;
      parts.push(`<g class="seg${s.editable ? " ed" : ""}" data-id="${s.id}">`
        + `<rect x="${x0}" y="${barY}" width="${Math.max(0, w)}" height="${barH}" fill="${s.color}" ${hl ? 'stroke="var(--eng-accent,#7fdcff)" stroke-width="2"' : 'stroke="rgba(0,0,0,0.55)" stroke-width="0.6"'}/>`
        + (s.hatched ? `<rect x="${x0}" y="${barY}" width="${Math.max(0, w)}" height="${barH}" fill="url(#eng-hatch)"/>` : "")
        + `<title>${s.label}: ${fmt(s.thickness, 3)} ${this.opts.unit}</title></g>`);
      // label: full, short, or none, by available width
      const full = `${s.label}`, short = s.short ?? s.label;
      const lw = (t: string) => t.length * 5.6 + 6;
      const text = w > lw(full) ? full : w > lw(short) ? short : "";
      if (text) parts.push(`<text x="${x0 + w / 2}" y="${barY + barH / 2 + 3.5}" text-anchor="middle" fill="rgba(255,255,255,0.92)" style="pointer-events:none;paint-order:stroke" stroke="rgba(0,0,0,0.45)" stroke-width="2.4">${text}</text>`);
      // thickness above the bar
      if (w > 26 || hl) parts.push(`<text x="${x0 + w / 2}" y="${barY - 4}" text-anchor="middle" fill="${hl ? "var(--eng-accent,#7fdcff)" : "var(--eng-dim,#9aa0ad)"}" style="pointer-events:none;font-variant-numeric:tabular-nums">${fmt(s.thickness, 3)}</text>`);
      x += w;
      if (s.editable) {
        const xi = X(x);
        const on = this.drag?.id === s.id;
        ifcs.push(`<g class="ifc${on ? " on" : ""}" data-ifc="${s.id}"><rect x="${xi - 6}" y="${barY - 4}" width="12" height="${barH + 8}" fill="transparent"/>`
          + `<line class="h" x1="${xi}" x2="${xi}" y1="${barY - 3}" y2="${barY + barH + 3}" stroke="rgba(255,255,255,0.75)" stroke-width="1.2"/></g>`);
      }
    }
    // axis ticks at the strip's ends
    const o = this.opts.origin;
    if (o !== undefined) {
      const a = o, b = o + total;
      parts.push(`<text x="${X(0)}" y="${H - 2}" text-anchor="${this.opts.reversed ? "end" : "start"}" fill="var(--eng-dim,#9aa0ad)">${fmt(a, 4)} ${this.opts.unit}</text>`);
      parts.push(`<text x="${X(W)}" y="${H - 2}" text-anchor="${this.opts.reversed ? "start" : "end"}" fill="var(--eng-dim,#9aa0ad)">${fmt(b, 4)} ${this.opts.unit}</text>`);
    }
    this.host.innerHTML = `<svg width="${W}" height="${H}">${parts.join("")}${ifcs.join("")}</svg>`;
    const svg = this.host.querySelector("svg")!;
    svg.querySelectorAll<SVGGElement>(".ifc").forEach((g) => {
      g.addEventListener("pointerdown", (e) => {
        const id = g.dataset.ifc!;
        const seg = this.segs.find((s) => s.id === id)!;
        this.drag = { id, startX: e.clientX, start: seg.thickness, scale };
        this.opts.onDrag?.(true);
        e.preventDefault();
        e.stopPropagation();
      });
    });
    svg.querySelectorAll<SVGGElement>(".seg").forEach((g) => {
      const id = g.dataset.id!;
      g.addEventListener("pointerenter", () => this.opts.onHover?.(id));
      g.addEventListener("pointerleave", () => this.opts.onHover?.(null));
      g.addEventListener("dblclick", (e) => this.edit(id, e));
    });
  }

  private edit(id: string, e: MouseEvent): void {
    const seg = this.segs.find((s) => s.id === id);
    if (!seg?.editable) return;
    const input = document.createElement("input");
    input.type = "number";
    input.step = String(seg.step ?? 0.1);
    input.value = String(seg.thickness);
    const r = this.host.getBoundingClientRect();
    input.style.left = `${Math.min(r.width - 70, Math.max(0, e.clientX - r.left - 32))}px`;
    input.style.top = `-6px`;
    this.host.appendChild(input);
    input.focus();
    input.select();
    const done = (commit: boolean) => {
      const v = Number(input.value);
      input.remove();
      if (commit && Number.isFinite(v)) this.opts.onChange?.(id, Math.max(seg.min ?? 0, Math.min(seg.max ?? Infinity, v)));
      this.render();
    };
    input.addEventListener("keydown", (k) => {
      if (k.key === "Enter") done(true);
      if (k.key === "Escape") done(false);
    });
    input.addEventListener("blur", () => done(true));
  }
}
