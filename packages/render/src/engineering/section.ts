// 2D meridional section (R, Z) of an axisymmetric build, as SVG: the exact profile
// regions, coloured by material or by a field, with hover picking (exact point-in-region
// tests, not pixels), wheel zoom about the cursor, drag pan, double-click to reset, a
// probe marker and a metre scale bar. Thin layers that vanish in 3D are readable here.

import { pointInRegion, regionArea, type Region2D } from "./profile.js";
import { gridFieldImage, type FieldRange, type GridField } from "./field.js";
import { fmt } from "./units.js";

export interface SectionRegion {
  id: string;
  region: Region2D;
  fill: string;
  /** Not drawn (e.g. hidden layer). */
  hidden?: boolean;
}

export interface SectionOptions {
  /** Model units per metre (100 for cm). */
  unitsPerMetre: number;
  onHover?: (id: string | null, r: number, z: number, clientX: number, clientY: number) => void;
  onClick?: (id: string | null, r: number, z: number) => void;
}

const CSS = `
.eng-sec { position: relative; overflow: hidden; }
.eng-sec svg { display: block; width: 100%; height: 100%; cursor: crosshair; }
.eng-sec .lbl { font: 10px ui-sans-serif, system-ui, sans-serif; fill: var(--eng-dim, #9aa0ad); }
`;
let styled = false;

function loopPath(loop: Float64Array): string {
  let d = "";
  for (let i = 0; i < loop.length; i += 2) d += `${i ? "L" : "M"}${loop[i]!.toFixed(3)} ${(-loop[i + 1]!).toFixed(3)}`;
  return d + "Z";
}

export class SectionView {
  readonly host: HTMLElement;
  private o: SectionOptions;
  private regions: SectionRegion[] = [];
  private highlight: string | null = null;
  private probe: [number, number] | null = null;
  private view = { cx: 0, cz: 0, span: 1 };
  private home = { cx: 0, cz: 0, span: 1 };
  private svg: SVGSVGElement;
  private gRegions: SVGGElement;
  private gImage: SVGGElement;
  private gLines: SVGGElement;
  private gOver: SVGGElement;

  constructor(host: HTMLElement, o: SectionOptions) {
    if (!styled) {
      styled = true;
      const s = document.createElement("style");
      s.textContent = CSS;
      document.head.appendChild(s);
    }
    this.host = host;
    this.o = o;
    host.classList.add("eng-sec");
    const NS = "http://www.w3.org/2000/svg";
    this.svg = document.createElementNS(NS, "svg");
    this.gRegions = document.createElementNS(NS, "g");
    this.gOver = document.createElementNS(NS, "g");
    this.gImage = document.createElementNS(NS, "g");
    this.gLines = document.createElementNS(NS, "g");
    this.svg.append(this.gRegions, this.gImage, this.gLines, this.gOver);
    host.appendChild(this.svg);
    let drag: { x: number; y: number; cx: number; cz: number } | null = null;
    this.svg.addEventListener("wheel", (e) => {
      e.preventDefault();
      const [r, z] = this.toModel(e.clientX, e.clientY);
      const f = Math.exp(e.deltaY * 0.0015);
      const span = Math.max(1, Math.min(this.home.span * 1.5, this.view.span * f));
      const k = span / this.view.span;
      this.view = { cx: r + (this.view.cx - r) * k, cz: z + (this.view.cz - z) * k, span };
      this.layout();
    }, { passive: false });
    this.svg.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, cx: this.view.cx, cz: this.view.cz };
      this.svg.setPointerCapture(e.pointerId);
    });
    this.svg.addEventListener("pointermove", (e) => {
      if (drag && (e.buttons & 1)) {
        const s = this.scale();
        this.view.cx = drag.cx - (e.clientX - drag.x) / s;
        this.view.cz = drag.cz + (e.clientY - drag.y) / s;
        this.layout();
        return;
      }
      const [r, z] = this.toModel(e.clientX, e.clientY);
      this.o.onHover?.(this.hit(r, z), r, z, e.clientX, e.clientY);
    });
    this.svg.addEventListener("pointerup", (e) => {
      const moved = drag && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 3;
      drag = null;
      if (!moved) {
        const [r, z] = this.toModel(e.clientX, e.clientY);
        this.o.onClick?.(this.hit(r, z), r, z);
      }
    });
    this.svg.addEventListener("pointerleave", () => this.o.onHover?.(null, 0, 0, 0, 0));
    this.svg.addEventListener("dblclick", () => {
      this.view = { ...this.home };
      this.layout();
    });
    new ResizeObserver(() => this.layout()).observe(host);
  }

  /** Smallest-area region containing the point (inner layers win over enclosing boxes). */
  hit(r: number, z: number): string | null {
    let best: string | null = null, bestA = Infinity;
    for (const s of this.regions) {
      if (s.hidden || !pointInRegion(s.region, r, z)) continue;
      const a = regionArea(s.region);
      if (a < bestA) { bestA = a; best = s.id; }
    }
    return best;
  }

  /** Sets the regions; `frame` (model units) becomes the home view on first call or when asked. */
  setRegions(regions: SectionRegion[], frame?: { rmin: number; rmax: number; zmin: number; zmax: number }, resetView = false): void {
    this.regions = regions;
    if (frame && (resetView || this.home.span === 1)) {
      this.home = { cx: (frame.rmin + frame.rmax) / 2, cz: (frame.zmin + frame.zmax) / 2, span: Math.max(frame.rmax - frame.rmin, frame.zmax - frame.zmin) * 1.08 };
      this.view = { ...this.home };
    }
    const sorted = [...regions].sort((a, b) => regionArea(b.region) - regionArea(a.region));
    const d = (s: SectionRegion) => [s.region.outer, ...s.region.holes].map(loopPath).join("");
    this.gRegions.innerHTML = sorted.filter((s) => !s.hidden).map((s) =>
      `<path data-id="${s.id}" d="${d(s)}" fill="${s.fill}" fill-rule="evenodd"/>`).join("");
    this.gLines.innerHTML = sorted.filter((s) => !s.hidden).map((s) =>
      `<path d="${d(s)}" fill="none" stroke="rgba(0,0,0,0.6)" vector-effect="non-scaling-stroke" stroke-width="0.6"/>`).join("");
    this.paintOverlay();
  }

  /** Draws an (R, Z) grid field over the regions (no-data cells stay transparent), or
   * clears it. Grid units must match the regions' model units. */
  setGridField(field: GridField | null, range?: FieldRange): void {
    if (!field || !range) {
      this.gImage.innerHTML = "";
      return;
    }
    const g = field.grid;
    const c = document.createElement("canvas");
    c.width = g.nr;
    c.height = g.nz;
    c.getContext("2d")!.putImageData(gridFieldImage(field, range), 0, 0);
    this.gImage.innerHTML = `<image href="${c.toDataURL()}" x="${g.r0}" y="${-(g.z0 + g.nz * g.h)}" width="${g.nr * g.h}" height="${g.nz * g.h}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`;
  }

  setHighlight(id: string | null): void {
    this.highlight = id;
    this.paintOverlay();
  }

  setProbe(p: [number, number] | null): void {
    this.probe = p;
    this.paintOverlay();
  }

  /** Zoom the view onto a model-space box. */
  focus(frame: { rmin: number; rmax: number; zmin: number; zmax: number }): void {
    this.view = { cx: (frame.rmin + frame.rmax) / 2, cz: (frame.zmin + frame.zmax) / 2, span: Math.max(frame.rmax - frame.rmin, frame.zmax - frame.zmin) };
    this.layout();
  }

  private scale(): number {
    const w = this.host.clientWidth || 1, h = this.host.clientHeight || 1;
    return Math.min(w, h) / this.view.span;
  }

  private toModel(cx: number, cy: number): [number, number] {
    const rect = this.svg.getBoundingClientRect();
    const s = this.scale();
    return [this.view.cx + (cx - rect.left - rect.width / 2) / s, this.view.cz - (cy - rect.top - rect.height / 2) / s];
  }

  private layout(): void {
    const w = this.host.clientWidth || 1, h = this.host.clientHeight || 1;
    const s = this.scale();
    const vw = w / s, vh = h / s;
    this.svg.setAttribute("viewBox", `${this.view.cx - vw / 2} ${-this.view.cz - vh / 2} ${vw} ${vh}`);
    this.paintOverlay();
  }

  private paintOverlay(): void {
    const s = this.scale();
    const px = 1 / s;
    const parts: string[] = [];
    const hl = this.regions.find((r) => r.id === this.highlight && !r.hidden);
    if (hl) parts.push(`<path d="${[hl.region.outer, ...hl.region.holes].map(loopPath).join("")}" fill="none" fill-rule="evenodd" stroke="var(--eng-accent,#7fdcff)" stroke-width="${2 * px}"/>`);
    if (this.probe) {
      const [r, z] = this.probe;
      parts.push(`<circle cx="${r}" cy="${-z}" r="${4 * px}" fill="none" stroke="#fff" stroke-width="${1.5 * px}"/><circle cx="${r}" cy="${-z}" r="${1.2 * px}" fill="#fff"/>`);
    }
    // scale bar: a round length near 1/5 of the view
    const w = (this.host.clientWidth || 1) / s, h = (this.host.clientHeight || 1) / s;
    const target = w / 5;
    const mag = 10 ** Math.floor(Math.log10(target));
    const len = [1, 2, 5, 10].map((m) => m * mag).filter((l) => l <= target).pop() ?? mag;
    const x0 = this.view.cx - w / 2 + 12 * px, y0 = -this.view.cz + h / 2 - 12 * px;
    const m = len / this.o.unitsPerMetre;
    const label = m >= 1 ? `${fmt(m, 2)} m` : m >= 0.01 ? `${fmt(m * 100, 2)} cm` : `${fmt(m * 1000, 2)} mm`;
    parts.push(`<line x1="${x0}" x2="${x0 + len}" y1="${y0}" y2="${y0}" stroke="#fff" stroke-width="${1.5 * px}"/>`
      + `<line x1="${x0}" x2="${x0}" y1="${y0 - 4 * px}" y2="${y0 + 1 * px}" stroke="#fff" stroke-width="${1.5 * px}"/>`
      + `<line x1="${x0 + len}" x2="${x0 + len}" y1="${y0 - 4 * px}" y2="${y0 + 1 * px}" stroke="#fff" stroke-width="${1.5 * px}"/>`
      + `<text class="lbl" x="${x0 + len + 6 * px}" y="${y0 + 3 * px}" style="font-size:${10 * px}px">${label}</text>`);
    this.gOver.innerHTML = parts.join("");
  }
}
