import { heatingRamp, type Cell, type Slice } from "./model.js";

export interface SliceRange {
  /** temperatures (°C) at the bottom and top of the colour scale */
  low: number;
  high: number;
}

/** In-plane vectors to draw over the plane: (u, v) per slice pixel, along the plane's across and
 * up axes. Thinned to at least ~12 px apart and scaled to the largest in the plane. */
export interface Arrows {
  u: Float32Array;
  v: Float32Array;
  colour: string;
}

export interface Marker {
  cell: Cell;
  /** probe: a ring; peak: a cross; antenna: a diamond */
  kind: "probe" | "peak" | "antenna";
}

/** A cross-section of a scalar field (temperature, or rms |E|) on a 2D canvas: one square per
 * cell (in the plane's physical proportions), with markers on the cells they name when those lie
 * in the plane. Hover reports the cell under the pointer; click picks it. */
export class SliceView {
  private slice: Slice | null = null;
  private range: SliceRange = { low: 0, high: 1 };
  private markers: Marker[] = [];
  private active: Float32Array | null = null;
  private arrows: Arrows | null = null;
  /** (across, up) cell size in metres */
  private cellSize: [number, number] = [1, 1];
  private layout = { x0: 0, y0: 0, cw: 1, ch: 1 };

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly handlers: { pick(cell: Cell): void; hover(cell: Cell | null, value: number | null): void },
  ) {
    canvas.addEventListener("pointermove", (e) => {
      const hit = this.hit(e);
      handlers.hover(hit?.cell ?? null, hit?.value ?? null);
    });
    canvas.addEventListener("pointerleave", () => handlers.hover(null, null));
    canvas.addEventListener("click", (e) => {
      const hit = this.hit(e);
      if (hit) handlers.pick(hit.cell);
    });
  }

  /** `active`: the same plane of the pack's active mask; inactive cells (air around a load) draw
   * as neutral grey rather than as a temperature. */
  update(slice: Slice, range: SliceRange, cellSize: [number, number], markers: Marker[], active?: Float32Array, arrows?: Arrows | null): void {
    this.slice = slice;
    this.active = active ?? null;
    this.arrows = arrows ?? null;
    this.range = range;
    this.cellSize = cellSize;
    this.markers = markers;
    this.draw();
  }

  draw(): void {
    const { canvas } = this;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, width, height);
    const s = this.slice;
    if (!s) return;

    // fit the plane, keeping its physical aspect
    const planeW = s.cols * this.cellSize[0];
    const planeH = s.rows * this.cellSize[1];
    const scale = Math.min(width / planeW, height / planeH);
    const cw = this.cellSize[0] * scale;
    const ch = this.cellSize[1] * scale;
    const x0 = (width - s.cols * cw) / 2;
    const y0 = (height - s.rows * ch) / 2;
    this.layout = { x0, y0, cw, ch };

    const span = Math.max(this.range.high - this.range.low, 1e-9);
    for (let row = 0; row < s.rows; row++) {
      for (let col = 0; col < s.cols; col++) {
        const v = s.values[row * s.cols + col]!;
        if (this.active && !(this.active[row * s.cols + col]! > 0.5)) {
          ctx.fillStyle = "#1b1b24";
        } else if (!Number.isFinite(v)) {
          ctx.fillStyle = "#ff3b6b";
        } else {
          const [r, g, b] = heatingRamp((v - this.range.low) / span);
          ctx.fillStyle = `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
        }
        // overlap by a pixel so no seams show between cells
        ctx.fillRect(x0 + col * cw, y0 + row * ch, Math.ceil(cw) + 1, Math.ceil(ch) + 1);
      }
    }
    ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
    ctx.lineWidth = dpr;
    ctx.strokeRect(x0, y0, s.cols * cw, s.rows * ch);

    const centre = (c: Cell): [number, number] | null => {
      if (c[s.axis] !== s.index) return null;
      return [x0 + (c[s.across] + 0.5) * cw, y0 + (s.rows - 1 - c[s.up] + 0.5) * ch];
    };
    if (this.arrows) this.drawArrows(ctx, s, x0, y0, cw, ch, dpr);
    const size = Math.max(4 * dpr, Math.min(cw, ch) * 0.45);
    for (const marker of this.markers) {
      const at = centre(marker.cell);
      if (!at) continue;
      const [x, y] = at;
      ctx.beginPath();
      if (marker.kind === "peak") {
        ctx.strokeStyle = "rgba(20, 16, 30, 0.85)";
        ctx.lineWidth = 1.5 * dpr;
        ctx.moveTo(x - size * 0.7, y);
        ctx.lineTo(x + size * 0.7, y);
        ctx.moveTo(x, y - size * 0.7);
        ctx.lineTo(x, y + size * 0.7);
      } else if (marker.kind === "probe") {
        ctx.strokeStyle = "#7cc7ff";
        ctx.lineWidth = 2 * dpr;
        ctx.arc(x, y, size, 0, 2 * Math.PI);
      } else {
        ctx.strokeStyle = "#8ff0b4";
        ctx.lineWidth = 2 * dpr;
        ctx.moveTo(x, y - size);
        ctx.lineTo(x + size, y);
        ctx.lineTo(x, y + size);
        ctx.lineTo(x - size, y);
        ctx.closePath();
      }
      ctx.stroke();
    }
  }

  private drawArrows(ctx: CanvasRenderingContext2D, s: Slice, x0: number, y0: number, cw: number, ch: number, dpr: number): void {
    const { u, v, colour } = this.arrows!;
    const stride = Math.max(1, Math.ceil((12 * dpr) / Math.min(cw, ch)));
    let top = 0;
    for (let i = 0; i < u.length; i++) top = Math.max(top, Math.hypot(u[i]!, v[i]!));
    if (!(top > 0)) return;
    const reach = stride * Math.min(cw, ch) * 0.9;
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    ctx.lineWidth = 1.2 * dpr;
    for (let row = Math.floor(stride / 2); row < s.rows; row += stride) {
      for (let col = Math.floor(stride / 2); col < s.cols; col += stride) {
        const at = row * s.cols + col;
        const du = u[at]! / top;
        const dv = v[at]! / top;
        const length = Math.hypot(du, dv);
        if (length < 0.04) continue;
        const cx = x0 + (col + 0.5) * cw;
        const cy = y0 + (row + 0.5) * ch;
        // up is +v, and screen y runs down
        const tx = cx + (du * reach) / 2;
        const ty = cy - (dv * reach) / 2;
        const fx = cx - (du * reach) / 2;
        const fy = cy + (dv * reach) / 2;
        ctx.globalAlpha = 0.35 + 0.65 * Math.min(1, length);
        ctx.beginPath();
        ctx.moveTo(fx, fy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        const angle = Math.atan2(ty - fy, tx - fx);
        const head = Math.max(3 * dpr, reach * 0.22 * Math.min(1, length));
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.lineTo(tx - head * Math.cos(angle - 0.45), ty - head * Math.sin(angle - 0.45));
        ctx.lineTo(tx - head * Math.cos(angle + 0.45), ty - head * Math.sin(angle + 0.45));
        ctx.closePath();
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }

  private hit(e: PointerEvent | MouseEvent): { cell: Cell; value: number } | null {
    const s = this.slice;
    if (!s) return null;
    const rect = this.canvas.getBoundingClientRect();
    const dpr = this.canvas.width / Math.max(rect.width, 1);
    const px = (e.clientX - rect.left) * dpr;
    const py = (e.clientY - rect.top) * dpr;
    const col = Math.floor((px - this.layout.x0) / this.layout.cw);
    const row = Math.floor((py - this.layout.y0) / this.layout.ch);
    if (col < 0 || row < 0 || col >= s.cols || row >= s.rows) return null;
    return { cell: s.cell(col, row), value: s.values[row * s.cols + col]! };
  }
}
