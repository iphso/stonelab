// Top-view dial for a toroidal cut-away: the ring is the machine seen from above,
// the dark slice is the removed wedge, the marker is where the viewer stands.
// Drag to turn the cut, wheel to widen/narrow it.

export interface CutDialOptions {
  onChange: (center: number, halfWidth: number) => void;
  minHalf?: number;
  maxHalf?: number;
}

export class CutDial {
  readonly el: HTMLDivElement;
  private center = 0;
  private half = 0.6;
  private o: CutDialOptions;

  constructor(o: CutDialOptions, size = 76) {
    this.o = o;
    this.el = document.createElement("div");
    this.el.style.cssText = `width:${size}px;height:${size}px;cursor:grab;touch-action:none;user-select:none`;
    this.el.title = "Drag to turn the cut-away; scroll to widen or narrow it";
    let dragging = false;
    const angle = (e: PointerEvent) => {
      const r = this.el.getBoundingClientRect();
      return Math.atan2(e.clientY - r.top - r.height / 2, e.clientX - r.left - r.width / 2);
    };
    this.el.addEventListener("pointerdown", (e) => {
      dragging = true;
      this.el.setPointerCapture(e.pointerId);
      this.o.onChange(angle(e), this.half);
    });
    this.el.addEventListener("pointermove", (e) => {
      if (dragging) this.o.onChange(angle(e), this.half);
    });
    this.el.addEventListener("pointerup", () => (dragging = false));
    this.el.addEventListener("wheel", (e) => {
      e.preventDefault();
      const h = Math.max(o.minHalf ?? 0.05, Math.min(o.maxHalf ?? 2.6, this.half * Math.exp(-e.deltaY * 0.002)));
      this.o.onChange(this.center, h);
    }, { passive: false });
  }

  /** World azimuths (rad): x = R cos(phi), z = R sin(phi); the dial looks down +Y. */
  set(center: number, halfWidth: number, viewerAzimuth: number, enabled = true): void {
    this.center = center;
    this.half = halfWidth;
    const s = 50, ro = 44, ri = 22;
    const pt = (r: number, a: number) => `${(s + r * Math.cos(a)).toFixed(2)} ${(s + r * Math.sin(a)).toFixed(2)}`;
    const a0 = center - halfWidth, a1 = center + halfWidth;
    const large = 2 * halfWidth > Math.PI ? 1 : 0;
    const wedge = enabled
      ? `<path d="M${pt(ri, a0)} L${pt(ro, a0)} A${ro} ${ro} 0 ${large} 1 ${pt(ro, a1)} L${pt(ri, a1)} A${ri} ${ri} 0 ${large} 0 ${pt(ri, a0)}Z" fill="#0b0d12" stroke="var(--eng-accent,#7fdcff)" stroke-width="1.5"/>`
      : "";
    const v = viewerAzimuth;
    const tri = `<path d="M${pt(ro + 3, v)} L${pt(ro + 9, v - 0.12)} L${pt(ro + 9, v + 0.12)}Z" fill="#fff"/>`;
    this.el.innerHTML = `<svg viewBox="-4 -4 108 108" width="100%" height="100%">`
      + `<circle cx="${s}" cy="${s}" r="${(ro + ri) / 2}" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="${ro - ri}"/>`
      + wedge + tri
      + `<circle cx="${s}" cy="${s}" r="2" fill="rgba(255,255,255,0.5)"/></svg>`;
  }
}
