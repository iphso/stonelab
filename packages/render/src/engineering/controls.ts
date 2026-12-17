// Compact parameter controls that are not sliders: a scrubbable number (drag sideways
// to change, click to type) and a segmented choice. Both write through a callback, so
// the design object stays the single source of truth.

import { fmt } from "./units.js";

const CSS = `
.eng-scrub { display: inline-flex; align-items: baseline; gap: 3px; cursor: ew-resize; padding: 1px 6px; border-radius: 5px;
  background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08); font-variant-numeric: tabular-nums; user-select: none; }
.eng-scrub:hover { border-color: var(--eng-accent, #7fdcff); }
.eng-scrub .u { color: var(--eng-dim, #9aa0ad); font-size: 0.9em; }
.eng-scrub input { width: 56px; font: inherit; background: transparent; color: inherit; border: none; outline: none; text-align: right; padding: 0; }
.eng-seg { display: inline-flex; flex-wrap: wrap; max-width: 100%; border-radius: 6px; overflow: hidden; border: 1px solid rgba(255,255,255,0.1); }
.eng-seg button { font: inherit; font-size: 11px; color: var(--eng-dim, #9aa0ad); background: transparent; border: none; padding: 3px 8px; cursor: pointer; white-space: nowrap; flex: 1 0 auto; }
.eng-seg button + button { border-left: 1px solid rgba(255,255,255,0.08); }
.eng-seg button.on { color: #0b0d12; background: var(--eng-accent, #7fdcff); }
`;
let styled = false;
function style(): void {
  if (styled) return;
  styled = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

export interface ScrubOptions {
  min: number;
  max: number;
  step: number;
  unit?: string;
  /** Value change per CSS pixel of drag (default step). */
  perPixel?: number;
  digits?: number;
  onChange: (v: number) => void;
}

export class ScrubNumber {
  readonly el: HTMLSpanElement;
  private value = 0;
  private o: ScrubOptions;

  constructor(o: ScrubOptions) {
    style();
    this.o = o;
    this.el = document.createElement("span");
    this.el.className = "eng-scrub";
    let start: { x: number; v: number; moved: boolean } | null = null;
    this.el.addEventListener("pointerdown", (e) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      start = { x: e.clientX, v: this.value, moved: false };
      this.el.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    this.el.addEventListener("pointermove", (e) => {
      if (!start) return;
      const dx = e.clientX - start.x;
      if (Math.abs(dx) > 2) start.moved = true;
      if (start.moved) this.commit(start.v + dx * (o.perPixel ?? o.step));
    });
    this.el.addEventListener("pointerup", () => {
      if (start && !start.moved) this.typeIn();
      start = null;
    });
  }

  private commit(v: number): void {
    const o = this.o;
    v = Math.round(v / o.step) * o.step;
    v = Math.max(o.min, Math.min(o.max, +v.toFixed(6)));
    if (v !== this.value) o.onChange(v);
  }

  private typeIn(): void {
    const input = document.createElement("input");
    input.type = "number";
    input.value = String(this.value);
    this.el.innerHTML = "";
    this.el.appendChild(input);
    input.focus();
    input.select();
    const done = (ok: boolean) => {
      if (ok && Number.isFinite(Number(input.value))) this.commit(Number(input.value));
      this.set(this.value);
    };
    input.addEventListener("keydown", (k) => {
      if (k.key === "Enter") done(true);
      if (k.key === "Escape") done(false);
    });
    input.addEventListener("blur", () => done(true));
  }

  set(v: number): void {
    this.value = v;
    if (this.el.querySelector("input") && document.activeElement === this.el.querySelector("input")) return;
    const d = this.o.digits;
    this.el.innerHTML = `<span>${d !== undefined ? v.toFixed(d) : fmt(v, 3)}</span>${this.o.unit ? `<span class="u">${this.o.unit}</span>` : ""}`;
  }
}

export class SegmentedChoice<T extends string> {
  readonly el: HTMLDivElement;
  private value: T;

  constructor(options: readonly T[], value: T, onChange: (v: T) => void, labels: Partial<Record<T, string>> = {}) {
    style();
    this.el = document.createElement("div");
    this.el.className = "eng-seg";
    this.value = value;
    for (const opt of options) {
      const b = document.createElement("button");
      b.textContent = labels[opt] ?? opt;
      b.dataset.v = opt;
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        onChange(opt);
      });
      this.el.appendChild(b);
    }
    this.set(value);
  }

  set(v: T): void {
    this.value = v;
    this.el.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === this.value));
  }
}
