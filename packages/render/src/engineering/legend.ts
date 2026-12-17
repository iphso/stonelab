// Colour bar for a RegionField: gradient, ticks in the field's unit, provenance line,
// and markers for each region's value (so a reader sees where every layer sits).

import { colormapCss, fieldTicks, isGridField, normalizedValue, type FieldMeta, type FieldRange, type RegionField } from "./field.js";
import { fmt, superscript } from "./units.js";

const CSS = `
.eng-bar { font: 11px/1.35 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--eng-fg, #e6e8ee); }
.eng-bar .t { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }
.eng-bar .t b { font-weight: 600; font-size: 12px; }
.eng-bar .t span { color: var(--eng-dim, #9aa0ad); }
.eng-bar .g { position: relative; height: 10px; border-radius: 3px; box-shadow: inset 0 0 0 1px rgba(255,255,255,0.12); }
.eng-bar .m { position: absolute; top: -5px; width: 1px; height: 20px; background: rgba(255,255,255,0.85); }
.eng-bar .m.hl { background: var(--eng-accent, #7fdcff); width: 2px; top: -7px; height: 24px; }
.eng-bar .k { position: relative; height: 16px; margin-top: 3px; color: var(--eng-dim, #9aa0ad); font-variant-numeric: tabular-nums; }
.eng-bar .k span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.eng-bar .p { color: var(--eng-dim, #9aa0ad); font-size: 10.5px; margin-top: 2px; }
`;
let styled = false;

/** `field`: a RegionField (each region's value is marked on the bar) or any FieldMeta (a
 * GridField: `probe` marks the value under the cursor instead). */
export function renderColorbar(host: HTMLElement, field: FieldMeta, range: FieldRange, highlight: string | null = null, probe: number | null = null): void {
  if (!styled) {
    styled = true;
    const s = document.createElement("style");
    s.textContent = CSS;
    document.head.appendChild(s);
  }
  const pct = (v: number) => `${(100 * Math.max(0, Math.min(1, normalizedValue(field, range, v)))).toFixed(2)}%`;
  let tv = fieldTicks(field, range);
  if (tv.length > 6) tv = tv.filter((_, i) => (tv.length - 1 - i) % 2 === 0);
  const label = (v: number) => {
    if (field.scale !== "log") return fmt(v, 2);
    const e = Math.floor(Math.log10(v) + 1e-9);
    const m = v / 10 ** e;
    if (Math.abs(e) <= 2) return fmt(v, 1);
    return Math.abs(m - 1) < 1e-6 ? `10${superscript(e)}` : `${fmt(m, 1)}\u00d710${superscript(e)}`;
  };
  const ticks = tv.map((v) => `<span style="left:${pct(v)}">${label(v)}</span>`).join("");
  const regionValues = isGridField(field) ? [] : [...(field as RegionField).values];
  let marks = regionValues
    .filter(([, v]) => Number.isFinite(v.value) && (field.scale === "linear" || v.value > 0))
    .map(([id, v]) => `<div class="m${id === highlight ? " hl" : ""}" style="left:${pct(v.value)}" title="${id}: ${fmt(v.value, 4)} ${field.unit}"></div>`)
    .join("");
  if (probe !== null && Number.isFinite(probe) && (field.scale === "linear" || probe > 0)) marks += `<div class="m hl" style="left:${pct(probe)}"></div>`;
  host.className = "eng-bar";
  host.innerHTML = `<div class="t"><b>${field.label}</b><span>${field.unit}${field.scale === "log" ? " · log" : ""}</span></div>`
    + `<div class="g" style="background:${colormapCss(field.colormap)}">${marks}</div>`
    + `<div class="k">${ticks}</div>`
    + `<div class="p">${field.provenance}</div>`;
}
