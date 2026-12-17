// Hover / click inspection card for any picked region. The caller turns a pick into
// an InspectCard (title, material swatch, rows of engineering quantities); this module
// owns only presentation: a cursor-following tooltip and a pinned card.
//
// Styling is injected once (class prefix `eng-`); hosts restyle via CSS variables
// --eng-bg, --eng-fg, --eng-dim, --eng-line, --eng-accent.

export interface InspectRow {
  label: string;
  value: string;
  unit?: string;
  /** Small muted note after the value (e.g. "baseline geometry"). */
  note?: string;
  /** Visual emphasis for the row carrying the active field value. */
  emphasis?: boolean;
}

export interface InspectCard {
  title: string;
  subtitle?: string;
  /** CSS colour of the material swatch. */
  swatch?: string;
  rows: InspectRow[];
  footnote?: string;
  /** A warning line (e.g. stale reference data), shown in amber. */
  warning?: string;
}

const CSS = `
.eng-card { font: 12px/1.45 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--eng-fg, #e6e8ee);
  background: var(--eng-bg, rgba(14,16,22,0.88)); border: 1px solid var(--eng-line, rgba(255,255,255,0.09));
  border-radius: 10px; padding: 10px 12px; min-width: 230px; max-width: 300px; backdrop-filter: blur(10px);
  box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
.eng-card .eng-head { display: flex; align-items: center; gap: 8px; margin-bottom: 2px; }
.eng-card .eng-sw { width: 12px; height: 12px; border-radius: 3px; flex: none; box-shadow: inset 0 0 0 1px rgba(255,255,255,0.18); }
.eng-card .eng-title { font-weight: 600; font-size: 13px; letter-spacing: 0.01em; }
.eng-card .eng-sub { color: var(--eng-dim, #9aa0ad); font-size: 11px; margin-bottom: 6px; }
.eng-card table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
.eng-card td { padding: 2px 0; vertical-align: baseline; }
.eng-card td.l { color: var(--eng-dim, #9aa0ad); padding-right: 12px; white-space: nowrap; }
.eng-card td.v { text-align: right; white-space: nowrap; }
.eng-card td.v .u { color: var(--eng-dim, #9aa0ad); margin-left: 3px; }
.eng-card td.v .n { display: block; color: var(--eng-dim, #9aa0ad); font-size: 10px; }
.eng-card tr.em td.v { color: var(--eng-accent, #7fdcff); font-weight: 600; }
.eng-card .eng-foot { color: var(--eng-dim, #9aa0ad); font-size: 10.5px; margin-top: 6px; border-top: 1px solid var(--eng-line, rgba(255,255,255,0.08)); padding-top: 5px; }
.eng-card .eng-warn { color: #f0b45a; font-size: 10.5px; margin-top: 6px; }
.eng-tip { position: fixed; pointer-events: none; z-index: 30; transition: opacity 80ms; }
`;

let styled = false;
function injectStyle(): void {
  if (styled) return;
  styled = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

const esc = (t: string) => t.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export function renderCard(card: InspectCard): string {
  const rows = card.rows
    .map((r) => `<tr class="${r.emphasis ? "em" : ""}"><td class="l">${esc(r.label)}</td><td class="v">${esc(r.value)}${r.unit ? `<span class="u">${esc(r.unit)}</span>` : ""}${r.note ? `<span class="n">${esc(r.note)}</span>` : ""}</td></tr>`)
    .join("");
  return `<div class="eng-head">${card.swatch ? `<span class="eng-sw" style="background:${card.swatch}"></span>` : ""}<span class="eng-title">${esc(card.title)}</span></div>`
    + (card.subtitle ? `<div class="eng-sub">${esc(card.subtitle)}</div>` : "")
    + `<table>${rows}</table>`
    + (card.warning ? `<div class="eng-warn">${esc(card.warning)}</div>` : "")
    + (card.footnote ? `<div class="eng-foot">${esc(card.footnote)}</div>` : "");
}

export class Inspector {
  private tip: HTMLDivElement;
  private pinned: HTMLElement;

  /** `pinnedHost`: where the clicked (pinned) card lives; the tooltip floats on the body. */
  constructor(pinnedHost: HTMLElement) {
    injectStyle();
    this.tip = document.createElement("div");
    this.tip.className = "eng-card eng-tip";
    this.tip.style.opacity = "0";
    document.body.appendChild(this.tip);
    this.pinned = pinnedHost;
  }

  /** Tooltip at client (x, y), or hidden for null. */
  hover(card: InspectCard | null, x = 0, y = 0): void {
    if (!card) {
      this.tip.style.opacity = "0";
      return;
    }
    this.tip.innerHTML = renderCard(card);
    this.tip.style.opacity = "1";
    const r = this.tip.getBoundingClientRect();
    const px = x + 18 + r.width > window.innerWidth ? x - 18 - r.width : x + 18;
    const py = Math.min(window.innerHeight - r.height - 8, Math.max(8, y - 12));
    this.tip.style.left = `${px}px`;
    this.tip.style.top = `${py}px`;
  }

  pin(card: InspectCard | null): void {
    this.pinned.innerHTML = card ? `<div class="eng-card">${renderCard(card)}</div>` : "";
    this.pinned.style.display = card ? "" : "none";
  }
}
