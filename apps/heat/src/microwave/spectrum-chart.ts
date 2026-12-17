import type { Spectrum } from "./live-em.js";
import { niceTicks } from "./model.js";

export interface SpectrumLine {
  frequency: number;
  label: string;
  /** who found it: a solver ("palace", "meep", "openems", "closed form") or "grid" for the
   * Yee grid's own resonances */
  source: string;
}

const COLOURS: Record<string, string> = {
  palace: "#f2a03d",
  meep: "#7cc7ff",
  openems: "#8ff0b4",
  "closed form": "#e8e8ec",
  grid: "rgba(232, 232, 236, 0.45)",
};

/** The live probe's spectrum in dB below its strongest line, with the resonances other solvers
 * found drawn as ticks along the top (one row per solver), the drive frequency as a line, and
 * the measured peaks labelled. */
export class SpectrumChart {
  constructor(private readonly canvas: HTMLCanvasElement) {}

  draw(spectrum: Spectrum | null, lines: SpectrumLine[], drive: number, fMin: number, fMax: number): void {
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
    ctx.font = `${10.5 * dpr}px ui-monospace, Menlo, monospace`;
    const muted = "rgba(168, 168, 180, 0.9)";
    const sources = [...new Set(lines.map((l) => l.source))];
    const rowH = 7 * dpr;
    const pad = { left: 34 * dpr, right: 8 * dpr, top: (8 + 7 * sources.length) * dpr, bottom: 20 * dpr };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    if (plotW <= 0 || plotH <= 0) return;
    const x = (f: number) => pad.left + ((f - fMin) / (fMax - fMin)) * plotW;
    const floorDb = -50;
    const y = (db: number) => pad.top + (Math.max(db, floorDb) / floorDb) * plotH;

    // axes
    ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
    ctx.fillStyle = muted;
    ctx.lineWidth = dpr;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const db of [0, -10, -20, -30, -40, -50]) {
      ctx.beginPath();
      ctx.moveTo(pad.left, y(db));
      ctx.lineTo(pad.left + plotW, y(db));
      ctx.stroke();
      ctx.fillText(`${db}`, pad.left - 5 * dpr, y(db));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const g of niceTicks(fMin / 1e9, fMax / 1e9, 5)) ctx.fillText(g.toFixed(1), x(g * 1e9), pad.top + plotH + 5 * dpr);
    ctx.textAlign = "left";
    ctx.fillText("GHz", 2 * dpr, pad.top + plotH + 5 * dpr);
    ctx.textBaseline = "alphabetic";
    ctx.fillText("dB", 2 * dpr, pad.top - 2 * dpr);

    // other solvers' resonances, a row of ticks each, faint guides down through the plot
    sources.forEach((source, row) => {
      ctx.strokeStyle = COLOURS[source] ?? muted;
      for (const line of lines.filter((l) => l.source === source)) {
        if (line.frequency < fMin || line.frequency > fMax) continue;
        const px = x(line.frequency);
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath();
        ctx.moveTo(px, 4 * dpr + row * rowH);
        ctx.lineTo(px, 4 * dpr + row * rowH + rowH - 2 * dpr);
        ctx.stroke();
        ctx.lineWidth = dpr;
        ctx.globalAlpha = 0.18;
        ctx.beginPath();
        ctx.moveTo(px, pad.top);
        ctx.lineTo(px, pad.top + plotH);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    });

    // the drive
    if (drive >= fMin && drive <= fMax) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.5)";
      ctx.setLineDash([3 * dpr, 3 * dpr]);
      ctx.beginPath();
      ctx.moveTo(x(drive), pad.top);
      ctx.lineTo(x(drive), pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (!spectrum) {
      ctx.fillStyle = muted;
      ctx.textAlign = "center";
      ctx.fillText("recording…", pad.left + plotW / 2, pad.top + plotH / 2);
      return;
    }
    let top = 0;
    for (const m of spectrum.magnitudes) top = Math.max(top, m);
    if (!(top > 0)) return;
    const db = (m: number) => 20 * Math.log10(Math.max(m, 1e-30) / top);
    ctx.beginPath();
    spectrum.frequencies.forEach((f, i) => {
      const px = x(f);
      const py = y(db(spectrum.magnitudes[i]!));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.lineTo(x(fMax), y(floorDb));
    ctx.lineTo(x(fMin), y(floorDb));
    ctx.closePath();
    ctx.fillStyle = "rgba(242, 160, 61, 0.12)";
    ctx.fill();
    ctx.beginPath();
    spectrum.frequencies.forEach((f, i) => {
      const px = x(f);
      const py = y(db(spectrum.magnitudes[i]!));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "#f2c27a";
    ctx.lineWidth = 1.5 * dpr;
    ctx.stroke();
    // the strongest few peaks, labelled
    ctx.fillStyle = "#e8e8ec";
    ctx.textAlign = "center";
    for (const p of spectrum.peaks.slice(0, 4)) {
      ctx.fillText((p.frequency / 1e9).toFixed(3), x(p.frequency), y(db(p.magnitude)) - 4 * dpr);
    }
  }
}
