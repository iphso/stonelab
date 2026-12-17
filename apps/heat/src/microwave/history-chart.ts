import { niceTicks, type Sample } from "./model.js";

const SERIES: { key: "peak" | "mean" | "probe"; label: string; colour: string }[] = [
  { key: "peak", label: "peak", colour: "#f2a03d" },
  { key: "mean", label: "mean", colour: "#c9c7c0" },
  { key: "probe", label: "probe", colour: "#7cc7ff" },
];

/** Temperature over simulated time: peak, mean and probe, in °C. Time is shown in minutes or
 * hours, whichever reads better for the span. The magnetron's on periods are shaded when the
 * drive pulses. */
export class HistoryChart {
  constructor(private readonly canvas: HTMLCanvasElement) {}

  draw(samples: readonly Sample[], ambient: number): void {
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
    const font = `${11 * dpr}px ui-monospace, Menlo, monospace`;
    ctx.font = font;
    const muted = "rgba(168, 168, 180, 0.9)";
    const grid = "rgba(255, 255, 255, 0.07)";

    const pad = { left: 38 * dpr, right: 10 * dpr, top: 18 * dpr, bottom: 22 * dpr };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    if (samples.length < 2 || plotW <= 0 || plotH <= 0) {
      ctx.fillStyle = muted;
      ctx.fillText("collecting samples…", pad.left, pad.top + plotH / 2);
      return;
    }

    const t0 = samples[0]!.t;
    const t1 = Math.max(samples.at(-1)!.t, t0 + 1e-9);
    const hours = t1 - t0 >= 2 * 3600;
    const unit = hours ? 3600 : 60;
    let lo = Infinity;
    let hi = -Infinity;
    for (const s of samples) {
      for (const { key } of SERIES) {
        const v = s[key] + ambient;
        if (Number.isFinite(v)) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
    }
    if (!Number.isFinite(lo)) return;
    if (hi - lo < 1) {
      hi += 0.5;
      lo -= 0.5;
    }
    const x = (t: number) => pad.left + ((t - t0) / (t1 - t0)) * plotW;
    const y = (v: number) => pad.top + (1 - (v - lo) / (hi - lo)) * plotH;

    // magnetron on periods
    ctx.fillStyle = "rgba(242, 160, 61, 0.07)";
    const pulsed = samples.some((s) => s.power === 0);
    for (let i = 1; i < samples.length; i++) {
      if (pulsed && samples[i]!.power > 0) {
        ctx.fillRect(x(samples[i - 1]!.t), pad.top, x(samples[i]!.t) - x(samples[i - 1]!.t), plotH);
      }
    }

    ctx.strokeStyle = grid;
    ctx.fillStyle = muted;
    ctx.lineWidth = dpr;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of niceTicks(lo, hi, 4)) {
      ctx.beginPath();
      ctx.moveTo(pad.left, y(v));
      ctx.lineTo(pad.left + plotW, y(v));
      ctx.stroke();
      ctx.fillText(`${v}`, pad.left - 6 * dpr, y(v));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of niceTicks(t0 / unit, t1 / unit, 4)) {
      const px = x(v * unit);
      if (px < pad.left - 1 || px > pad.left + plotW + 1) continue;
      ctx.fillText(`${v}`, px, pad.top + plotH + 6 * dpr);
    }
    // the time unit sits under the °C label, left of the axis, clear of the tick labels
    ctx.textAlign = "left";
    ctx.fillText(hours ? "h" : "min", 4 * dpr, pad.top + plotH + 6 * dpr);
    ctx.textBaseline = "alphabetic";
    ctx.fillText("°C", 4 * dpr, pad.top - 6 * dpr);

    for (const { key, colour } of SERIES) {
      ctx.strokeStyle = colour;
      ctx.lineWidth = (key === "peak" ? 2 : 1.5) * dpr;
      ctx.beginPath();
      let pen = false;
      for (const s of samples) {
        const v = s[key] + ambient;
        if (!Number.isFinite(v)) {
          pen = false;
          continue;
        }
        if (pen) ctx.lineTo(x(s.t), y(v));
        else ctx.moveTo(x(s.t), y(v));
        pen = true;
      }
      ctx.stroke();
    }

    // legend, top right
    ctx.textAlign = "right";
    ctx.textBaseline = "alphabetic";
    let lx = pad.left + plotW;
    for (const { label, colour } of [...SERIES].reverse()) {
      ctx.fillStyle = muted;
      ctx.fillText(label, lx, pad.top - 6 * dpr);
      const w = ctx.measureText(label).width;
      ctx.fillStyle = colour;
      ctx.fillRect(lx - w - 14 * dpr, pad.top - 10 * dpr, 9 * dpr, 2 * dpr);
      lx -= w + 26 * dpr;
    }
  }
}
