import { niceTicks } from "../microwave/model.js";

function prepare(canvas: HTMLCanvasElement) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, width, height);
    ctx.font = `${10.5 * dpr}px ui-monospace, Menlo, monospace`;
  }
  return { ctx, dpr, width, height };
}

const MUTED = "rgba(168, 168, 180, 0.9)";
const GRID = "rgba(255, 255, 255, 0.07)";

/** E along the beam's axis: the instantaneous field (a line) inside its envelope (sqrt 2 x rms,
 * shaded), with the slab, the sheet and the probes marked. In front of the slab the envelope
 * ripples (incident + reflected: a standing wave); behind it, it is flat (transmitted only). */
export function drawTrace(
  canvas: HTMLCanvasElement,
  instant: ArrayLike<number>,
  rms: ArrayLike<number>,
  marks: { slab: [number, number]; source: number; probes: number[] },
): void {
  const { ctx, dpr, width, height } = prepare(canvas);
  if (!ctx) return;
  const n = instant.length;
  const pad = { left: 8 * dpr, right: 8 * dpr, top: 10 * dpr, bottom: 20 * dpr };
  const w = width - pad.left - pad.right;
  const h = height - pad.top - pad.bottom;
  let scale = 0;
  for (let k = 0; k < n; k++) scale = Math.max(scale, Math.SQRT2 * rms[k]!, Math.abs(instant[k]!));
  scale = scale > 0 ? scale * 1.1 : 1;
  const x = (k: number) => pad.left + ((k + 0.5) / n) * w;
  const y = (v: number) => pad.top + h / 2 - (v / scale) * (h / 2);

  ctx.fillStyle = "rgba(201, 140, 90, 0.16)";
  ctx.fillRect(x(marks.slab[0] - 0.5), pad.top, x(marks.slab[1] - 0.5) - x(marks.slab[0] - 0.5), h);
  ctx.strokeStyle = GRID;
  ctx.lineWidth = dpr;
  ctx.beginPath();
  ctx.moveTo(pad.left, y(0));
  ctx.lineTo(pad.left + w, y(0));
  ctx.stroke();

  // envelope
  ctx.beginPath();
  for (let k = 0; k < n; k++) ctx.lineTo(x(k), y(Math.SQRT2 * rms[k]!));
  for (let k = n - 1; k >= 0; k--) ctx.lineTo(x(k), y(-Math.SQRT2 * rms[k]!));
  ctx.closePath();
  ctx.fillStyle = "rgba(124, 199, 255, 0.14)";
  ctx.fill();
  // the field now
  ctx.beginPath();
  for (let k = 0; k < n; k++) ctx.lineTo(x(k), y(instant[k]!));
  ctx.strokeStyle = "#7cc7ff";
  ctx.lineWidth = 1.5 * dpr;
  ctx.stroke();

  ctx.fillStyle = MUTED;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const tick = (k: number, label: string) => {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
    ctx.beginPath();
    ctx.moveTo(x(k), pad.top + h);
    ctx.lineTo(x(k), pad.top + h + 4 * dpr);
    ctx.stroke();
    ctx.fillText(label, x(k), pad.top + h + 6 * dpr);
  };
  tick(marks.source, "sheet");
  marks.probes.forEach((k) => tick(k, "probe"));
  ctx.fillText("slab", (x(marks.slab[0]) + x(marks.slab[1])) / 2, pad.top + h + 6 * dpr);
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText(`z, 0-${n} mm`, pad.left + w, 0);
}

export interface Response {
  frequencies: Float64Array;
  t: Float64Array;
  r: Float64Array;
  /** where the incident pulse carried enough to measure */
  valid: Uint8Array;
}

/** |T| and |R| over frequency: the Airy closed form as lines, the live solver's measurement as
 * dots, the drive frequency dashed. */
export function drawResponse(
  canvas: HTMLCanvasElement,
  airy: (f: number) => { t: number; r: number },
  measured: Response | null,
  fMin: number,
  fMax: number,
  drive: number,
): void {
  const { ctx, dpr, width, height } = prepare(canvas);
  if (!ctx) return;
  const pad = { left: 30 * dpr, right: 8 * dpr, top: 14 * dpr, bottom: 20 * dpr };
  const w = width - pad.left - pad.right;
  const h = height - pad.top - pad.bottom;
  const x = (f: number) => pad.left + ((f - fMin) / (fMax - fMin)) * w;
  const y = (v: number) => pad.top + (1 - Math.min(Math.max(v, 0), 1.05) / 1.05) * h;
  ctx.strokeStyle = GRID;
  ctx.fillStyle = MUTED;
  ctx.lineWidth = dpr;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath();
    ctx.moveTo(pad.left, y(v));
    ctx.lineTo(pad.left + w, y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(2), pad.left - 4 * dpr, y(v));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const g of niceTicks(fMin / 1e9, fMax / 1e9, 5)) ctx.fillText(`${g}`, x(g * 1e9), pad.top + h + 5 * dpr);
  ctx.textAlign = "left";
  ctx.fillText("GHz", 2 * dpr, pad.top + h + 5 * dpr);

  const colours = { t: "#8ff0b4", r: "#f2a03d" };
  for (const key of ["t", "r"] as const) {
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const f = fMin + ((fMax - fMin) * i) / 200;
      ctx.lineTo(x(f), y(airy(f)[key]));
    }
    ctx.strokeStyle = colours[key];
    ctx.lineWidth = 1.5 * dpr;
    ctx.stroke();
    if (measured) {
      ctx.fillStyle = colours[key];
      measured.frequencies.forEach((f, i) => {
        if (!measured.valid[i]) return;
        ctx.beginPath();
        ctx.arc(x(f), y(measured[key][i]!), 2.2 * dpr, 0, 2 * Math.PI);
        ctx.fill();
      });
    }
  }
  if (drive >= fMin && drive <= fMax) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.5)";
    ctx.setLineDash([3 * dpr, 3 * dpr]);
    ctx.beginPath();
    ctx.moveTo(x(drive), pad.top);
    ctx.lineTo(x(drive), pad.top + h);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = colours.t;
  ctx.fillText("|T|", pad.left + 4 * dpr, pad.top - 3 * dpr);
  ctx.fillStyle = colours.r;
  ctx.fillText("|R|", pad.left + 30 * dpr, pad.top - 3 * dpr);
  ctx.fillStyle = MUTED;
  ctx.fillText("lines: Airy · dots: live FDTD", pad.left + 60 * dpr, pad.top - 3 * dpr);
}
