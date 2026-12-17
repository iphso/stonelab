// What the FDM front end makes of a G-code file, next to what its slicer says. vite-node scripts/fdm-report.ts file
import { readFileSync } from "node:fs";
import { parseGcode } from "../src/manufacturing/fdm/gcode.js";
import { plan } from "../src/manufacturing/fdm/motion.js";
import { extractBeads } from "../src/manufacturing/fdm/beads.js";
for (const f of process.argv.slice(2)) {
  const text = readFileSync(f, "utf8"), t0 = performance.now();
  const g = parseGcode(text), p = plan(g), b = extractBeads(g, p.timed, p.duration);
  let L = 0, part = 0, e = 0; const dw: number[] = [];
  for (const it of g.items) if (it.kind === "move") { e += it.move.e; }
  for (let i = 0; i < b.n; i++) { part += b.volume[i]!; const l = Math.hypot(b.p[6*i+3]!-b.p[6*i]!, b.p[6*i+4]!-b.p[6*i+1]!); L += l; if (b.statedWidth[i]! > 0 && l > 1e-3) dw.push((b.width[i]! - b.statedWidth[i]!) * 1e3); }
  dw.sort((a, c) => a - c); const q = (x: number) => dw.length ? dw[Math.floor(x * (dw.length - 1))]!.toFixed(4) : "-";
  console.log(f.split("/").pop(), { flavor: g.flavor.name, lines: g.lines, beads: b.n, ms: Math.round(performance.now() - t0), netFilament_mm: e.toFixed(2), slicerFilament_mm: g.config.get("filament used [mm]"), partVolume_mm3: (part * 1e9).toFixed(1), slicerVolume_cm3: g.config.get("filament used [cm3]"), time_s: p.duration.toFixed(0), slicerTime: g.config.get("estimated printing time (normal mode)"), widthMinusStated_mm: [q(0.05), q(0.5), q(0.95)], layers: new Set(b.layer).size, features: b.features, limits: g.items.find((i) => i.kind === "move")?.kind === "move" ? (g.items.filter((i) => i.kind === "move").at(-1) as { move: { limits: unknown } }).move.limits : 0, unmodelled: [...g.unmodelled], warnings: g.warnings.slice(0, 4) });
}
