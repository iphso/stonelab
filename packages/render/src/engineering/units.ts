// Engineering number formatting: significant figures, thin-space grouping, and
// uncertainty written the way a physicist reads it.

/** `sig` significant figures, switching to scientific notation outside [1e-3, 1e5). */
export function fmt(value: number, sig = 3): string {
  if (!Number.isFinite(value)) return "--";
  if (value === 0) return "0";
  const a = Math.abs(value);
  if (a >= 1e5 || a < 1e-3) {
    const e = Math.floor(Math.log10(a));
    const m = value / 10 ** e;
    return `${m.toFixed(Math.max(0, sig - 1))}×10${superscript(e)}`;
  }
  const digits = Math.max(0, sig - 1 - Math.floor(Math.log10(a)));
  return value.toFixed(Math.min(6, digits));
}

/** value +- std, with the value rounded to the uncertainty's leading two digits. */
export function fmtUncertain(value: number, std: number | undefined, sig = 4): string {
  if (std === undefined || !(std > 0)) return fmt(value, sig);
  const a = Math.abs(value);
  if (a >= 1e5 || a < 1e-3) return `${fmt(value, sig)} ± ${fmt(std, 2)}`;
  const decimals = Math.max(0, 1 - Math.floor(Math.log10(std)));
  return `${value.toFixed(Math.min(6, decimals))} ± ${std.toFixed(Math.min(6, decimals))}`;
}

const SUP: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
export function superscript(n: number): string {
  return String(n).split("").map((c) => SUP[c] ?? c).join("");
}

/** Lengths: model units are cm here; shows mm below 1 cm, m above 1 m. */
export function fmtLengthCm(cm: number): string {
  const a = Math.abs(cm);
  if (a < 1) return `${fmt(cm * 10, 3)} mm`;
  if (a >= 100) return `${fmt(cm / 100, 4)} m`;
  return `${fmt(cm, 3)} cm`;
}
