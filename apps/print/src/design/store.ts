// Saved runs. Inside a claude.ai artifact: that artifact's database. On iph.so/bracket: Cloudflare KV
// (site/worker.ts). Anywhere else nothing is kept, and the page says so. Records come back untrusted.
import type { Case } from "./cases.js";
import type { V3 } from "../break/parts.js";
export interface Run { v: 1; id: string; kind: "design" | "force"; at: string; base: string; kase: Case; weld: number; gpu: string; rounds: { n: number; peak: number; iso: number }[]; /** force tests: what each of the three held */ peaks: { title: string; peak: number; broke: boolean }[] }
export interface Store { where: string; watch(cb: (runs: Run[]) => void, fail: (why: string) => void): void; save(r: Run, shapes?: Record<string, string>): Promise<void>; shapes(id: string): Promise<Record<string, string>>; /** where runs have links */ link?(id: string): string; linked?(): Promise<Run | null> }
const num = (v: unknown, a: number, b: number): number => { const x = Number(v); if (!(x >= a && x <= b)) throw new Error("bad run"); return x; }, str = (v: unknown, n = 80) => String(v ?? "").slice(0, n);
export function okCase(c: Record<string, unknown>): Case {
  const A = (v: unknown, lo: number, hi: number, n: number) => { if (!Array.isArray(v) || v.length !== n) throw new Error("bad run"); return v.map((x) => num(x, lo, hi)); }, size = A(c.size ?? [100, 50, 15], 10, 100, 3), m = A(c.mounts, 6.25, 93.75, 2), dir = A(c.dir, -1e3, 1e3, 3), pin = A(c.pin, 0, 100, 2), g = (v: number) => Math.round(v / 1.25) * 1.25;
  if (size[0] !== 100 || size[1]! % 10 || size[1]! < 30 || size[1]! > 60 || size[2]! % 5 || size[2]! > 20 || Math.hypot(...dir) < 1e-6) throw new Error("bad run");
  return { id: str(c.id, 20), name: str(c.name), load: str(c.load), mounts: [g(m[0]!), g(m[1]!)], pin: [Math.min(93.75, Math.max(6.25, g(pin[0]!))), Math.min(size[1]! - 2.5, Math.max(7.5, g(pin[1]!)))], dir: dir as unknown as V3, rest: c.rest === true, on: c.on === "wall" ? "wall" : "floor", size: size as unknown as V3, grams: num(c.grams ?? 18, 5, 40) };
}
export function okRun(x: unknown): Run | null {
  try {
    const r = x as Record<string, unknown>, list = (v: unknown) => (Array.isArray(v) ? v.slice(0, 40) : []) as Record<string, unknown>[];
    if (r.v !== 1 || (r.kind !== "design" && r.kind !== "force") || !/^[A-Za-z0-9_-]{4,64}$/.test(String(r.id))) return null;
    return { v: 1, id: String(r.id), kind: r.kind, at: str(r.at, 30), base: str(r.base, 20), kase: okCase(r.kase as Record<string, unknown>), weld: num(r.weld, 0.1, 1), gpu: str(r.gpu), rounds: list(r.rounds).map((q) => ({ n: num(q.n, 0, 99), peak: num(q.peak, 0, 1e6), iso: num(q.iso, 0, 1) })), peaks: list(r.peaks).slice(0, 3).map((q) => ({ title: str(q.title), peak: num(q.peak, 0, 1e6), broke: q.broke === true })) };
  } catch { return null; }
}
const sort = (x: unknown[]) => x.map(okRun).filter((r): r is Run => !!r).sort((a, b) => (a.at < b.at ? 1 : -1));
export async function pack(rho: ArrayLike<number>): Promise<string> {
  const b = Uint8Array.from(rho, (v) => Math.round(63 * Math.min(1, Math.max(0, v)))), o = new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new CompressionStream("deflate-raw"))).arrayBuffer());
  let s = ""; for (let i = 0; i < o.length; i += 8192) s += String.fromCharCode(...o.subarray(i, i + 8192)); return btoa(s);
}
/** A round's shapes share a document: the middle ones go first when they do not fit. */
export function fit(shapes: Record<string, string>, keep: number[], max = 220e3): Record<string, string> {
  const o = { ...shapes }; for (const n of Object.keys(o).filter((q) => !keep.includes(Number(q)))) { if (JSON.stringify(o).length < max) break; delete o[n]; } return o;
}
interface Doc { get(): Promise<{ exists: boolean; data(): Record<string, unknown> | undefined }>; set(d: object): Promise<void> }
interface Db { doc(p: string): Doc; collection(p: string): { orderBy(f: string, d: string): { limit(n: number): { onSnapshot(n: (s: { docs: { data(): unknown }[] }) => void, e: (e: { code: string }) => void): () => void } } } }
export async function openStore(): Promise<Store | null> {
  const claude = (window as unknown as { claude?: { use(n: string): Promise<unknown> } }).claude;
  if (claude?.use) {
    const db = (await claude.use("db").catch(() => null)) as Db | null; if (!db) return null;
    return {
      where: "Kept in this page's own database on claude.ai.",
      watch: (cb, fail) => { const t = setTimeout(() => fail("Saved runs can't be reached yet."), 10e3); db.collection("runs").orderBy("at", "desc").limit(200).onSnapshot((s) => { clearTimeout(t); cb(sort(s.docs.map((d) => d.data()))); }, (e) => { clearTimeout(t); fail(`Saved runs can't be read (${e.code}).`); }); },
      save: async (r, shapes) => { if (shapes) await db.doc(`shapes/${r.id}`).set({ n: shapes }); await db.doc(`runs/${r.id}`).set(r); },
      shapes: async (id) => { const d = await db.doc(`shapes/${id}`).get(); return ((d.exists ? d.data()!.n : null) ?? {}) as Record<string, string>; },
    };
  }
  if (!location.pathname.startsWith("/bracket/")) return null;
  // Ours: the runs this browser made (ids and the keys that let it update them); the runs themselves are central.
  const api = "/bracket/api/runs/", LS = "bracket-runs", mine = ((): { run: Run; key: string }[] => { try { return (JSON.parse(localStorage.getItem(LS) ?? "[]") as { run: unknown; key: string }[]).flatMap((m) => { const run = okRun(m.run); return run ? [{ run, key: String(m.key) }] : []; }); } catch { return []; } })();
  let cb: (r: Run[]) => void = () => {}; const got = new Map<string, { run: unknown; shapes: Record<string, string> }>(), tell = () => cb(sort(mine.map((m) => m.run)));
  const get = async (id: string) => { const h = got.get(id); if (h) return h; const r = await fetch(api + id); if (!r.ok) throw new Error(String(r.status)); return (await r.json()) as { run: unknown; shapes: Record<string, string> }; };
  return {
    where: "Saved centrally at iph.so: the bracket, the force, what each print held and your GPU's name. Nothing about you. You see the runs made in this browser; a run's link opens it for anyone.",
    watch: (f) => { cb = f; tell(); },
    save: async (r, shapes) => {
      const was = mine.find((m) => m.run.id === r.id), key = was?.key ?? crypto.randomUUID(), p = await fetch(api + r.id, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ run: r, shapes: shapes ?? {}, key }) });
      if (!p.ok) throw new Error(((await p.json().catch(() => null)) as { error?: string } | null)?.error ?? String(p.status));
      got.delete(r.id); if (was) was.run = r; else mine.unshift({ run: r, key }); mine.splice(60); try { localStorage.setItem(LS, JSON.stringify(mine)); } catch { /* this visit only */ } tell();
    },
    shapes: async (id) => (await get(id)).shapes ?? {},
    link: (id) => `${location.origin}/bracket/#run=${id}`,
    linked: async () => { const id = location.hash.match(/^#run=([a-f0-9-]{36})$/)?.[1]; if (!id) return null; const g = await get(id); got.set(id, g); return okRun(g.run); },
  };
}
