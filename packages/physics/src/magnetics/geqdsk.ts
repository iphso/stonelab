/** gEQDSK (EFIT "G" file) reader: the axisymmetric equilibrium format every tokamak code reads
 * and writes (EFIT, FreeGS, TokaMaker, CHEASE, OMFIT, FreeQDSK). Layout per the EFIT
 * documentation: a header line ending in `idum nw nh`, then 5-per-line 16-wide floats:
 *
 *   rdim zdim rcentr rleft zmid / rmaxis zmaxis simag sibry bcentr / current simag x rmaxis x /
 *   zmaxis x sibry x x / fpol[nw] pres[nw] ffprim[nw] pprime[nw] psirz[nh][nw] qpsi[nw] /
 *   nbbbs limitr / (rbbbs, zbbbs)[nbbbs] / (rlim, zlim)[limitr]
 *
 * Fields can run together ("4.6E+00-1.1E-07"), so numbers are tokenised by pattern, not split.
 * psi is kept as written (Wb/rad for COCOS 1-style files; sign conventions vary between codes,
 * so consumers use psiN or |grad psi| where they can). */

export interface Geqdsk {
  header: string;
  nw: number;
  nh: number;
  rdim: number;
  zdim: number;
  rcentr: number;
  rleft: number;
  zmid: number;
  rmaxis: number;
  zmaxis: number;
  /** Poloidal flux at the magnetic axis and at the boundary. */
  simag: number;
  sibry: number;
  /** Vacuum toroidal field at rcentr (T). */
  bcentr: number;
  /** Plasma current (A). */
  current: number;
  /** On the uniform psi grid simag..sibry (nw points). */
  fpol: Float64Array;
  pres: Float64Array;
  ffprim: Float64Array;
  pprime: Float64Array;
  qpsi: Float64Array;
  /** psi on the R x Z grid, row-major with R fastest: psirz[j * nw + i] = psi(R[i], Z[j]). */
  psirz: Float64Array;
  /** Grid coordinates. */
  r: Float64Array;
  z: Float64Array;
  rbbbs: Float64Array;
  zbbbs: Float64Array;
  rlim: Float64Array;
  zlim: Float64Array;
}

const NUM = /[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?/g;

export function parseGeqdsk(text: string): Geqdsk {
  const nl = text.indexOf("\n");
  const header = text.slice(0, nl);
  const ints = header.trim().split(/\s+/).slice(-3).map(Number);
  const nw = ints[1], nh = ints[2];
  if (!Number.isInteger(nw) || !Number.isInteger(nh) || nw < 4 || nh < 4)
    throw new Error(`gEQDSK: bad header grid size in "${header}"`);
  const toks = text.slice(nl + 1).match(NUM) ?? [];
  let p = 0;
  const next = (): number => {
    const t = toks[p++];
    if (t === undefined) throw new Error("gEQDSK: file ended early");
    return Number(t.replace(/[dD]/, "e"));
  };
  const arr = (n: number): Float64Array => {
    const a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = next();
    return a;
  };
  const [rdim, zdim, rcentr, rleft, zmid] = arr(5);
  const [rmaxis, zmaxis, simag, sibry, bcentr] = arr(5);
  const [current] = arr(5);
  arr(5);
  const fpol = arr(nw), pres = arr(nw), ffprim = arr(nw), pprime = arr(nw);
  const psirz = arr(nw * nh);
  const qpsi = arr(nw);
  let rbbbs = new Float64Array(0), zbbbs = new Float64Array(0), rlim = new Float64Array(0), zlim = new Float64Array(0);
  if (p < toks.length) {
    const nb = Math.round(next()), nlim = Math.round(next());
    const b = arr(2 * nb), l = arr(2 * nlim);
    rbbbs = b.filter((_, i) => i % 2 === 0);
    zbbbs = b.filter((_, i) => i % 2 === 1);
    rlim = l.filter((_, i) => i % 2 === 0);
    zlim = l.filter((_, i) => i % 2 === 1);
  }
  const r = new Float64Array(nw), z = new Float64Array(nh);
  for (let i = 0; i < nw; i++) r[i] = rleft + (rdim * i) / (nw - 1);
  for (let j = 0; j < nh; j++) z[j] = zmid - zdim / 2 + (zdim * j) / (nh - 1);
  return {
    header, nw, nh, rdim, zdim, rcentr, rleft, zmid, rmaxis, zmaxis, simag, sibry, bcentr, current,
    fpol, pres, ffprim, pprime, qpsi, psirz, r, z, rbbbs, zbbbs, rlim, zlim,
  };
}
