// Multigroup cross sections for the blanket transport, exported by
// our neutpack exporter from an OpenMC continuous-energy run:
// manifest.json + data.bin (float32). One entry per material role ("cell"),
// group 0 = highest energy.

export interface NeutpackArrayRef {
  offset: number;
  length: number;
}

export interface NeutpackCellRefs {
  sigma_t: NeutpackArrayRef;
  nu_out: NeutpackArrayRef;
  row_ptr: NeutpackArrayRef;
  tr_g: NeutpackArrayRef;
  tr_cdf: NeutpackArrayRef;
  mu_cdf: NeutpackArrayRef;
  sigma_tritium: NeutpackArrayRef;
  kerma: NeutpackArrayRef;
  photon_factor?: number;
}

export interface NeutpackManifest {
  format_version: number;
  groups: string;
  format: string;
  G: number;
  nmu: number;
  group_edges_eV: number[];
  cells: Record<string, NeutpackCellRefs>;
  libra?: LibraMeta;
  /** Optional photon extension (the exporter's photon mode), appended to data.bin. */
  photon?: PhotonManifest;
}

/** Photon extension, version 1: per-cell photon production on the neutron groups and
 * photon transport constants on P photon groups (VITAMIN-J-42), same sparse layout as a
 * neutron cell. Group 0 = highest energy on both structures. */
export interface PhotonManifest {
  version: number;
  groups: string;
  P: number;
  nmu: number;
  group_edges_eV: number[];
  source?: string;
  ce?: unknown;
  cells: Record<string, {
    kerma_n: NeutpackArrayRef; prod_yield: NeutpackArrayRef; prod_row_ptr: NeutpackArrayRef; prod_h: NeutpackArrayRef; prod_cdf: NeutpackArrayRef;
    sigma_t: NeutpackArrayRef; nu_out: NeutpackArrayRef; row_ptr: NeutpackArrayRef; tr_g: NeutpackArrayRef; tr_cdf: NeutpackArrayRef;
    mu_cdf: NeutpackArrayRef; kerma: NeutpackArrayRef;
  }>;
}

/** A cell's photon data. */
export interface PhotonCell {
  /** Neutron KERMA without the photon energy (OpenMC MT301 'heating'), eV/cm, on the neutron
   * groups: what the neutron deposits when its photons are transported. */
  kermaN: Float64Array;
  /** Photons born per unit neutron flux, 1/cm, per neutron group. */
  prodYield: Float64Array;
  /** Sparse photon-group rows of the production, per neutron group (cumulative). */
  prodRowPtr: Int32Array;
  prodH: Int32Array;
  prodCdf: Float64Array;
  /** Photon transport constants on the photon groups, as MgCell's. */
  sigmaT: Float64Array;
  nuOut: Float64Array;
  rowPtr: Int32Array;
  trG: Int32Array;
  trCdf: Float64Array;
  muCdf: Float32Array;
  /** Photon heating per unit photon flux, eV/cm. */
  kerma: Float64Array;
}

export interface MgCell {
  name: string;
  /** Total cross section per group, 1/cm. */
  sigmaT: Float64Array;
  /** Sum over g' of the P0 nu-scatter (weight carried out of a collision x sigmaT). */
  nuScatterOut: Float64Array;
  /** Sparse transfers: incoming group g owns entries rowPtr[g] .. rowPtr[g+1]. */
  rowPtr: Int32Array;
  /** Outgoing group and cumulative probability of each transfer entry. */
  trG: Int32Array;
  trCdf: Float64Array;
  /** Scattering-cosine histogram CDF per transfer entry: nmu uniform bins on [-1, 1],
   * nmu + 1 values each (0 ... 1). */
  muCdf: Float32Array;
  sigmaTritium: Float64Array;
  /** Local heating per unit flux, eV/cm. */
  kerma: Float64Array;
  /** Coupled n-gamma heating / local heating for this cell (photons move heat between
   * layers); the transport scales its heating tally by it. 1 if the pack has none. Unused
   * when photons are transported (every cell in use has `photon`). */
  photonFactor: number;
  /** Photon production and transport data, when the pack carries the photon extension. */
  photon?: PhotonCell;
}

export interface Neutpack {
  G: number;
  /** Cosine histogram bins per (g, g'). */
  nmu: number;
  groupEdgesEV: number[];
  cells: Map<string, MgCell>;
  /** Group index of a 14.08 MeV DT neutron. */
  dtGroup: number;
  /** Photon group structure, when the pack carries the photon extension. */
  photon?: { P: number; nmu: number; groupEdgesEV: number[]; groups: string };
}

export function parseNeutpack(manifest: NeutpackManifest, data: ArrayBuffer): Neutpack {
  if (manifest.format_version !== 2) throw new Error(`neutpack format ${manifest.format_version}; expected 2 (re-export the neutpack)`);
  const f32 = new Float32Array(data);
  const view = (r: NeutpackArrayRef) => f32.subarray(r.offset, r.offset + r.length);
  const cells = new Map<string, MgCell>();
  for (const [name, refs] of Object.entries(manifest.cells)) {
    cells.set(name, {
      name,
      sigmaT: Float64Array.from(view(refs.sigma_t)),
      nuScatterOut: Float64Array.from(view(refs.nu_out)),
      rowPtr: Int32Array.from(view(refs.row_ptr)),
      trG: Int32Array.from(view(refs.tr_g)),
      trCdf: Float64Array.from(view(refs.tr_cdf)),
      muCdf: view(refs.mu_cdf),
      sigmaTritium: Float64Array.from(view(refs.sigma_tritium)),
      kerma: Float64Array.from(view(refs.kerma)),
      photonFactor: refs.photon_factor ?? 1,
    });
  }
  const ph = manifest.photon;
  if (ph) {
    if (ph.version !== 1) throw new Error(`neutpack photon extension version ${ph.version}; expected 1`);
    for (const [name, r] of Object.entries(ph.cells)) {
      const c = cells.get(name);
      if (!c) continue;
      c.photon = {
        kermaN: Float64Array.from(view(r.kerma_n)), prodYield: Float64Array.from(view(r.prod_yield)),
        prodRowPtr: Int32Array.from(view(r.prod_row_ptr)), prodH: Int32Array.from(view(r.prod_h)), prodCdf: Float64Array.from(view(r.prod_cdf)),
        sigmaT: Float64Array.from(view(r.sigma_t)), nuOut: Float64Array.from(view(r.nu_out)),
        rowPtr: Int32Array.from(view(r.row_ptr)), trG: Int32Array.from(view(r.tr_g)), trCdf: Float64Array.from(view(r.tr_cdf)),
        muCdf: view(r.mu_cdf), kerma: Float64Array.from(view(r.kerma)),
      };
    }
  }
  // edges ascend (OpenMC EnergyGroups), groups descend
  const G = manifest.G;
  const edges = manifest.group_edges_eV;
  let dtGroup = 0;
  for (let i = 0; i < G; i++) {
    if (14.08e6 >= edges[i] && 14.08e6 < edges[i + 1]) dtGroup = G - 1 - i;
  }
  return {
    G, nmu: manifest.nmu, groupEdgesEV: edges, cells, dtGroup,
    ...(ph ? { photon: { P: ph.P, nmu: ph.nmu, groupEdgesEV: ph.group_edges_eV, groups: ph.groups } } : {}),
  };
}

/** The LIBRA experiment a `--libra` neutpack carries. */
export interface LibraMeta {
  repo: string;
  breeder: string;
  materials: string[];
  ce_TBR: [number, number];
  raster: { h: number; nr: number; nz: number; z0: number; file: string; outside: number };
  source: { position_rz: [number, number]; axis: [number, number, number]; bins: { mu_lo: number; mu_hi: number; strength: number; group_p: number[] }[] };
}
