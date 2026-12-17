"""OpenMC runs of StoneLab's example blanket (model.py), and the multigroup pack exported from them.

Steps (each writes under OUT = $STONELAB_DATA/blanket/example; run.sh runs them in order in an
OpenMC docker image):

  ce      neutron-only continuous-energy run, static weight windows outside the tank box. Tallies,
          per cell x VITAMIN-J-175 group: the MGXS library (total, absorption, nu-scatter matrix as a
          64-bin cosine histogram, multiplicity), flux, (n,Xt), heating-local, damage-energy (MT 444),
          (n,Xa); TBR; the TF-face group flux (StoneLab's TF tally volume). -> ce/, mgxs.h5, coeffs.npz,
          ce.json
  fill    each deep-shield material (tank wall Inconel, TiH2, coil) alone in a 50 cm sphere around a
          flat-in-lethargy point source: constants in every group, for the groups the design run
          leaves under-sampled -> fill/
  photon  coupled n-gamma CE run (the reference heating) plus the photon group constants
          (VITAMIN-J-42) for the pack's photon extension, with a material fill run -> photon/
  mg      OpenMC multigroup mode on the identical geometry with the ce step's library: TBR and
          local heating as MG flux x the CE coefficients -> mg.json (isolates StoneLab's transport
          from the group collapse: both run on the same multigroup data)
  export  the neutpack (manifest.json + data.bin) and its photon extension:
          $STONELAB_DATA/blanket/example/neutpack/example_VITAMIN-J-175_hist64[_ng]
  points  OpenMC's cell at random (R, Z) points, for the geometry parity test -> geom_points.json
  summary the committed fixture: packages/physics/test/neutron/fixtures/example_openmc.json

  python run.py <step> --params OUT/params.json --out OUT [--particles N --batches B]

Default statistics (particles x batches): ce 40000 x 40 (1.6M, weight windows), photon 40000 x 25 (1M),
mg 40000 x 25, fill 100000 x 30, photon fill 50000 x 20: sized for a few hours on a shared workstation.
The ARC runs these replace used 4M (ce) and 2M (photon).

The pipeline follows the one the ARC validations used, on this model only.
"""
import argparse, json, os, sys
import numpy as np
import openmc, openmc.mgxs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import (ED_EV, LAYERS, MEV, NAMED, build, load_params, materials, miller, neutrons_per_s,  # noqa: E402
                   tf_face_mesh, weight_windows)

GS, PGS, NMU = "VITAMIN-J-175", "VITAMIN-J-42", 64
FUSION_MW = 500.0                     # the example's fusion power (results are also kept per source neutron)
THREADS = int(os.environ.get("OMP_NUM_THREADS", "16"))
FPY_S = 3.15576e7

# OpenMC 0.16: Filter.__eq__ runs np.allclose over bins, which fails on ParticleProductionFilter's
# (particle, lo, hi) tuples: compare by identity
openmc.ParticleProductionFilter.__eq__ = lambda a, b: a is b
openmc.ParticleProductionFilter.__hash__ = lambda a: id(a)


def mgxs_library(geometry, domains):
    lib = openmc.mgxs.Library(geometry)
    lib.energy_groups = openmc.mgxs.EnergyGroups(GS)
    lib.mgxs_types = ["total", "absorption", "nu-scatter matrix", "multiplicity matrix"]
    lib.domain_type = "cell"
    lib.domains = domains
    lib.correction = None
    lib.scatter_format, lib.histogram_bins = "histogram", NMU
    lib.by_nuclide = False
    lib.build_library()
    return lib


def ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def ev_to_mw():
    return neutrons_per_s(FUSION_MW) * 1.602176634e-19 / 1e6


# ---- ce --------------------------------------------------------------------------------------
def step_ce(cfg, out, a):
    model, cells, polys = build(cfg, a.particles or 40000, a.batches or 40, photons=False)
    model.settings.weight_windows = [weight_windows(cfg)]
    model.settings.weight_windows_on = True
    model.settings.max_history_splits = 2000
    names = [k for k in NAMED if k in cells]
    domains = [cells[k] for k in names]
    lib = mgxs_library(model.geometry, domains)
    edges = lib.energy_groups.group_edges
    model.tallies = openmc.Tallies()
    lib.add_to_tallies_file(model.tallies, merge=True)
    ef = openmc.EnergyFilter(edges)
    rr = openmc.Tally(name="rr"); rr.filters = [openmc.CellFilter(domains), ef]
    rr.scores = ["flux", "(n,Xt)", "heating-local", "damage-energy", "(n,Xa)"]
    tf = openmc.Tally(name="tf"); tf.filters = [openmc.MeshFilter(tf_face_mesh(cfg)), ef]; tf.scores = ["flux"]
    model.tallies += [rr, tf]
    sp_path = model.run(cwd=os.path.join(out, "ce"), threads=THREADS)
    G = len(edges) - 1
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        t = sp.get_tally(name="rr")
        v = {s: t.get_values(scores=[s]).reshape(len(domains), G)[:, ::-1] for s in rr.scores}   # group 0 = highest
        sd = {s: t.get_values(scores=[s], value="std_dev").reshape(len(domains), G)[:, ::-1] for s in rr.scores}
        tt = sp.get_tally(name="tf")
        tf_flux = tt.get_values(scores=["flux"]).ravel()[::-1]
        tf_sd = tt.get_values(scores=["flux"], value="std_dev").ravel()[::-1]
        runtime = float(sp.runtime["total"])
    mglib = lib.create_mg_library(xs_type="macro", xsdata_names=[f"cell_{n}" for n in names])
    mglib.export_to_hdf5(os.path.join(out, "mgxs.h5"))
    flux = v["flux"]
    np.savez(os.path.join(out, "coeffs.npz"), sig_tritium=ratio(v["(n,Xt)"], flux), kerma=ratio(v["heating-local"], flux),
             sig_damage=ratio(v["damage-energy"], flux), sig_he=ratio(v["(n,Xa)"], flux),
             ce_flux=flux, ce_flux_sd=sd["flux"], cells=np.array(names), group_edges=edges)
    E = ev_to_mw()
    breed = [names.index(k) for k in ("channel", "blanket")]
    # damage: layer averages (the VV layer volumes are solids of revolution of the mitred offsets)
    vol = {k: poly_volume(polys[i + 1]) - poly_volume(polys[i]) for i, k in enumerate(LAYERS)}
    tb = cfg["boxes"]
    cyl = lambda b: np.pi * (b["rmax"] ** 2 - b["rmin"] ** 2) * (b["zmax"] - b["zmin"])
    vol["tank"] = cyl(tb["tank"]) - cyl(tb["blanket"])
    S = neutrons_per_s(FUSION_MW)
    dmg = {}
    for k in ("fw", "vv_in", "vv_out", "tank"):
        i = names.index(k)
        m = cells[k].fill
        N = sum(m.get_nuclide_atom_densities().values()) * 1e24
        D, H = float(v["damage-energy"][i].sum()), float(v["(n,Xa)"][i].sum())
        dmg[k] = {"volume_cm3": vol[k], "atom_density": N, "Ed_eV": ED_EV.get(m.name, 0.0),
                  "damage_energy_eV_per_src": D, "He_per_src": H,
                  "rel_sd_damage": float(np.sqrt((sd["damage-energy"][i] ** 2).sum()) / D) if D > 0 else None,
                  "He_appm_per_FPY": H * S * FPY_S / (N * vol[k]) * 1e6}
        if ED_EV.get(m.name):
            dmg[k]["dpa_per_FPY"] = 0.4 / ED_EV[m.name] * D * S * FPY_S / (N * vol[k])
    res = {
        "histories": model.settings.particles * model.settings.batches, "runtime_s": runtime, "threads": THREADS,
        "weight_windows": "static, outside the tank box: 0.25 exp(-d / 12 cm)",
        "TBR": [float(v["(n,Xt)"][breed].sum()), float(np.sqrt((sd["(n,Xt)"][breed] ** 2).sum()))],
        "TBR_by_cell": {n: float(v["(n,Xt)"][i].sum()) for i, n in enumerate(names)},
        "local_heating_MW": {n: [float(v["heating-local"][i].sum() * E), float(np.sqrt((sd["heating-local"][i] ** 2).sum()) * E)] for i, n in enumerate(names)},
        "flux_cm_per_src": {n: flux[i].tolist() for i, n in enumerate(names)},
        "flux_rel_sd": {n: ratio(sd["flux"][i], flux[i]).tolist() for i, n in enumerate(names)},
        "tf_face": {"flux_cm_per_src": tf_flux.tolist(), "rel_sd": ratio(tf_sd, tf_flux).tolist()},
        "damage": dmg, "group_edges_eV": edges.tolist(),
    }
    json.dump(res, open(os.path.join(out, "ce.json"), "w"))
    print(json.dumps({k: res[k] for k in ("histories", "runtime_s", "TBR", "local_heating_MW")}, indent=1))


def poly_volume(poly):
    """Volume of revolution of a closed (R, Z) polygon: 2 pi x first moment."""
    pts = np.asarray(poly.points)
    x, y = pts[:, 0], pts[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    return 2 * np.pi * abs(np.sum((x + x1) * (x * y1 - x1 * y)) / 6.0)


# ---- fill ------------------------------------------------------------------------------------
FLAT_N = [1e-5 * 10 ** k for k in range(12)] + [2e7]


def flat(E):
    return openmc.stats.Mixture([float(np.log10(b / a)) for a, b in zip(E[:-1], E[1:])],
                                [openmc.stats.Uniform(a, b) for a, b in zip(E[:-1], E[1:])])


def step_fill(cfg, out, a):
    mats = materials()
    roles = {"tank": mats["tank"], "shield": mats["shield"], "coil": mats["coil"]}
    cells, srcs = {}, []
    for k, (name, mat) in enumerate(roles.items()):
        x0 = 400.0 * k
        cells[name] = openmc.Cell(name=name, fill=mat, region=-openmc.Sphere(x0=x0, r=50.0))
        srcs.append(openmc.IndependentSource(space=openmc.stats.Point((x0, 0, 0)), angle=openmc.stats.Isotropic(), energy=flat(FLAT_N)))
    reg = -openmc.Sphere(r=2000.0, boundary_type="vacuum")
    for c in cells.values():
        reg = reg & ~c.region
    geom = openmc.Geometry(list(cells.values()) + [openmc.Cell(name="void", region=reg)])
    st = openmc.Settings(run_mode="fixed source", particles=a.particles or 100_000, batches=a.batches or 30, source=srcs)
    st.output = {"tallies": False}
    domains = list(cells.values())
    lib = mgxs_library(geom, domains)
    tallies = openmc.Tallies()
    lib.add_to_tallies_file(tallies, merge=True)
    rr = openmc.Tally(name="rr"); rr.filters = [openmc.CellFilter(domains), openmc.EnergyFilter(lib.energy_groups.group_edges)]
    rr.scores = ["flux", "(n,Xt)", "heating-local", "damage-energy", "(n,Xa)"]
    tallies.append(rr)
    uniq = {id(m): m for m in roles.values()}
    d = os.path.join(out, "fill")
    sp_path = openmc.Model(geom, openmc.Materials(uniq.values()), st, tallies).run(cwd=os.path.join(d, "ce"), threads=THREADS)
    G = lib.energy_groups.num_groups
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        t = sp.get_tally(name="rr")
        v = {s: t.get_values(scores=[s]).reshape(len(domains), G)[:, ::-1] for s in rr.scores}
    names = [c.name for c in domains]
    lib.create_mg_library(xs_type="macro", xsdata_names=[f"cell_{n}" for n in names]).export_to_hdf5(os.path.join(d, "mgxs.h5"))
    f = v["flux"]
    np.savez(os.path.join(d, "coeffs.npz"), sig_tritium=ratio(v["(n,Xt)"], f), kerma=ratio(v["heating-local"], f),
             sig_damage=ratio(v["damage-energy"], f), sig_he=ratio(v["(n,Xa)"], f), ce_flux=f,
             cells=np.array(names), group_edges=lib.energy_groups.group_edges)
    print("empty groups per cell:", {n: int((f[i] <= 0).sum()) for i, n in enumerate(names)})


# ---- photon ----------------------------------------------------------------------------------
REL_MAX = 0.05
FILL_RHO = 0.5


def photon_tallies(domains, NE, PE):
    cf = openmc.CellFilter(domains)
    pn, pg = openmc.ParticleFilter(["neutron"]), openmc.ParticleFilter(["photon"])
    ne, pe = openmc.EnergyFilter(NE), openmc.EnergyFilter(PE)
    T = []

    def tally(name, filters, scores, est=None):
        t = openmc.Tally(name=name); t.filters = filters; t.scores = scores
        if est:
            t.estimator = est
        T.append(t)
    tally("n", [cf, pn, ne], ["flux", "heating", "heating-local", "(n,Xt)"])
    tally("nprod", [cf, pn, ne, openmc.ParticleProductionFilter("photon", PE)], ["events"], "analog")
    tally("g", [cf, pg, pe], ["flux", "total", "heating"])
    tally("gsc", [cf, pg, pe, openmc.EnergyoutFilter(PE), openmc.MuFilter(NMU)], ["scatter"], "analog")
    tally("gsec", [cf, pg, pe, openmc.ParticleProductionFilter("photon", PE)], ["events"], "analog")
    tally("heat_split", [cf, openmc.ParticleFilter(["neutron", "photon", "electron", "positron"])], ["heating"])
    return T


def photon_read(sp, nd, G, P):
    def t(name):
        x = sp.get_tally(name=name)
        return x.mean[:, 0, :], x.std_dev[:, 0, :], x.scores
    o = {}
    m, s, sc = t("n")
    m, s = m.reshape(nd, G, -1), s.reshape(nd, G, -1)
    o["nflux"] = m[:, :, sc.index("flux")]
    o["nflux_rel"] = np.where(o["nflux"] > 0, s[:, :, sc.index("flux")] / np.maximum(o["nflux"], 1e-300), np.inf)
    o["nheat"] = m[:, :, sc.index("heating")]
    o["nheat_local"] = m[:, :, sc.index("heating-local")]
    o["ntrit"] = m[:, :, sc.index("(n,Xt)")]
    o["nprod"] = t("nprod")[0].reshape(nd, G, P)
    m, s, sc = t("g")
    m, s = m.reshape(nd, P, -1), s.reshape(nd, P, -1)
    o["gflux"] = m[:, :, 0]
    o["gflux_rel"] = np.where(o["gflux"] > 0, s[:, :, 0] / np.maximum(o["gflux"], 1e-300), np.inf)
    o["gtot"], o["gheat"] = m[:, :, 1], m[:, :, 2]
    o["gsc"] = t("gsc")[0].reshape(nd, P, P, NMU)
    o["gsec"] = t("gsec")[0].reshape(nd, P, P)
    hs = sp.get_tally(name="heat_split")
    o["heat_split"], o["heat_split_sd"] = hs.mean[:, 0, 0].reshape(nd, 4), hs.std_dev[:, 0, 0].reshape(nd, 4)
    # energy filters ascend; groups here descend (group 0 = highest energy)
    for k in ("nflux", "nflux_rel", "nheat", "nheat_local", "ntrit", "gflux", "gflux_rel", "gtot", "gheat"):
        o[k] = o[k][:, ::-1]
    o["nprod"] = o["nprod"][:, ::-1, ::-1]
    o["gsc"] = o["gsc"][:, ::-1, ::-1, :]
    o["gsec"] = o["gsec"][:, ::-1, ::-1]
    return o


def photon_ratios(r):
    nn, gg = ratio(np.ones_like(r["nflux"]), r["nflux"]), ratio(np.ones_like(r["gflux"]), r["gflux"])
    return dict(kerma_n=r["nheat"] * nn, kerma_local=r["nheat_local"] * nn, prod=r["nprod"] * nn[:, :, None],
                p_sigma_t=r["gtot"] * gg, p_kerma=r["gheat"] * gg,
                p_scat=r["gsc"] * gg[:, :, None, None], p_sec=r["gsec"] * gg[:, :, None])


def step_photon(cfg, out, a):
    NE, PE = openmc.mgxs.EnergyGroups(GS).group_edges, openmc.mgxs.EnergyGroups(PGS).group_edges
    G, P = len(NE) - 1, len(PE) - 1
    d = os.path.join(out, "photon")
    model, cells, _ = build(cfg, a.particles or 40000, a.batches or 25, photons=True)
    names = [k for k in NAMED if k in cells]
    domains = [cells[k] for k in names]
    tb = openmc.Tally(name="TBR"); tb.filters = [openmc.CellFilter([cells["channel"], cells["blanket"]])]; tb.scores = ["(n,Xt)"]
    h = openmc.Tally(name="heating"); h.filters = [openmc.CellFilter(domains)]; h.scores = ["heating"]
    model.tallies = openmc.Tallies([tb, h] + photon_tallies(domains, NE, PE))
    with openmc.StatePoint(model.run(cwd=os.path.join(d, "ce"), threads=THREADS)) as sp:
        des = photon_read(sp, len(domains), G, P)
        heat = sp.get_tally(name="heating")
        coupled = {names[i]: (float(heat.mean[i, 0, 0]), float(heat.std_dev[i, 0, 0])) for i in range(len(domains))}
        t = sp.get_tally(name="TBR")
        tbr = (float(t.mean.sum()), float(np.sqrt((t.std_dev ** 2).sum())))
        runtime = float(sp.runtime["total"])
    cr = photon_ratios(des)
    # fill: each material alone in a sphere, flat-lethargy neutron + photon sources
    mats = {}
    for n, dom in zip(names, domains):
        mats.setdefault(dom.fill.name, (dom.fill, []))[1].append(n)
    PEDGES = [1e3 * 10 ** k for k in range(5)] + [float(PE[-1])]
    fmats, fscale = [], []
    for mat, _ in mats.values():
        rho = mat.get_mass_density()
        if rho < FILL_RHO:
            mat = mat.clone(); mat.set_density("g/cm3", FILL_RHO)
        fmats.append(mat); fscale.append(min(1.0, rho / FILL_RHO))
    fcells, srcs = [], []
    for k, (mname, mat) in enumerate(zip(mats, fmats)):
        x0 = 400.0 * k
        fcells.append(openmc.Cell(name=f"fill_{mname}", fill=mat, region=-openmc.Sphere(x0=x0, r=50.0)))
        for part, E in (("neutron", FLAT_N), ("photon", PEDGES)):
            srcs.append(openmc.IndependentSource(space=openmc.stats.Point((x0, 0, 0)), angle=openmc.stats.Isotropic(),
                                                 energy=flat(E), strength=1.0, particle=part))
    reg = -openmc.Sphere(r=400.0 * len(fcells) + 500, boundary_type="vacuum")
    for c in fcells:
        reg = reg & ~c.region
    st = openmc.Settings(run_mode="fixed source", photon_transport=True, source=srcs,
                         particles=int(os.environ.get("FILL_PARTICLES", "50000")), batches=20)
    st.output = {"tallies": False}
    fm = openmc.Model(openmc.Geometry(fcells + [openmc.Cell(name="void", region=reg)]), openmc.Materials(fmats), st,
                      openmc.Tallies(photon_tallies(fcells, NE, PE)))
    with openmc.StatePoint(fm.run(cwd=os.path.join(d, "fill"), threads=THREADS)) as sp:
        fr = photon_ratios(photon_read(sp, len(fcells), G, P))
    fr = {k: x * np.asarray(fscale).reshape((-1,) + (1,) * (x.ndim - 1)) for k, x in fr.items()}
    # design constants where the design run sampled the group, the fill's elsewhere
    fidx = {n: list(mats).index(cells[n].fill.name) for n in names}
    nfilled, pfilled = {}, {}
    for i, n in enumerate(names):
        j = fidx[n]
        bad_n = des["nflux_rel"][i] > REL_MAX
        bad_p = (des["gflux_rel"][i] > REL_MAX) | (cr["p_sigma_t"][i] <= 0)
        for k in ("kerma_n", "kerma_local", "prod"):
            cr[k][i, bad_n] = fr[k][j, bad_n]
        for k in ("p_sigma_t", "p_kerma", "p_scat", "p_sec"):
            cr[k][i, bad_p] = fr[k][j, bad_p]
        nfilled[n], pfilled[n] = int(bad_n.sum()), int(bad_p.sum())
    np.savez_compressed(os.path.join(d, "photon.npz"), cells=np.array(names), neutron_edges=NE, photon_edges=PE, nmu=NMU,
                        **cr, ce_nflux=des["nflux"], ce_gflux=des["gflux"], ce_nheat_local=des["nheat_local"])
    E = ev_to_mw()
    res = {
        "histories": model.settings.particles * model.settings.batches, "runtime_s": runtime, "threads": THREADS, "TBR": tbr,
        "heating_MW": {n: [v[0] * E, v[1] * E] for n, v in coupled.items()},
        "heating_split_MW": {n: {"neutron": float(des["heat_split"][i, 0] * E), "photon": float(des["heat_split"][i, 1] * E),
                                 "electron": float(des["heat_split"][i, 2] * E), "positron": float(des["heat_split"][i, 3] * E)}
                             for i, n in enumerate(names)},
        "local_heating_MW": {n: float(des["nheat_local"][i].sum() * E) for i, n in enumerate(names)},
        "groups_filled": {"neutron": nfilled, "photon": pfilled},
    }
    json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


# ---- mg --------------------------------------------------------------------------------------
def step_mg(cfg, out, a):
    model, cells, _ = build(cfg, a.particles or 40000, a.batches or 25, photons=False)
    co = np.load(os.path.join(out, "coeffs.npz"))
    names = [str(c) for c in co["cells"]]
    mats = []
    for n in names:
        m = openmc.Material(name=f"mg_{n}"); m.set_density("macro", 1.0); m.add_macroscopic(f"cell_{n}")
        mats.append(m); cells[n].fill = m
    mg = openmc.Model(model.geometry, openmc.Materials(mats), model.settings)
    mg.materials.cross_sections = os.path.join(out, "mgxs.h5")
    mg.settings.energy_mode = "multi-group"
    edges = co["group_edges"]
    t = openmc.Tally(name="mgflux"); t.filters = [openmc.CellFilter([cells[n] for n in names]), openmc.EnergyFilter(edges)]
    t.scores = ["flux"]
    mg.tallies = openmc.Tallies([t])
    with openmc.StatePoint(mg.run(cwd=os.path.join(out, "mg"), threads=THREADS)) as sp:
        tt = sp.get_tally(name="mgflux")
        f = tt.get_values(scores=["flux"]).reshape(len(names), -1)[:, ::-1]
        fs = tt.get_values(scores=["flux"], value="std_dev").reshape(len(names), -1)[:, ::-1]
        runtime = float(sp.runtime["total"])
    E = ev_to_mw()
    sig_t, kerma = co["sig_tritium"], co["kerma"]
    breed = [names.index(k) for k in ("channel", "blanket")]
    res = {"histories": mg.settings.particles * mg.settings.batches, "runtime_s": runtime,
           "TBR": float(sum((f[i] * sig_t[i]).sum() for i in breed)),
           # batch s.d. of the group fluxes, propagated as if groups were independent (an estimate)
           "TBR_sd_est": float(np.sqrt(sum(((fs[i] * sig_t[i]) ** 2).sum() for i in breed))),
           "local_heating_MW": {n: float((f[i] * kerma[i]).sum() * E) for i, n in enumerate(names)},
           "flux_cm_per_src": {n: f[i].tolist() for i, n in enumerate(names)}}
    json.dump(res, open(os.path.join(out, "mg.json"), "w"))
    print(json.dumps({k: res[k] for k in ("histories", "runtime_s", "TBR", "local_heating_MW")}, indent=1))


# ---- export ----------------------------------------------------------------------------------
def step_export(cfg, out, a):
    """neutpack format 2 (neutpack.ts), as the ARC packs were made: weight out of a collision from
    the track-length absorption (--wout=absorption), and the deep cells (tank wall, shield, coil)
    take the fill run's constants in groups whose design-run flux has rel. s.d. > 0.2 (--resolve=0.2).
    Then the photon extension (export_photon), with the coupled run's heating as photon_factor."""
    packs = a.packs
    name = "example_VITAMIN-J-175_hist64"
    dst = os.path.join(packs, name)
    os.makedirs(dst, exist_ok=True)
    lib = openmc.MGXSLibrary.from_hdf5(os.path.join(out, "mgxs.h5"))
    co = np.load(os.path.join(out, "coeffs.npz"))
    flib = openmc.MGXSLibrary.from_hdf5(os.path.join(out, "fill", "mgxs.h5"))
    fco = np.load(os.path.join(out, "fill", "coeffs.npz"))
    fnames = [str(c) for c in fco["cells"]]
    cells = [str(c) for c in co["cells"]]
    G = lib.energy_groups.num_groups
    blobs, off = [], [0]

    def put(arr):
        x = np.ascontiguousarray(arr, dtype="<f4").ravel()
        blobs.append(x.tobytes())
        o = off[0]; off[0] += x.size
        return {"offset": o, "length": int(x.size)}
    man = {"format_version": 2, "groups": GS, "format": f"hist{NMU}", "G": G, "nmu": NMU,
           "group_edges_eV": [float(e) for e in co["group_edges"]], "cells": {}, "filled": {},
           "model": "StoneLab validation/neutron_example (EXAMPLE_BLANKET)", "params": cfg["params"],
           "export_flags": {"wout": "absorption", "resolve": 0.2}}
    damage = {}
    for i, n in enumerate(cells):
        xs = lib.get_by_name(f"cell_{n}")
        st = np.asarray(xs.total[0]).reshape(G).copy()
        ns = np.asarray(xs.scatter_matrix[0]).reshape(G, G, -1).copy()   # nu-scatter [G_in, G_out, mu]
        sa = np.asarray(xs.absorption[0]).reshape(G).copy()
        mm = np.asarray(xs.multiplicity_matrix[0]).reshape(G, G).copy()
        sig = {k: co[k][i].copy() for k in ("sig_tritium", "kerma", "sig_damage", "sig_he")}
        if n in fnames:
            f, fs = co["ce_flux"][i], co["ce_flux_sd"][i]
            bad = np.nonzero((f <= 0) | (fs > 0.2 * np.where(f > 0, f, 0)))[0]
            if len(bad):
                fx, fj = flib.get_by_name(f"cell_{n}"), fnames.index(n)
                st[bad] = np.asarray(fx.total[0]).reshape(G)[bad]
                ns[bad] = np.asarray(fx.scatter_matrix[0]).reshape(G, G, -1)[bad]
                sa[bad] = np.asarray(fx.absorption[0]).reshape(G)[bad]
                mm[bad] = np.asarray(fx.multiplicity_matrix[0]).reshape(G, G)[bad]
                for k in sig:
                    sig[k][bad] = fco[k][fj][bad]
                man["filled"][n] = int(len(bad))
        damage[n] = (sig["sig_damage"], sig["sig_he"])
        p0 = np.clip(ns.sum(axis=2), 0.0, None)
        w = np.clip(ns, 0.0, None)
        tot = w.sum(axis=2, keepdims=True)
        w = np.where(tot > 0, w / np.where(tot > 0, tot, 1), 1.0 / NMU)
        cdf = np.concatenate([np.zeros((G, G, 1)), np.cumsum(w, axis=2)], axis=2)
        cdf[:, :, -1] = 1.0
        nu_out = p0.sum(axis=1)
        plain = np.where(mm > 0, p0 / np.where(mm > 0, mm, 1.0), 0.0).sum(axis=1)
        nubar = np.where(plain > 0, nu_out / np.where(plain > 0, plain, 1.0), 1.0)
        target = np.clip(st - sa, 0.0, None) * nubar
        p0 = p0 * np.where(nu_out > 0, target / np.where(nu_out > 0, nu_out, 1.0), 0.0)[:, None]
        nu_out = p0.sum(axis=1)
        row_ptr, tr_g, tr_cdf, mu_rows = [0], [], [], []
        for g in range(G):
            nz = np.nonzero(p0[g] > 0)[0]
            if nu_out[g] > 0:
                c = np.cumsum(p0[g, nz]) / nu_out[g]; c[-1] = 1.0
                tr_g += nz.tolist(); tr_cdf += c.tolist(); mu_rows.append(cdf[g, nz])
            row_ptr.append(len(tr_g))
        man["cells"][n] = {"sigma_t": put(st), "nu_out": put(nu_out), "row_ptr": put(np.array(row_ptr)),
                           "tr_g": put(np.array(tr_g)), "tr_cdf": put(np.array(tr_cdf)),
                           "mu_cdf": put(np.concatenate(mu_rows) if mu_rows else np.zeros((0, NMU + 1))),
                           "sigma_tritium": put(sig["sig_tritium"]), "kerma": put(sig["kerma"])}
    # photon_factor: coupled n-gamma heating / local heating, from the photon step (local from ce)
    ph = json.load(open(os.path.join(out, "photon", "result.json")))
    ce = json.load(open(os.path.join(out, "ce.json")))
    for n in cells:
        local, coupled = ce["local_heating_MW"][n][0], ph["heating_MW"].get(n, [0, 0])[0]
        man["cells"][n]["photon_factor"] = coupled / local if local > 0.1 and coupled > 0 else 1.0
    data = b"".join(blobs)
    open(os.path.join(dst, "data.bin"), "wb").write(data)
    json.dump(man, open(os.path.join(dst, "manifest.json"), "w"), indent=1)
    print(f"wrote {dst}: {len(data) / 1e6:.2f} MB, filled {man['filled']}")
    export_photon(dst, man, data, os.path.join(out, "photon"))
    # damage sidecar (damage.ts parseDamageSidecar); layer averages only: no peak sectors
    S = neutrons_per_s(FUSION_MW)
    side = {"format_version": 1, "groups": GS, "G": G, "model": man["model"], "fusion_MW": FUSION_MW,
            "note": "peak factors not computed (layer averages only): vv_in_peak_* = 1",
            "vv_in_peak_over_avg": 1.0, "vv_in_peak_over_avg_He": 1.0, "vv_in_peak_sector_deg": [0, 360],
            "vv_in_plasma_side_over_avg": 1.0, "cells": {}, "ce": {}, "neutrons_per_s": S}
    mats = {n: c.fill for n, c in build(cfg)[1].items() if c.fill is not None}
    for n in cells:
        m = mats[n]
        side["cells"][n] = {"sig_damage": damage[n][0].tolist(), "sig_he": damage[n][1].tolist(),
                            "atom_density": sum(m.get_nuclide_atom_densities().values()) * 1e24, "Ed_eV": ED_EV.get(m.name, 0.0)}
    for k, r in ce["damage"].items():
        side["ce"][k] = {x: r[x] for x in ("dpa_per_FPY", "He_appm_per_FPY", "volume_cm3") if x in r}
    json.dump(side, open(os.path.join(out, "damage_sidecar.json"), "w"))


def export_photon(src_dir, man, data, run_dir):
    """Append the photon extension (neutpack.ts PhotonExt) -> <pack>_ng."""
    out = src_dir + "_ng"
    os.makedirs(out, exist_ok=True)
    man = json.loads(json.dumps(man))
    off = [len(data) // 4]
    blobs = [data]
    ph = np.load(os.path.join(run_dir, "photon.npz"))
    res = json.load(open(os.path.join(run_dir, "result.json")))
    G, P = man["G"], ph["p_sigma_t"].shape[1]
    assert np.allclose(ph["neutron_edges"], man["group_edges_eV"])

    def put(arr):
        x = np.ascontiguousarray(arr, dtype="<f4").ravel()
        blobs.append(x.tobytes())
        o = off[0]; off[0] += x.size
        return {"offset": o, "length": int(x.size)}

    def sparse_rows(mat, wmu=None):
        tot = mat.sum(axis=1)
        rp, idx, cdf, mus = [0], [], [], []
        for g in range(mat.shape[0]):
            nz = np.nonzero(mat[g] > 0)[0]
            if tot[g] > 0 and len(nz):
                c = np.cumsum(mat[g, nz]) / tot[g]; c[-1] = 1.0
                idx += nz.tolist(); cdf += c.tolist()
                if wmu is not None:
                    mus.append(wmu[g, nz])
            rp.append(len(idx))
        return np.array(rp), np.array(idx), np.array(cdf), (np.concatenate(mus) if mus else np.zeros((0, NMU + 1)))
    names = [str(c) for c in ph["cells"]]
    pop = (ph["prod"].sum(axis=(0, 1)) > 0) | (ph["p_sec"].sum(axis=(0, 1)) > 0) | (ph["p_scat"].sum(axis=(0, 1, 3)) > 0)
    cells = {}
    for n in man["cells"]:
        i = names.index(n)
        hole = np.nonzero(pop & (ph["p_sigma_t"][i] <= 0))[0]
        if len(hole):
            raise SystemExit(f"cell {n}: photon groups {hole.tolist()} are populated but have sigma_t = 0")
        prod = np.clip(ph["prod"][i], 0, None)
        prp, ph_h, ph_cdf, _ = sparse_rows(prod)
        w = np.clip(ph["p_scat"][i], 0, None) + np.clip(ph["p_sec"][i], 0, None)[:, :, None] / NMU   # secondaries isotropic
        T = w.sum(axis=2)
        tw = np.where(T[:, :, None] > 0, w / np.where(T[:, :, None] > 0, T[:, :, None], 1), 1.0 / NMU)
        mcdf = np.concatenate([np.zeros((P, P, 1)), np.cumsum(tw, axis=2)], axis=2)
        mcdf[:, :, -1] = 1.0
        rp, tg, tc, mu = sparse_rows(T, mcdf)
        cells[n] = {"kerma_n": put(ph["kerma_n"][i]), "prod_yield": put(prod.sum(axis=1)),
                    "prod_row_ptr": put(prp), "prod_h": put(ph_h), "prod_cdf": put(ph_cdf),
                    "sigma_t": put(ph["p_sigma_t"][i]), "nu_out": put(T.sum(axis=1)), "row_ptr": put(rp), "tr_g": put(tg),
                    "tr_cdf": put(tc), "mu_cdf": put(mu), "kerma": put(ph["p_kerma"][i])}
    man["photon"] = {"version": 1, "groups": PGS, "P": int(P), "nmu": NMU, "group_edges_eV": [float(e) for e in ph["photon_edges"]],
                     "source": "example photon run", "ce": {"heating_MW": res["heating_MW"], "TBR": res["TBR"]}, "cells": cells}
    open(os.path.join(out, "data.bin"), "wb").write(b"".join(blobs))
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"wrote {out}: {P} photon groups")


# ---- points ----------------------------------------------------------------------------------
def step_points(cfg, out, a):
    model, cells, _ = build(cfg)
    name_of = {c.id: k for k, c in cells.items()}
    p, c = cfg["params"], cfg["boxes"]["coil"]
    N = a.particles or 20000
    rng = np.random.default_rng(7)
    ext = p["a"] + 25
    R = np.concatenate([rng.uniform(1, c["rmax"] + 20, N // 2), rng.uniform(p["R0"] - ext, p["R0"] + ext, N // 2)])
    Z = np.concatenate([rng.uniform(c["zmin"] - 20, c["zmax"] + 20, N // 2), rng.uniform(-p["kappa"] * ext, p["kappa"] * ext, N // 2)])
    cell = []
    for r, z in zip(R, Z):
        found = model.geometry.find((float(r), 0.0, float(z)))
        cell.append(name_of[found[-1].id] if found else "outside")
    json.dump({"params": p, "R": R.tolist(), "Z": Z.tolist(), "cell": cell}, open(os.path.join(out, "geom_points.json"), "w"))


# ---- summary ---------------------------------------------------------------------------------
def step_summary(cfg, out, a):
    """The committed fixture: everything the TypeScript checks compare against, per source neutron
    where it is a transport result, plus MW at FUSION_MW."""
    ce = json.load(open(os.path.join(out, "ce.json")))
    ph = json.load(open(os.path.join(out, "photon", "result.json")))
    mg = json.load(open(os.path.join(out, "mg.json"))) if os.path.exists(os.path.join(out, "mg.json")) else None
    r6 = lambda x: float(f"{x:.6g}")
    fx = {
        "about": "OpenMC (ENDF/B-VIII.0, v%s) runs of StoneLab's example blanket, validation/neutron_example/run.py" % openmc.__version__,
        "params": cfg["params"], "fusion_MW": FUSION_MW, "neutrons_per_s": neutrons_per_s(FUSION_MW),
        "source_rings": len(cfg["source"]["R"]),
        "group_edges_eV": ce["group_edges_eV"],
        "ce": {"histories": ce["histories"], "runtime_s": ce["runtime_s"], "threads": ce["threads"],
               "TBR": ce["TBR"], "TBR_by_cell": {k: r6(v) for k, v in ce["TBR_by_cell"].items()},
               "local_heating_MW": {k: [r6(x) for x in v] for k, v in ce["local_heating_MW"].items()},
               "flux_cm_per_src": {k: [r6(x) for x in v] for k, v in ce["flux_cm_per_src"].items()},
               "flux_rel_sd": {k: [r6(x) for x in v] for k, v in ce["flux_rel_sd"].items()},
               "tf_face": {k: [r6(x) for x in v] for k, v in ce["tf_face"].items()},
               "damage": ce["damage"]},
        "coupled": {"histories": ph["histories"], "runtime_s": ph["runtime_s"], "threads": ph["threads"], "TBR": ph["TBR"],
                    "heating_MW": ph["heating_MW"], "local_heating_MW": ph["local_heating_MW"],
                    "heating_split_MW": ph["heating_split_MW"]},
    }
    if mg:
        fx["mg"] = {"histories": mg["histories"], "runtime_s": mg["runtime_s"], "TBR": mg["TBR"], "TBR_sd_est": mg["TBR_sd_est"],
                    "local_heating_MW": mg["local_heating_MW"]}
    dst = a.fixture
    json.dump(fx, open(dst, "w"), indent=1)
    print(f"wrote {dst}: {os.path.getsize(dst) / 1e3:.0f} kB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ce", "fill", "photon", "mg", "export", "points", "summary"])
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--packs", help="neutpack root (export)")
    ap.add_argument("--fixture", help="fixture path (summary)")
    ap.add_argument("--particles", type=int)
    ap.add_argument("--batches", type=int)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    globals()[f"step_{a.step}"](load_params(a.params), a.out, a)
