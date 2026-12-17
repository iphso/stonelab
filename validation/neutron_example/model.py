"""OpenMC model of StoneLab's example immersion blanket (packages/physics/src/neutron EXAMPLE_BLANKET).

The geometry is the construction BlanketGeometry (geometry.ts) implements, built from the TypeScript
defaults themselves: scripts/neutron/example-params.ts writes params.json (the radial build, the box
extents BlanketGeometry derives from it, and the DT source rings plasmaRings() samples), and this model
reads it, so the two cannot drift. A test (test/neutron/example-openmc.test.ts) fails when the stored
OpenMC results were made with other parameters than the current EXAMPLE_BLANKET.

  plasma (void) inside a 96-vertex Miller-D first-wall polygon;
  VV layers as successive mitred offsets of it: fw (W) | vv_in (Inconel 718) | channel (FLiBe) |
  be (Be) | vv_out (Inconel 718);
  a squared FLiBe tank (box from a 720-point Miller sample of the first wall plus the VV), its
  Inconel wall, a TiH2 shield box and a steel/Cu coil-pack box; a vacuum sphere outside.

Materials (generic, not any device's): W 19.3 g/cc; Inconel 718 8.19 g/cc; FLiBe (2LiF-BeF2) 1.94 g/cc,
90% Li-6; Be 1.85 g/cc; TiH2 3.75 g/cc; coil pack = smeared steel + Cu + REBCO, 7.9 g/cc.
Source: 14.08 MeV, isotropic, on the rings of params.json with their weights (per source neutron).
"""
import json

import numpy as np
import openmc

# region -> material role; the same names as the neutpack cells and DEFAULT_FILL (reference.ts)
LAYERS = ("fw", "vv_in", "channel", "be", "vv_out")
NAMED = ("fw", "vv_in", "channel", "be", "vv_out", "blanket", "tank", "shield", "coil")
LI6_PCT = 90.0
# NRT displacement energies (ASTM E693-style), by material name
ED_EV = {"inconel718": 40.0, "tungsten": 90.0, "beryllium": 31.0, "coil": 40.0}
MEV = 1.602176634e-13


def load_params(path):
    with open(path) as f:
        cfg = json.load(f)
    cfg["params"] = {k: float(v) for k, v in cfg["params"].items()}
    return cfg


def materials():
    W = openmc.Material(name="tungsten"); W.add_element("W", 1.0); W.set_density("g/cm3", 19.3)
    inc = openmc.Material(name="inconel718")
    for el, wt in [("Ni", 52.5), ("Cr", 19.0), ("Fe", 18.5), ("Nb", 5.1), ("Mo", 3.05), ("Ti", 0.9),
                   ("Al", 0.5), ("Co", 0.47), ("C", 0.04), ("Mn", 0.18), ("Si", 0.18)]:
        inc.add_element(el, wt, "wo")
    inc.set_density("g/cm3", 8.19)
    flibe = openmc.Material(name="flibe")
    flibe.add_elements_from_formula("F4Li2Be", enrichment_target="Li6", enrichment_type="ao", enrichment=LI6_PCT)
    flibe.set_density("g/cm3", 1.94)
    be = openmc.Material(name="beryllium"); be.add_element("Be", 1.0); be.set_density("g/cm3", 1.85)
    tih2 = openmc.Material(name="TiH2"); tih2.add_elements_from_formula("TiH2"); tih2.set_density("g/cm3", 3.75)
    coil = openmc.Material(name="coil")
    for el, wt in [("Fe", 50.0), ("Cr", 12.0), ("Ni", 8.0), ("Cu", 25.0), ("Mn", 1.5), ("Mo", 1.5),
                   ("Y", 0.5), ("Ba", 1.0), ("Gd", 0.5)]:
        coil.add_element(el, wt, "wo")
    coil.set_density("g/cm3", 7.9)
    return {"fw": W, "vv_in": inc, "channel": flibe, "be": be, "vv_out": inc, "blanket": flibe,
            "tank": inc, "shield": tih2, "coil": coil}


def miller(R0, a, kappa, delta, n=96):
    t = 2 * np.pi * np.arange(n) / n
    return np.column_stack([R0 + a * np.cos(t + np.arcsin(delta) * np.sin(t)), kappa * a * np.sin(t)])


def rz_box(b):
    return (+openmc.ZCylinder(r=b["rmin"]) & -openmc.ZCylinder(r=b["rmax"])
            & +openmc.ZPlane(b["zmin"]) & -openmc.ZPlane(b["zmax"]))


def boxes(p):
    """The box extents, recomputed exactly as BlanketGeometry does (checked against params.json)."""
    pts = miller(p["R0"], p["a"], p["kappa"], p["delta"], 720)
    vv = sum(p[f"{k}_cm"] for k in LAYERS)
    bl = dict(rmin=pts[:, 0].min() - vv - p["blanket_in_cm"], rmax=pts[:, 0].max() + vv + p["blanket_out_cm"])
    bz = pts[:, 1].max() + vv + p["blanket_vert_cm"]
    bl.update(zmin=-bz, zmax=bz)
    tk = p["tank_cm"]
    tank = dict(rmin=bl["rmin"] - tk, rmax=bl["rmax"] + tk, zmin=bl["zmin"] - tk, zmax=bl["zmax"] + tk)
    sh = dict(rmin=tank["rmin"] - p["shield_in_cm"], rmax=tank["rmax"] + p["shield_out_cm"],
              zmin=tank["zmin"] - p["shield_vert_cm"], zmax=tank["zmax"] + p["shield_vert_cm"])
    c = p["coil_cm"]
    coil = dict(rmin=max(1.0, sh["rmin"] - c), rmax=sh["rmax"] + c, zmin=sh["zmin"] - c, zmax=sh["zmax"] + c)
    return {"blanket": bl, "tank": tank, "shield": sh, "coil": coil}


def source(cfg):
    s = cfg["source"]
    out = []
    for R, Z, w in zip(s["R"], s["Z"], s["w"]):
        src = openmc.IndependentSource()
        src.space = openmc.stats.CylindricalIndependent(openmc.stats.Discrete([R], [1.0]), openmc.stats.Uniform(0, 2 * np.pi),
                                                        openmc.stats.Discrete([Z], [1.0]))
        src.angle = openmc.stats.Isotropic()
        src.energy = openmc.stats.Discrete([s["energy_eV"]], [1.0])
        src.strength = w
        out.append(src)
    tot = sum(x.strength for x in out)
    for x in out:   # weights per source neutron
        x.strength /= tot
    return out


def build(cfg, particles=20000, batches=50, photons=False):
    """(model, cells by name, VV offset polygons); model has no tallies."""
    p = cfg["params"]
    bx = boxes(p)
    for k, b in bx.items():
        for e in b:
            assert abs(b[e] - cfg["boxes"][k][e]) < 1e-6, f"{k}.{e}: {b[e]} here, {cfg['boxes'][k][e]} in params.json"
    mats = materials()
    polys = [openmc.model.Polygon(miller(p["R0"], p["a"], p["kappa"], p["delta"]), basis="rz")]
    for k in LAYERS:
        polys.append(polys[-1].offset(p[f"{k}_cm"]))
    cells = {"plasma": openmc.Cell(name="plasma", region=-polys[0])}
    for i, k in enumerate(LAYERS):
        if p[f"{k}_cm"] > 0:
            cells[k] = openmc.Cell(name=k, fill=mats[k], region=+polys[i] & -polys[i + 1])
    blanket, tank, shield, coil = (rz_box(bx[k]) for k in ("blanket", "tank", "shield", "coil"))
    cells["blanket"] = openmc.Cell(name="blanket", fill=mats["blanket"], region=blanket & +polys[-1])
    cells["tank"] = openmc.Cell(name="tank", fill=mats["tank"], region=tank & ~blanket)
    cells["shield"] = openmc.Cell(name="shield", fill=mats["shield"], region=shield & ~tank)
    cells["coil"] = openmc.Cell(name="coil", fill=mats["coil"], region=coil & ~shield)
    c = bx["coil"]
    bound = openmc.Sphere(r=float(np.ceil(np.hypot(c["rmax"], c["zmax"]) + 100)), boundary_type="vacuum")
    cells["void"] = openmc.Cell(name="void", region=-bound & ~coil)
    st = openmc.Settings()
    st.run_mode = "fixed source"
    st.particles, st.batches = particles, batches
    st.photon_transport = photons
    st.source = source(cfg)
    st.output = {"tallies": False}
    uniq = {id(m): m for m in mats.values()}
    model = openmc.Model(openmc.Geometry(list(cells.values())), openmc.Materials(uniq.values()), st)
    return model, cells, polys


def weight_windows(cfg, lb_in=0.25, efold_cm=12.0, h=5.0):
    """Static neutron weight windows outside the tank box: lower bound lb_in inside it, falling as
    exp(-d / efold) with the distance d outside (~ the fast-flux e-folding length through TiH2 + coil),
    so the tank wall, shield and coil constants come from a converged in-situ spectrum. Inside the
    box the bound sits below the analog weight 1: nothing there changes."""
    bx = cfg["boxes"]
    t, c = bx["tank"], bx["coil"]
    rg, zg = np.arange(0.0, c["rmax"] + h, h), np.arange(c["zmin"] - h, c["zmax"] + h, h)
    R, Z = np.meshgrid(0.5 * (rg[1:] + rg[:-1]), 0.5 * (zg[1:] + zg[:-1]), indexing="ij")
    d = np.maximum.reduce([t["rmin"] - R, R - t["rmax"], Z - t["zmax"], t["zmin"] - Z, np.zeros_like(R)])
    lb = np.maximum(lb_in * np.exp(-d / efold_cm), 1e-9)[:, None, :, None]
    mesh = openmc.CylindricalMesh(r_grid=rg, phi_grid=[0, 2 * np.pi], z_grid=zg)
    return openmc.WeightWindows(mesh, lb, upper_bound_ratio=5.0, particle_type="neutron")


def tf_face_mesh(cfg):
    """StoneLab's TF-face tally volume (gpu.ts): the coil's inboard leg, its plasma-facing TF_FACE_CM,
    |Z| < TF_HALF_H_CM."""
    r1 = cfg["boxes"]["shield"]["rmin"]
    f = cfg["tf_face"]
    return openmc.CylindricalMesh(r_grid=[r1 - f["cm"], r1], phi_grid=[0, 2 * np.pi], z_grid=[-f["half_h_cm"], f["half_h_cm"]])


def neutrons_per_s(fusion_mw):
    return fusion_mw * 1e6 / (17.59 * MEV)
