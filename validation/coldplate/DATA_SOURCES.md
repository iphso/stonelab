# Public validation data for the cold-plate solver: what exists and where

Survey 2026-12-06 (search for turbulent and transitional cases beyond the rungs in BASELINE.md).
"Verified" = fetched from this machine (HTTP 200, expected content). Cite the papers; licences as
stated by the hosts.

## In use

| Rung | Case | Data |
|---|---|---|
| 14-15 | Boutin et al. HEFAT 2016, 15-channel Z manifold (PIV) | `boutin_2016/` (digitized) |
| 16 | Driver & Seegmiller turbulent backward-facing step (NASA TMR 2DBFS) | `bfs_driver/`; TMR grids: nasa.gov/wp-content/uploads/2026/02/backstep-grids.zip (62 MB, all levels) |
| 17 | Ames et al. staggered pin-fin array, Re_D 3k/10k/30k (ERCOFTAC KBwiki UFR 4-18) | `pinfin_ames/` |
| 20 | Round impinging jet, Baughn et al. 1992 Nu / Cooper et al. 1993 velocity (ERCOFTAC case 025), Re 23 000, H/D 2 and 6 | `impinging_jet/` (`data/`) |
| 19 | Pirozzoli et al. square-duct DNS, Re*_tau 150-1055 (CC BY 4.0) | `square_duct/` (fetch URLs in its README) |
| 21 | Taylor, Whitelaw & Yianneskis 90° square bend (NASA CR-3367), laminar Re 790 and turbulent Re 40 000 | `bend90/` (`data/`, Tables I-III transcribed) |

## Candidates, ranked for this solver

1. *(now rung 20)* **Round impinging jet**, Cooper et al. 1993 flow / Baughn et al. 1992 heat transfer (ERCOFTAC
   Classic Collection case 025). Re 23k and 70k, H/D 2 and 6, air, fully developed pipe jet onto a
   uniform-flux plate. Nu(r/D) to r/D 5 plus U, u'u', v'v', u'v' profiles. Uncertainty: U +-2%,
   stresses +-4-9%, Nu +-2.4% (Baughn & Shimizu). Verified:
   `http://cfd.mace.manchester.ac.uk/ercoftac/lib/exe/fetch.php?media=cdata:case025:ij-allfiles.zip`
   (44 kB; http only). Quirk: the header of `ij6lr-nuss.dat` says H/D 2, Re 70000; the values are
   H/D 6, Re 23000. SST over-predicts stagnation Nu here (known), so it measures the stagnation
   anomaly that Kato-Launder targets.
2. *(now rung 19)* **Square / rectangular duct DNS** (secondary flow, friction, aspect-ratio trend):
   Pirozzoli, Modesti et al. (JFM 2018), Re_tau 150-2000, CC BY 4.0,
   https://newton.dma.uniroma1.it/square_duct/ (verified); Vinuesa et al. (KTH) aspect ratios 1-10
   at Re_tau 180/360, https://www.mech.kth.se/~rvinuesa/DuctData/index.html (verified); Pinelli,
   Uhlmann et al. (KIT) Re_b 1100-3500, the transitional range, https://www.iwu.kit.edu/nfm/dns_data/duct/.
   Linear SST has no corner secondary flow; these document that and test friction in duct channels.
3. *(now rung 21)* **Square 90-degree bend**, Taylor, Whitelaw & Yianneskis, NASA CR-3367 (1981): LDV at Re 790
   (laminar) and 40 000 (turbulent), same geometry, water; tables in the report (OCR text layer).
   https://ntrs.nasa.gov/api/citations/19810007898/downloads/19810007898.pdf (verified, 2 MB).
4. **Square 180-degree U-bend**, Chang / Choi et al. (ERCOFTAC case 006), Re 56 690, air: U, V, W and
   all Reynolds stresses at 5 stations plus a developed inlet profile; no pressure loss; uncertainty
   unpublished. `...fetch.php?media=cdata:case006:sqd-allfiles.zip` (verified, 37 kB).
5. **Ribbed channels**: Ruck & Arbeiter, Exp. Fluids 2021, one-sided ribbed square channel LDA,
   CC BY-NC-SA, doi:10.5445/IR/1000137380 (file link not resolved; browser download); ERCOFTAC case
   052 (Fujita, ribbed square and 2:1 ducts, Re 65k, `dsrw-allfiles.zip`, verified). Velocity only.

## Looked for, not found as open numbers

- Turbulent U/Z manifolds with measured per-channel flow and full geometry: none beyond Boutin.
  Shantia & Streicher 2022 (Data in Brief, CC BY) measured only the total pressure drop; the USU
  plenum-to-plenum dataset (doi:10.26078/cad3-j806) is low-Re buoyant air. Bajura & Jones 1976,
  Wang 2011 and similar have plots only.
- Rib and cube heat transfer (Casarsa & Arts, Rau et al., Meinders & Hanjalic): no public files.
- Validated open OpenFOAM manifold or cold-plate cases: none (small personal repositories only).
