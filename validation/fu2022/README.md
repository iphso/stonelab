# Fu et al. (2022): needle-cylinder ESP data

H. Fu, Y. Xu, Z. Liu, K. Yan, *Separations* 9 (2022) 169: a water-cooled needle-cylinder electrostatic
precipitator, negative corona, 70-80 C humid inlet with fog. `extract_data.py` builds `data.json` from the
paper: the V-I curves (Fig. 6, three humidities), the collection increments over 0 kV (Fig. 7), the 0 kV
wall catch, the geometry, and the onset / breakdown points.

Used by `validation/corona_onset` (the negative needle-cylinder onset points) and
`validation/wall_transfer` (the 0 kV cooled-wall case).

`run.py` / `report.py` (results.md, results.json) model the needle cell with StoneLab's generic
primitives only (stonelab.ehd_particles.NeedlePlaneCell for the V-I, SpikedRodSection for the collection
march), no device tier settings: blind V-I at RH 7/50/90 % (Fig. 6), the onsets, the currents during the
collection runs (Eq. 3), and the collection increments (Fig. 7) with the unreported fog scanned.
`tests/test_fu2022_needle.py` guards the headline V-I and onset numbers on a coarse grid.

    WCK_THREADS=2 python3 run.py [vi|coll|report|all] --workers 6     # ~1.5 h + collection on 6 workers

The 0 kV cooled-wall catch is `validation/wall_transfer`'s; a device-based run with a specific collector
configuration and its tier settings is kept with that configuration, outside StoneLab.
