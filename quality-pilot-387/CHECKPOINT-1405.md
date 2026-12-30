# CP1405 — Static clearance on the short walking path

Run clearance_1405.py on the fresh private CP1401 Blender sector with
--disable-autoexec --python-exit-code 1. It applies the CP1403 geometry
without needing the skyline imagery. Re-sample the path over the changed
paving. Use a vertical capsule of radius 300 mm from 50 to 1850 mm above
the path. At 241 positions and 25 heights, pad the nearest-surface test
to 336.46 mm (rounded up here) to cover the intervals between samples.

6,025 probes, 24 candidate objects, zero conflicts on the 12.714 m path.
A temporary 40 mm cube between stations 24 and 25 triggered the expected
conflict and was removed. This checks evaluated mesh and curve surfaces
in this sector. It does not check solid containment, instances, animated
obstacles, foot placement, runtime collisions or paths outside this strip.
