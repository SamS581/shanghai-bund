# Dongjin berth connection prototype (geometry-only)

Reproduce in place with `python build.py && python test_transitions.py`.
Dependencies: Python 3 and NumPy; the existing public map plan, OSM XML, and
CP744 Ferry11 public metadata in the parent directory. No network or media
downloads, Blender, or engine required. OSM plan geometry is attributed to
OpenStreetMap contributors, ODbL (https://www.openstreetmap.org/copyright).
Do not treat the 2026 replacements as surveyed: actual freeboard, ramps,
widths, gating arrangement, steelwork and vertical position remain unknown.

The six OBJ examples represent independently authored geometry in the shared
X-east/Y-up/Z-south metric frame, with neutral water at synthetic Y=0. To fit
the actual world, register both synthetic shore hinge elevations and the water
datum with actual source-corroborated elevations first. The map stop anchors
are exact to the project's OSM frame, **not** GPS-sampled 2026 berth geometry.
Review report.json for proper rigid ferry origin and basis. Existing CP744
candidate opens at positive local X: X=13.4 m at the boarding plate, X=9.5 m
inside the aisle. Do not reverse its local axes.

The test validates centerline and lateral footprint support at ±0.675 m,
constant-length bridge slope and sliding overlap, and conditional route
state transitions over a synthetic tide envelope. It is not a vessel interior
collision check, a measured water-level model, a complete ferry pilot, an
accessibility certification, or a claim of realistic visual appearance.
Dongfu night, real docking maneuvers, gangway/berth current dimensions and
lighting still require separate evidence.
