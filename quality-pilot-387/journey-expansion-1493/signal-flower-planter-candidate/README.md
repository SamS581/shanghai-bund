# Signal Tower lower plaza: eight actual red-flower/white-vessel modules

## Integration
- signal-flower-row-geometry-v1-private.npz and signal-flower-row-geometry-v1-public.json.
- NPZ V local X,Y,Z; Blender=(X,-Z,Y), F triangle indices, M material index, per-corner UV. JSON contains named physical materials. No image texture dependencies.
- 165,268 triangles, 1,441 individual shaped red flower heads (multiple petal rings) and 896 individual leaves, with physically modeled white vessel taper, recessed stacked chevron motifs, rim, soil and low dark feet. No opaque broad vegetation.
- Eight consecutive visibly observed centers, 9.70m center-to-center. No extrapolation of additional repeated planters. The terminal gap near bollards and stair remains clear; no inferred access restriction or collider added.
- Footprint separation between adjacent modules remains positive (0.026–0.227m). Terminal shell silhouette fit length1.254m, width0.704m, height0.577m, median normalized image-edge absolute residual1.41px in four train views (approximate silhouette box, tapered bottom prior). Exact shell material, floral species, recess cross-section and black foot depth not measured. Source-confirmed form approximated with physical geometry, not literal photogrammetric mesh.
- Clearance audit planter-clearance-audit-public.json includes conservative 0.10m extra each edge: nearest actual calibrated upper camera trajectory ~21.96m, source-constrained stair opening boundary ~11.22m, mapped candidate walk centerline ~17.57m. This is 2D geometry checking, not verified collision envelope or lower route certification.
- Ground below black feet not directly measured. White shell bottom elevation is source-constrained, black foot/ground depth inferred. Verify contact in actual scene. The row is near road-side plaza boundary, and user-visible geometry should not be shifted to fit generic ground without independent source evidence.

## Evidence
- Five initial flower cap centers fit common straight row pitch1.375m, training median3.12px at focal1100/1080x720. Terminal shell upper lip and two visible body top edges fit median1.40/1.96px. Lower white body edge fit from separate source feature clicks; additional three pot bottoms fit with moderate errors. Flower crown and shell placements remain source-informed approximate geometry.
- Additional centers k5–7 independently localized from five training photographs. Separate refined camera63 errors1.15–4.59px; frame64 red-mound assignment ambiguous/large (~37–40px), not used for selection. Source confirms repeated row, but extra modules k8–9 exploratory center fits remain unselected due likely occlusions/uncertain body geometry.
- Whole-photo reserve tests independently excluded from training/selection: 87 four visible flower-center marks raw median6.22px, 92 four marks5.71px, 97 eight marks12.15px. Registered provider reserve poses unrefined. Translation-removed diagnostic0.73/2.17/5.15px is not independent absolute placement. Remaining reserves have foreground foliage occlusion.
- Source palette sampled from actual red and white areas in four training sources; red sRGB median [0.247,0.086,0.129], white [0.635,0.647,0.694]. Dusk photographic color not material albedo. Physical materials are explicitly approximate neutral white and crimson-red petals, variation chosen to reproduce observed appearance under intended lighting. Do not claim exact botanical identification.

## Reproduction
Run planter_crops.py, initial_fit.py, fit_planters.py, regular_row.py, fit_base_row.py, fit_body.py, row_overlay.py, extra_modules.py, extra_base.py, whole_row.py, validate_row.py, palette.py, build_planters.py, clearance_audit.py.
One BLAS/OpenMP thread. Requires source captures and refined existing camera data. No Blender, shared scene edits, upload or commits performed.
Source day/time: 2026-11-20 Mapillary andreymaznyak imagery, CC BY-SA 4.0; map route © OpenStreetMap contributors ODbL 1.0. Raw/derived source photos and reserve crops remain private; no source imagery embedded in geometry. The material palette aggregate alone is shared.
