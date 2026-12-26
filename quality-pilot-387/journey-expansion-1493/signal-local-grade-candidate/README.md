# Lower Signal plaza grade and visible upper stair-flight evidence

## Selected independent candidates (not navigation certified)
1. local-grade-geometry-v1-private.npz + local-grade-geometry-v1-public.json + grade-local-dusk-private.png
   - Sloped plane only inside 45.50 m² convex hull of ten static pavement points plus independently fitted tree pit; grade Y=−6.387…−6.219. X/Z slopes −1.20%/−0.587%; source landmark plane residual RMS about2.55cm. Nearby prior bin-base Y−6.579 inconsistent with plane Y−6.269 at bin location. No qualified stereo road/sidewalk records in target ROI. Bench reference Y−6.263 yields seat height0.398m (candidate ground at bench edge). 
   - Geometric base is continuous only in hull. 20.63 m² source-supported texture, two disjoint training-group median normalized RGB error .0261; disjoint source validation frame58 error .160 (poor, includes occlusion), no photometric improvement claim. Alpha indicates supported source appearance and opaque fallback otherwise.
   - Must REPLACE overlapping old flat patch rather than stack above it. New grade is 0.19–0.36m above old flat patch. Do not create unsupported seam ramps or claim passage beyond hull.
   - Whole reserve reprojection: 87 ten marks raw median13.42px; 92 four marks raw19.55px; translation-removed diagnostic3.14/2.87px. Provider reserve camera poses not refined; this does not prove surveyed absolute height.

2. upper-stair-visible-geometry-v1-private.npz + upper-stair-visible-geometry-v1-public.json
   - Actual source intensity-ridge extraction on upper flight: 11 observed nosings, 10 contiguous model intervals. Fixed prior measured guard axis avoids poorly constrained yaw fit that hit boundary. Run0.228m, rise0.157m, longitudinal extent2.278m, conservative interior width2.8m. First/last noses Y−2.836 / −4.403. Source top differs earlier curb-base elevation −2.950 by 0.114m.
   - Refined train ridge fit median0.28px and disjoint refined frame64 median1.82px. True whole reserves: frame87 four ridge matches raw median1.07px; frame92 eleven raw median7.76px, translation-removed diagnostics0.32 /0.20px. No pose correction or geometry changed from reserve evidence.
   - This is open tread and riser surface geometry inside previously measured opening, 62 triangles. Dark stone and pale nose strips inferred from source appearance, no photo atlas. No unknown lower staircase or landing; last exposed model nose does not prove endpoint or path continuity. DO NOT ENABLE navigation, certify seamless approach, or cut upper deck without independent scene test.

Mesh schema V local X,Y,Z, Blender=(X,-Z,Y), F triangles, M per triangle material, UV corners. JSON material table local per mesh. No Blender/shared scene edits or commit/upload.

## Access audit
continuity-audit-public.json: Shanghai official 2009 project document described 2,566m² plaza around Signal Tower and three continuous longitudinal pedestrian levels, with older planning document describing multi-level spaces and ramps. This is design intent, not exact as-built 2026 route. OSM mapped footway909084827, ferry loop914661627, westward crossing745201532; parking entrance178412241 service way; nearby underground traffic lanes tagged explicitly foot=no. Do not infer route through parking/road/tunnel from map.
Source visibly shows real pedestrian use, but near rail/side wall and crowds block lower stair foot. Two separate lower plaza features near north end fit Y−5.960 / −5.575 (not actual stair foot); this confirms lower plaza grade varies, not a globally constant surface. No path chosen or created from these isolated anchors.

## Reproduction
grade_crops.py, fit_grade.py, audit_depth.py, bake_grade.py, grade_whole.py, validate_grade.py; stair_crops.py, overlay_stair.py, fit_stair.py, fit_width.py, stair_whole_check.py, validate_stair.py, build_upper_steps.py; fit_landing_corners.py, continuity_audit.py.
Use one BLAS/OpenMP thread. Inputs are the previously registered training panoramas and existing map. Photo derivatives and source crops private pending publication/licensing policy.
© OpenStreetMap contributors ODbL 1.0; Mapillary / andreymaznyak 2026-11-20, CC BY-SA 4.0; source URLs retained in continuity-audit-public.json. No third-party webpage photos reused.
