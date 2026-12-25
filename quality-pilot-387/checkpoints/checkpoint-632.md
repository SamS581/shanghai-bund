# Checkpoint 632 — Native facade validation and endpoint source geometry

Two independent actual 900×750 dusk renders of native Peace Hotel front wall candidate (1027) against existing physical scene:
- −139 m: fixed body ROI mean RGB error 0.0971854 → 0.0455671 (53.1% improvement); full image 0.133185 → 0.129671.
- −83 m: fixed body ROI 0.0826131 → 0.0906197 (9.7% regression); whole image 0.123160 → 0.123368.
Mixed outcome; do not select this candidate globally. Side and roof tests are separate. Source lights are temporally variable. Geometry mismatch remains.

Fixed roof triangle 0 has 91,166 two-source supported native texture texels (97.13% coverage), while triangle 3 has no supported texels and is not replaced. Render validation pending.

Mapped endpoint projections are visual context only, not navigation extensions. Automatic bright source matching produced 29 ambiguous candidates: rejected for repeated distant horizon lamps/false detections. New calibrated native crops from 12 training panoramas and six separate reserved panoramas will support better manual correspondence/triangulation. Original 172 full-resolution photos restored and checksum-verified; independent 28 remain excluded from fitting.

Physical Blender scene remains WIP and is not a finished lifelike deliverable. No change to prior selected playable release. Private source photographs, renders and assets excluded from this public commit.
