#!/bin/bash
# Run after exact prior recovery archives, capture/poses.json and training
# photos are materialized. Rebuild current physical candidate from 434.
set -euo pipefail
P=quality-pilot-387
export PYTHONPATH=/tmp/bund-py OPENBLAS_NUM_THREADS=1
test -s "$P/quality-pilot-434-combined.blend" || bash "$P/rebuild_after_reset_435.sh"
for d in north south; do
 [ "$d" = north ] && angle=-55 || angle=55
 test -s "$P/dense-oblique-$d-438/east-points.npz" || STEREO_HEADING_DEG=$angle python "$P/dense_oblique_city_stereo_438.py" capture "$P/dense-oblique-$d-438" --expected-train 144 --references 18 --jobs 4
done
test -s "$P/heights-439/report.json" || python "$P/fit_regular_city_heights_439.py"
python "$P/prepare_oblique_projection_sources_441.py"
python "$P/refine_oblique_projection_441.py"
blender -b "$P/quality-pilot-434-map-candidate.blend" -t 6 -P "$P/apply_stereo_height_candidates_442.py"
blender -b "$P/quality-pilot-442-height-candidate.blend" -t 6 -P "$P/raycast_context_442_east.py"
python "$P/encode_context_visibility_442.py" east
python "$P/far_measurement_gate_442.py"
blender -b "$P/quality-pilot-442-height-candidate.blend" -t 6 -P "$P/physical_projection_442.py"
blender -b "$P/quality-pilot-442-projected-map.blend" -t 6 -P "$P/add_capture_kiosks_442.py"
blender -b "$P/quality-pilot-442-vendor-combined.blend" -t 6 -P "$P/build_river_shore_442.py"
python "$P/restore_cc0_people_445.py"
blender -b "$P/quality-pilot-442-combined.blend" -t 6 -P "$P/build_cc0_crowd_447.py"
blender -b "$P/quality-pilot-447-crowd-candidate.blend" -t 6 -P "$P/build_physical_river_traffic_448.py"
blender -b "$P/quality-pilot-448-traffic-candidate.blend" -t 6 -P "$P/add_rail_curb_and_bins_451.py"
test -s "$P/quality-pilot-451-fixture-candidate.blend"
python "$P/derive_crowd_clothing_452.py"
blender -b "$P/quality-pilot-451-fixture-candidate.blend" -t 6 -P "$P/apply_crowd_clothing_452.py"
test -s "$P/quality-pilot-452-diverse-candidate.blend"
# Optional private native night candidate. Previously authorized training archive only.
if test -s private-night-train/manifest.json; then
 python "$P/prepare_owner_night_sources_453.py"
 blender -b "$P/quality-pilot-442-height-candidate.blend" -t 6 -P "$P/raycast_owner_night_visibility_453.py"
 python "$P/encode_owner_night_visibility_453.py" east
 blender -b "$P/quality-pilot-452-diverse-candidate.blend" -t 6 -P "$P/apply_owner_night_projection_453.py"
 test -s "$P/quality-pilot-453-night-private-candidate.blend"
fi
