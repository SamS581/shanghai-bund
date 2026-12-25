#!/bin/bash
# Restore exact prior base packed scene, scripts, source images and release
# and compact projection cache first. No expensive repeat of stereo sweeps.
set -euo pipefail
P=quality-pilot-387
export PYTHONPATH=/tmp/bund-py OPENBLAS_NUM_THREADS=1
for n in improve_scene_391 populate_scene_393 illuminate_route_400; do sed '/^s=(/,$d' "$P/$n.py" > "/tmp/$n-build.py"; done
blender -b "$P/quality-pilot-packed-private.blend" -t 6 -P /tmp/improve_scene_391-build.py
blender -b "$P/quality-pilot-391-candidate.blend" -t 6 -P /tmp/populate_scene_393-build.py
blender -b "$P/quality-pilot-393-populated.blend" -t 6 -P "$P/extend_physical_route_398.py"
blender -b "$P/quality-pilot-398-full-route.blend" -t 6 -P /tmp/illuminate_route_400-build.py
blender -b "$P/quality-pilot-400-lighted.blend" -t 6 -P "$P/extend_city_context_406.py"
blender -b "$P/quality-pilot-406-context.blend" -t 6 -P "$P/apply_stereo_height_candidates_413.py"
blender -b "$P/quality-pilot-413-candidate.blend" -t 6 -P "$P/add_gap_volumes_426.py"
blender -b "$P/quality-pilot-426-volume-candidate.blend" -t 6 -P "$P/add_extended_osm_434.py"
blender -b "$P/quality-pilot-434-map-candidate.blend" -t 6 -P "$P/apply_stereo_height_candidates_442.py"
test -s "$P/quality-pilot-442-height-candidate.blend"
# Recreate actual source RGB from original data; cached gate alpha + SHA
# exactly verify the public source RGB before reconstructing gated arrays.
python "$P/prepare_physical_projection_sources_403.py"
python "$P/prepare_physical_west_sources_405.py"
python "$P/prepare_oblique_projection_sources_441.py"
python "$P/projection_cache_464.py" restore physical-sources-442-east physical-sources-406-west
blender -b "$P/quality-pilot-442-height-candidate.blend" -t 6 -P "$P/physical_projection_442.py"
blender -b "$P/quality-pilot-442-projected-map.blend" -t 6 -P "$P/add_capture_kiosks_442.py"
blender -b "$P/quality-pilot-442-vendor-combined.blend" -t 6 -P "$P/build_river_shore_442.py"
python "$P/restore_cc0_people_445.py"
blender -b "$P/quality-pilot-442-combined.blend" -t 6 -P "$P/build_cc0_crowd_447.py"
blender -b "$P/quality-pilot-447-crowd-candidate.blend" -t 6 -P "$P/build_physical_river_traffic_448.py"
blender -b "$P/quality-pilot-448-traffic-candidate.blend" -t 6 -P "$P/add_rail_curb_and_bins_451.py"
python "$P/derive_crowd_clothing_452.py"
blender -b "$P/quality-pilot-451-fixture-candidate.blend" -t 6 -P "$P/apply_crowd_clothing_452.py"
python "$P/prepare_owner_night_sources_453.py"
python "$P/projection_cache_464.py" restore private-night-sources-453
blender -b "$P/quality-pilot-452-diverse-candidate.blend" -t 6 -P "$P/apply_owner_night_projection_453.py"
python "$P/prepare_owner_day_sources_454.py"
python "$P/projection_cache_464.py" restore private-day-sources-454
blender -b "$P/quality-pilot-453-night-private-candidate.blend" -t 6 -P "$P/apply_owner_day_projection_454.py"
test -s "$P/quality-pilot-454-day-night-private-candidate.blend"
# Optional independently evaluated west and north candidates, not automatic
# adoption. Both existing heldout benchmark controls are retained separately.
python "$P/recover_owner_west_pinhole_457.py"
python "$P/projection_cache_464.py" restore private-west-day-sources-457
blender -b "$P/quality-pilot-454-day-night-private-candidate.blend" -t 6 -P "$P/apply_near_west_projection_458.py"
# Rebuild actual north geometry from exact saved map data and public sources.
python "$P/prepare_north_projection_463.py"
python "$P/refine_north_projection_463.py"
python "$P/projection_cache_464.py" restore north-city-sources-463
blender -b "$P/quality-pilot-458-near-west-candidate.blend" -t 6 -P "$P/add_north_city_463.py"
blender -b "$P/quality-pilot-463-north-geometry-candidate.blend" -t 6 -P "$P/apply_north_projection_463.py"
test -s "$P/quality-pilot-463-north-projected-candidate.blend"
