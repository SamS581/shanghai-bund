#!/usr/bin/env bash
# Restore exact portable 468 base and the two private runtime/delta archives
# before executing. No need for the previous full capture or reconstruction.
set -euo pipefail
P=quality-pilot-387
blender -b "$P/quality-pilot-468-south-projected-candidate.blend" -t 6 -P "$P/add_south_spire_474.py"
blender -b "$P/quality-pilot-474-spire-geometry-candidate.blend" -t 6 -P "$P/apply_south_spire_projection_474.py"
blender -b "$P/quality-pilot-474-spire-projected-candidate.blend" -t 6 -P "$P/apply_integrated_north_day_476.py"
test -s "$P/quality-pilot-476-integrated-candidate.blend"
