#!/bin/bash
set -e
root=quality-pilot-387
for folder in "$root"/integrated-city-504/selected/0*-*; do
 [ -d "$folder" ] || continue
 blender -b -t 1 -P "$root/exr_to_pfm_417.py" -- "$folder" >/tmp/504-exr.log 2>&1
 /tmp/oidn-408/bin/oidnDenoise -d cpu --hdr "$folder/beauty.pfm" --alb "$folder/albedo.pfm" --nrm "$folder/normal.pfm" -q high --threads 2 -o "$folder/denoised.pfm" >/tmp/504-hdr-oidn.log 2>&1
 # Physically rendered EXR radiance is Standard sRGB view, no generative alteration.
 blender -b "$root/quality-pilot-504-water-selected.blend" -t 1 -P "$root/convert_oidn_linear_422.py" -- "$folder" >/tmp/504-hdr-display.log 2>&1
 echo "$folder complete"
done
