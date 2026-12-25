#!/bin/bash
set -e
p=quality-pilot-387
for f in "$@"; do
 d="${f%.png}"
 [ -d "$d" ]
 cp "$f" "$d/actual.png"
 blender -b -t 1 -P "$p/exr_to_pfm_417.py" -- "$d" >/tmp/540-exr.log 2>&1
 /tmp/oidn-408/bin/oidnDenoise -d cpu --hdr "$d/beauty.pfm" --alb "$d/albedo.pfm" --nrm "$d/normal.pfm" -q high --threads 2 -o "$d/denoised.pfm" >/tmp/540-oidn.log 2>&1
 python "$p/convert_pfm_standard_513.py" "$d"
 cp "$d/denoised-standard.png" "${f%.png}-oidn.png"
done
