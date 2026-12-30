# CP1400 — left context cleanup and combined CP959 skyline check

Extend the metric fallback from CP1396 to 11 additional mapped or inferred context blocks. Surfaces use inferred bays and variation across cells. They avoid strongly stretched imagery but look repetitive, especially on the large foreground objects. Do not treat this as measured appearance. The high block behind the BOCOM roof still carries an unrelated projection. The front blocks continue to mask part of the new landmarks. The Ping An lower front UV crop excludes the foreground sphere in the +12 m test.

Reproduce on fresh private files from the repo root with Blender 4.3.2. For the cropped test run left_pair_1396.py on the CP1396 sector. For the wider frame run:

    blender -b --disable-autoexec "$CP959" --python-exit-code 1 -P quality-pilot-387/skyline_1400.py -- "$FRAME4236" "$NEW_PRIVATE_DIR"

The latter applies the prior CP1395 skyline patches, renders, adds CP1396–1400 in memory and renders again at the same camera. It uses the CP1391 broad diagnostic bounds with the mapped podium explicitly retained. 1184×640, 10 Cycles samples. This is an upper skyline study, excluding the near promenade. Preserve originals, all scene derivatives and actuals privately. No changes to the default playable build.

Both renders completed. Mean absolute paired RGB change in columns 0–519 was 19.20/255, versus 0.078/255 in the upper-right area (x≥600, y<500). A localization check only. The comparison confirms recovery of the dome, separate sloped roof and round tower. A small purple patch remains above the dome to its right, with residual smearing at the far left and below the curved tower. The generic window grid is especially visible on the central mall.
