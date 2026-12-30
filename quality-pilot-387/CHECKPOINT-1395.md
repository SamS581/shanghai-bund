# CP1395 — curved tower glazing and broader CP959 verification

After CP1394, first-surface queries identified 448242492 and an adjacent small Overture context mesh as sources of broken projections behind the hotel. Attach a fixed UV unwrap across 18 contiguous curved wall faces. The first trial stretched lettering. Map the upper glass at near-source proportions and mirror only an unlettered strip below the observed portion. Generic vertical glazing on the nearby infill is a provisional material, not measured evidence for that building. No geometry or transforms changed in this step. OSM © OpenStreetMap contributors ODbL.

Use east_pair_1392.py with label curved for the CP1389 private sector. The 0 and +12 m fixed views both lose the bright green patch and the detached-looking white fragments at the infill. Roof lettering stays on the upper wall. Occluded lower surfaces, colors under dusk lighting, roof clutter and rear elevations remain provisional.

For the larger comparison use the restored CP959 file from the repository root.

    blender -b --disable-autoexec "$CP959" --python-exit-code 1 -P quality-pilot-387/ifc_overview_1395.py -- "$FRAME4236" "$NEW_PRIVATE_DIR"

The command applies CP1390–1391, renders the baseline, applies CP1392–1395 in memory and renders again. It keeps the high-level cull of CP1391. Use for upper skyline checks only. This is not validation of the production cache, ground-level route or day/night transition.

Both broader 1000×560 10-sample renders completed. The green and fragmented patches on the repaired wing, hotel and curved tower are absent in the second view. Mean absolute paired RGB change was 30.655/255 in columns [570,940) and 0.021/255 in [0,550). This checks localization only. Left-side facade smearing, distant tower edges and compressed color variation remain conspicuous.
