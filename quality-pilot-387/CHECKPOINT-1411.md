# CP1411 — Integrated eastern comparison

From repository root, on the CP1401 sector with the private full-size frame:

    blender -b --disable-autoexec "$SECTOR" --python-exit-code 1 -P quality-pilot-387/east_walk_1411.py -- "$FRAME" "$NEW_DIRECTORY" 16 after

Run on fresh input with different directories for each variant. The before
and after modes use 57 mm and the same pose, lighting and render settings
to compare CP1404 against CP1410. The walk mode uses CP1401's 24 mm lens
and both endpoints instead, tested at eight samples. The eastern changes
hold over the translation. Gaps remain on the far right, with conspicuous
warping on the upper landmarks and near the base of the Pearl Tower.
All modes are offline diagnostics for the private sector.
