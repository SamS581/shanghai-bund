# CP1414 — Pack missing runtime textures and verify the full scene

Use Blender 4.3.2 and keep every scene, source image, archive and preview
private. Use the actual CP959 rapid runtime archive, without extracting it.

    blender -b --disable-autoexec "$CP1413" --python-exit-code 1 -P quality-pilot-387/pack_east_1414.py -- "$RUNTIME_ZIP" "$NEW_PRIVATE_BLEND"
    blender -b --disable-autoexec "$NEW_PRIVATE_BLEND" --python-exit-code 1 -P quality-pilot-387/check_packed_1414.py -- "$NEW_PRIVATE_DIR"

Restored 19 external textures by exact path. Reopened with 461 of 461
file-backed images packed and 15,845 scene objects. Both 864×512 views
rendered from the new promenade start at 12 samples. The magenta western
facade is gone. There is still noise, strong speckling on the stone cap,
distortion around the Pearl Tower, upper landmark projections and a very
uniform distant tree line. No alternate lighting validation in this pass.

For the private two-part delivery, put Bund-CP1414.blend.001 and
Bund-CP1414.blend.002 in the same folder and run with Python 3.10+ on
a filesystem supporting hard links. The helper validates the SHA-256
before making the output available and will not replace an existing file.

    python quality-pilot-387/join_scene_1414.py "$DOWNLOAD_FOLDER"

The parts are raw binary segments. The verified output is 622949393
bytes. No browser build is included.
