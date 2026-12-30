# CP1413 — Full recovered scene and checked spawn

Run from the root of the repository, using the full private CP959 file
and original-size private 4236 frame. All generated files must remain private.

    blender -b --disable-autoexec "$CP959" --python-exit-code 1 -P quality-pilot-387/full_east_1413.py -- "$FRAME" "$NEW_PRIVATE_BLEND"

CP1401 now separates the skyline changes from render setup. Keep the
original west camera at its original transform. A test of its position
after the rail correction found the body volume crossing the top rail,
all eight cables and the stone curb. Instead, the new active camera starts
at station 0 on the checked route. This is a new static view, with the
original render engine, sample count and world retained. The candidate
opens at 864×512 with a 24 mm lens. The full scene passes the 6,025-probe
CP1405 check. Reopened the saved copy with 15,845 objects and both cameras.

The eastern frame is packed. The original scene still expects external
CP959 assets for several western buildings. Use CP1414 to restore those.
This does not update a later native revision or the browser runtime.
