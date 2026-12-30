# CP1423 — Portable skyline sector

From the repository root, use Blender 4.3.2 with --disable-autoexec
and --python-exit-code 1. Each step uses the previous private output as
its input and a new private destination after --.

1. Extract the CP1414 east view with walk_sector_1401.py (absolute output).
2. Run portable_1423.py on that sector to compose daylight, keep the 10th
   pavement strip, and simplify seven older materials with large image
   groups. Write a compressed scene library.
3. Reopen with frame_skyline_1423.py to create a regular scene with the
   camera selected as the viewport perspective.
4. Run check_skyline_1423.py on that file with arguments after --
   consisting of a fresh output directory and 12 0 48.

Tested both endpoints in the 1,451-object file with 23 image datablocks.
This view excludes the west city, much of the route, the ferry and a
number of indirect lighting sources. It remains a perspective 3D study
for viewing the east bank. Keep the .blend private as it contains source
photography. The full scene recipe remains in CP1422.
