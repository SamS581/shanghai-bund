# CP1424 — Promenade camera and recessed glass

Run walk_1424.py on a fresh private CP1423 .blend, giving a new .blend
path after --. Reopen with verify_walk_1424.py and supply a new private
PNG path. Tested using Blender 4.3.2 with automatic scripts disabled.
The file contains ordinary camera keyframes, with no runtime script
needed. The opening camera points east. Use F12 for a full Cycles
render or play the timeline in camera view to inspect the movement.

49 keyed positions span 241 frames at 24 fps. Each position uses the
measured tile surface plus 1.65 m. Verified all frame transforms against
the interpolated 12.714 m path. Maximum deviation 0.016 mm. The level
move has no head bob. The river surface and scene content remain static.
The inner SWFC return now has rougher mullions to limit direct glare.
Checked the initial frame at 36 samples. Perspective and occlusion
are geometric but parts of the glass still carry fixed reflections.
This is a private Blender study, not a change to the browser build.
