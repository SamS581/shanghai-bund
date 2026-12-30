"""Reopen the private CP1423 library export and save a regular Blender file."""
import bpy
import sys
from pathlib import Path

s=bpy.context.scene
out=Path(sys.argv[sys.argv.index('--')+1]).resolve()
if out.exists() or out.suffix!='.blend' or s.get('east_study_revision')!=1423:
    raise ValueError('Reopen the CP1423 export and supply an unused .blend path')
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.clip_end=5000
            space.region_3d.view_perspective='CAMERA'
            space.overlay.show_overlays=False
assert 'FINISHED' in bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
