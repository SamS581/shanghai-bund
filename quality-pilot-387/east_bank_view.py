"""Private packed December 24 pilot only. Re-enable culled eastern context for A/B."""
import bpy
from mathutils import Vector
s = bpy.context.scene
assert 'river' in s.objects and 'actual far east retaining shoreline' not in s.objects
for obj in s.objects:
    if obj.name.startswith(('solid east context ', 'Pearl ', 'Jin ', 'landmark ')) or 'Landmark' in obj.name:
        obj.hide_render = False
s.camera.rotation_euler = Vector((1, .35, .11)).to_track_quat('-Z', 'Y').to_euler()
s.camera.data.lens = 29
s.camera.data.clip_end = 4500
