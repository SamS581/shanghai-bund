"""Fixed upper-body study, identical settings for comparisons."""
import bpy
from mathutils import Vector


def view(offset=0):
    scene = bpy.context.scene
    camera = scene.camera
    camera.rotation_euler = Vector((1,.136,.183)).to_track_quat('-Z','Y').to_euler()
    camera.location.y += offset
    camera.data.lens = 136
    camera.data.clip_end = 5000
    scene.render.resolution_x = 680
    scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 6
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.use_border = False
    return scene
