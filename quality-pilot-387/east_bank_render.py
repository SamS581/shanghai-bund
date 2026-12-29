import bpy,sys
s=bpy.context.scene
s.cycles.samples=16
s.cycles.use_denoising=False
s.render.resolution_percentage=100
s.render.resolution_x=840
s.render.resolution_y=480
s.render.image_settings.file_format='PNG'
s.render.filepath=sys.argv[-1]
s.camera.data.clip_end=4500
bpy.ops.render.render(write_still=True)
