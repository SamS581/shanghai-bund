"""Render independent calibrated cameras, without aligning or fitting geometry to the heldout frame."""
import bpy,json,sys,math
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
root=Path.cwd();out=root/'quality-pilot-386';s=bpy.context.scene;cam=s.camera
# Camera quaternion describes world-to-CV (right, down, forward) rotation.
# Convert axes from Three coordinates (X east, Y up, Z south) into Blender.
C=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
case=json.load(open(root/'bench-heldout-384/cases.json'))[0]
R=Quaternion(case['view']['quatWXYZ']).to_matrix()
axes=R.transposed()
cam.location=C@Vector(case['view']['cameraWorldM'])
cam.rotation_euler=(C@axes@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler()
cam.data.type='PERSP';cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36
cam.data.lens=36/(2*math.tan(math.radians(case['fov'])/2))
s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100;s.cycles.samples=8;s.cycles.use_denoising=False;s.render.filepath=str(out/'heldout-west-preview.png')
bpy.ops.render.render(write_still=True)
