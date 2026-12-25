"""Render real physical day pavement at exact recovered training atlas world
extent. Compare only corroborated training texels, not heldout photographs.
No baked/emissive ground or postprocessing change."""
import bpy,json,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
a=Path.cwd()/'day-plaza-data-304/day-coherent-tint-305';r=json.load(open(a/'report.json'));x0,z0,x1,z1=r['boundsXZ'];w=round((x1-x0)/r['texelM']);h=round((z1-z0)/r['texelM']);out=p/'day-ground-calibration-456';out.mkdir(exist_ok=True)
mode_setup('day')
for o in bpy.data.objects:
 if o.name.startswith('crowd CC0'):o.hide_render=True
cam=s.camera;cam.location=Vector(((x0+x1)/2,-(z0+z1)/2,30.));cam.rotation_euler=(0.,0.,0.);cam.data.type='ORTHO';cam.data.sensor_fit='HORIZONTAL';cam.data.ortho_scale=x1-x0;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=70.
s.render.resolution_x=w;s.render.resolution_y=h;s.render.resolution_percentage=100;s.render.pixel_aspect_x=s.render.pixel_aspect_y=1.;s.cycles.samples=24;s.cycles.adaptive_threshold=.025;s.cycles.use_denoising=False
s.render.filepath=str(out/'baseline-training-ortho.png');bpy.ops.render.render(write_still=True)
(out/'render-report.json').write_text(json.dumps({'actualRender':True,'resolution':[w,h],'boundsXZ':[x0,z0,x1,z1],'source':'World-coordinate ortho of current physical day scene, matched to existing train-only atlas.'},indent=2))
