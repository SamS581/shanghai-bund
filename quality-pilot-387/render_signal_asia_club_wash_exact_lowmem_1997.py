"""Render the existing physical dusk scene from the actual calibrated source
camera, matching the 14mm compass-adjusted panorama cut exactly. This
isolates geometry from uncertain night source pose and exposure."""
import bpy,numpy as np,json,math,sys
from mathutils import Vector,Matrix
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';J=R.parent;Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');s=bpy.context.scene;cam=s.camera;D=json.loads((R/'nearby-night-geographic-priors-private.json').read_text())['anchors'];i=int(sys.argv[-2]);variant=sys.argv[-1];a=D[i];f=14.
p=Q['C'][a['nearestDuskIndex']];cam.location=Vector((p[0],-p[2],p[1]))
v=np.array(a['computedRotation']);angle=np.linalg.norm(v);axis=v/max(angle,1e-9);M=Matrix.Rotation(float(angle),3,Vector(axis));src=J/'signal-day-night-source-audit-1689/acquired-lighting-private/api-acquisition-private.json';rec=next(x for x in json.loads(src.read_text())['verified'] if x['file']==a['file']);m=rec['metadata'];delta=math.radians((m['computed_compass_angle']-m['compass_angle']+180)%360-180+8);turn=Matrix.Rotation(delta,3,'Z');basis=turn@M.transposed();cam.rotation_euler=Matrix(np.column_stack([np.array(basis.col[0]),-np.array(basis.col[1]),-np.array(basis.col[2])])).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=f;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=16;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='256';s.render.use_persistent_data=False;s.render.resolution_x=520;s.render.resolution_y=390;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.render.filepath=str(R/f'nearby-night-exact-dusk-camera-{i}-{variant}-private.png');bpy.ops.render.render(write_still=True)
(R/f'nearby-night-exact-dusk-camera-{i}-{variant}-camera-private.json').write_text(json.dumps({'sourceRow':a['nearestDuskIndex'],'cameraXYZ':list(cam.location),'rotation':list(cam.rotation_euler),'lensMm':f,'limits':'Exact calibrated neighboring dusk source camera projection. Reference image excludes moving people from quantitative comparisons.'},indent=2))
