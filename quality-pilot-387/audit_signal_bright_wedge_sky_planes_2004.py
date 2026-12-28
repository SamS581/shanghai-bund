"""Actual close human-scale camera in the selected promenade scene."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';frame=int(sys.argv[-1]);d=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_scan_idle_motion_2004.py'))['build']();s=bpy.context.scene;s.frame_set(frame);o=bpy.data.objects['2004 subtle scan idle visitor 00'];V=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);lo,hi=V.min(0),V.max(0);c=(lo+hi)/2
C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];source=Vector((C[52,0],-C[52,2],C[52,1]));target=Vector((c[0],c[1],lo[2]+.76*(hi[2]-lo[2])));direction=source-target;direction.z=0;direction.normalize();cam=s.camera;cam.location=target+direction*2.7;cam.location.z=lo[2]+1.65;cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=48;cam.data.shift_x=cam.data.shift_y=0
s.render.resolution_x=600;s.render.resolution_y=480;s.render.resolution_percentage=100
from bpy_extras.object_utils import world_to_camera_view
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();W,H=600,480;f=cam.data.lens/cam.data.sensor_width*W
ids=np.load(R/'bright-wedge-id-actual-private.npy');xs,ys=180,145
points=[]
for yy,xx in zip(*np.where(ids==0)):
 x=xs+xx+.5;y=ys+yy+.5;v=cam.matrix_world.to_quaternion()@Vector(((x-W/2)/f,(H/2-y)/f,-1));v.normalize();p=np.array(cam.location);di=np.array(v);samples={}
 for z in (-2.8,-3.43,-5.5):
  t=(z-p[2])/di[2] if abs(di[2])>1.e-8 else -1
  if 0<t<2000:samples[str(z)]=(p+t*di).tolist()
 points.append(dict(pixel=[x,y],direction=di.tolist(),planeIntersections=samples))
out=dict(camera=list(cam.location),focalPx=f,rotationMatrix=np.array(cam.matrix_world.to_3x3()).tolist(),rays=points)
(R/'bright-wedge-sky-plane-audit-private.json').write_text(json.dumps(out,indent=2));print('sky rays',len(points),'with land plane',sum('-3.43'in q['planeIntersections']for q in points))
