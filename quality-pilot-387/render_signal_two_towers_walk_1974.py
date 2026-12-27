"""Actual 1.65m eye-height translated walking renders with an 8-degree gaze
rise, to include the full two central landmarks. Baseline or candidate from
the explicitly loaded packed model; no generated artwork."""
import bpy,numpy as np,json,sys,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];scene=bpy.context.scene;cam=scene.camera;variant=sys.argv[-1]
def w(p):return Vector((p[0],-p[2],p[1]))
axis=C[65]-C[63];axis[1]=0;axis/=np.linalg.norm(axis);f=A[2].copy();f[1]=np.tan(np.deg2rad(8.5));f/=np.linalg.norm(f)
scene.render.use_border=scene.render.use_crop_to_border=False;scene.render.resolution_x=1000;scene.render.resolution_y=700;scene.render.resolution_percentage=72;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=24
scene.cycles.samples=24;scene.cycles.adaptive_threshold=.12;scene.cycles.use_denoising=False;scene.world.cycles.sampling_method='MANUAL';scene.world.cycles.sample_map_resolution=512;scene.cycles.use_light_tree=True;scene.render.use_simplify=True;scene.cycles.texture_limit_render='2048';scene.render.use_persistent_data=False
rep=[]
for j,pt in enumerate([C[64].copy(),C[64]+4*axis]):
 if variant=='prior'and j==1:continue
 dep=bpy.context.evaluated_depsgraph_get();hits=[]
 for du,dv in [(0,0),(.28,0),(-.28,0),(0,.28),(0,-.28)]:
  origin=w(pt);origin.x+=du;origin.y+=dv;origin.z+=3
  hit,loc,n,idx,obj,m=scene.ray_cast(dep,origin,Vector((0,0,-1)),distance=15)
  if hit and n.z>.55 and loc.z<pt[1]-1:hits.append((loc.z,obj.name))
 assert len(hits)>=3
 ground=float(np.median([h[0]for h in hits]));cam.location=w(pt);cam.location.z=ground+1.65;cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();scene.render.filepath=str(O/f'east-two-towers-walk{j}-{variant}-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep.append({'walkIndex':j,'groundM':ground,'eyeHeightM':1.65,'gazeElevationDegrees':8.5,'groundHits':hits,'seconds':time.time()-t})
(O/f'east-two-towers-walk-{variant}-public.json').write_text(json.dumps(rep,indent=2))
