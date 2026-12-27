"""Actual full calibrated along-shore frames at three predeclared complete
source panorama reserves, plus source-aligned physical display-support
ray diagnostics. No new geometry or source fitting."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=D['C'],D['frame'],D['K'];s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
# Raycast from actual source to fixture centers and from their front normal
# toward selected current wall. Surface distance confirms physical support.
data=json.load(open(O/'stairwell-actual-display-geometry-private.json'));p=np.array(data['logo']['center']);phi=(data['logo']['angle']+data['display']['angle'])/2;U=np.array([np.cos(phi),0,np.sin(phi)]);N=np.cross([0,1,0],U);N*=np.sign((C[65]-p)@N)
deps=bpy.context.evaluated_depsgraph_get();audit=[]
for key,rec in data.items():
 for k,P in enumerate([rec['center'],*rec['worldCorners']]):
  pt=w(P);normal=w(N);start=pt+normal*.30;dir=-normal
  hit,loc,n,i,ob,m=s.ray_cast(deps,start,dir,distance=3)
  audit.append({'feature':key,'point':k,'wallHit':ob.name if hit else None,'signedLocalSupportDistanceM':float((loc-pt)@normal) if hit else None,'normalAgreement':float(n@normal) if hit else None})
 for i in (64,66):
  pt=w(rec['center']);start=w(C[i]);dir=(pt-start).normalized();hit,loc,n,ind,ob,m=s.ray_cast(deps,start,dir,distance=(pt-start).length+4)
  audit.append({'feature':key,'row':i,'cameraRayHit':ob.name if hit else None,'distanceFromTargetM':float((loc-pt).length) if hit else None})
(O/'stairwell-display-current-support-public.json').write_text(json.dumps({'limits':'Ray intersection on existing CP963 physical scene, not a new object. Alpha-shaded meshes may affect visual appearance; support diagnostic only.','rays':audit},indent=2));print('DISPLAY SUPPORT',audit,flush=True)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;s.render.use_border=s.render.use_crop_to_border=False
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800
frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
report=[]
for i in [64,66,70]:
 cam.location=w(C[i]);bpy.context.view_layer.update();s.render.filepath=str(O/f'local-scene-reserve{i}-baseline-private.png');t=time.time();bpy.ops.render.render(write_still=True);report.append({'row':i,'seconds':time.time()-t,'renderSize':[900,600],'actualSurveyCamera':True})
(O/'local-scene-baseline-public.json').write_text(json.dumps({'limits':'Full-scope 900x600 actual physical renderer at three independent whole-panorama camera positions. Not a walking-eye-height render or claim of full lifelike realism.','views':report},indent=2))
