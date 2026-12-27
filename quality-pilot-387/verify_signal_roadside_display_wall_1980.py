"""Reopen grounded physical roadside display and verify packed source
images, real foundation support and same-camera candidate replay."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));S=json.load(open(O/'stairwell-actual-display-geometry-private.json'));Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera
p=np.array(D['planeOrigin']);U=np.array(D['horizontalAxis']);N=np.array(D['frontNormal'])
def w(v):return Vector((v[0],-v[2],v[1]))
def at(u,y,d=0):
 v=p+U*u+N*d;v[1]=y;return v
deps=bpy.context.evaluated_depsgraph_get();q=json.load(open(O/'stairwell-display-wall-render-public.json'));f=[]
for a in q['groundRayAudit']:
 u=a['u'];ground=a['groundHits'][0][0];hit,loc,n,ix,ob,ma=s.ray_cast(deps,w(at(u,ground+.13,.25)),-w(N),distance=.7);f.append({'u':u,'hit':ob.name if hit else None,'groundM':ground})
assert all(r['hit']=='1980 grounded continuous physical display wall foundation' for r in f)
panels=[]
for key,r in S.items():
 start=w(np.array(r['center'])+N*.25);hit,loc,n,ix,ob,ma=s.ray_cast(deps,start,-w(N),distance=.7);panels.append({'panel':key,'hit':ob.name if hit else None})
assert all(x['hit'] and x['hit'].startswith('1980 actual rectified') for x in panels)
images=[i for i in bpy.data.images if any(k in i.name for k in ['stairwell-display-wall-observed-native','stairwell-actual-logo-native','stairwell-actual-display-native','stairwell-service-fascia-source65'])]
assert len(images)==4 and all(i.packed_file for i in images)
(O/'stairwell-display-wall-grounded-reopen-public.json').write_text(json.dumps({'limits':'Actual physical model ray intersections and packed image audit, not validated real-world structural engineering. Actual whole-photo crop replay follows.','foundationSupportRays':f,'panelSupportRays':panels,'packedActualImages':[i.name for i in images]},indent=2));print('DISPLAY VERIFIED',len(f),len(panels),len(images),flush=True)
r=66;plan=json.load(open(O/'stairwell-display-wall-grounded-evaluation-public.json'));x,y,X,Y=next(a['crop']for a in plan['rows']if a['row']==r);cam.location=w(C[r]);frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
bpy.context.view_layer.update();s.render.filepath=str(O/'stairwell-display-wall-grounded-reopened-private.png');bpy.ops.render.render(write_still=True)
