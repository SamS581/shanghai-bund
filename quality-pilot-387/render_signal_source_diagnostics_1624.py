"""Actual scene source-camera diagnostics for measured lower-plaza
features. Source-trained poses/crops only, not independent appearance
validation or an actual navigable eye-height route."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_local_grade_1622.py').read_text()
exec(compile(src.split('# Walking-height upper viewpoints')[0].replace('actual-1622','actual-1624'),'signal1622_setup','exec'))
O=J/'signal-local-grade-actual-1624';O.mkdir(exist_ok=True)
cams=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
bq=json.load(open(D4/'bench-geometry-v1-public.json'));bp=np.array(bq['fitParameters'][:3]);sp=np.mean(np.array(stair['firstNosingEndXYZ']),axis=0);ep=np.mean(np.array(stair['lastNosingEndXYZ']),axis=0)
# Exact prior source crop target and lens ratio, physical scene camera.
cases={'source65-bench':(65,np.array([191.,-5.5,546.8]),850.,[bp]),'source62-stair':(62,np.array([191.5,-4.1,518.0]),720.,[sp,ep])}
s.render.resolution_x=810;s.render.resolution_y=540;s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075
def diag(c,t):
 dd=world(t-c).normalized();orig=world(c);dist=float(np.linalg.norm(t-c));hit,pt,n,idx,b,_=s.ray_cast(dg,orig,dd,distance=dist+.2)
 return {'targetWorld':t.tolist(),'distanceM':dist,'firstHit':b.name if hit else 'no-hit','actualHitDistanceM':float((pt-orig).length)if hit else None}
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[]
for key in keys:
 idx,tar,F,targets=cases[key];c=cams[idx];fw=tar-c;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*F/1080;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;cam.data.type='PERSP';s.render.filepath=str(O/(key+'.png'))
 row={'case':key,'trainingCameraIndex':idx,'sourcePerspectiveFocalPixelsAt1080':F,'cameraWorldM':c.tolist(),'targetWorldM':tar.tolist(),'candidateObjectTargetRays':[diag(c,t)for t in targets], 'limits':'Exact training-camera crop geometry including source elevated camera; not walking eye-height or independent validation.'}
 print(row,flush=True);t=time.time();bpy.ops.render.render(write_still=True);row.update({'actualRender':True,'seconds':time.time()-t});rows.append(row);(O/'source-camera-audit-1624-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
