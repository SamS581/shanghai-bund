"""Candidate-only local exclusion of legacy terrain contradicted by
actual source-visible bench features. Extend measured local grade only
a bounded distance around its convex support; explicitly inferred
surface skirt, no access continuity or independent survey claim."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_local_grade_1622.py').read_text()
exec(compile(src.split('# Walking-height upper viewpoints')[0].replace('actual-1622','actual-1626'),'signal1622_setup','exec'))
O=J/'signal-local-visibility-1626';O.mkdir(exist_ok=True)
cams=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];q0=json.load(open(D4/'bench-manual-private.json'));reg=json.load(open(D4/'bench-regular-fit-private.json'))
hull0=np.array(grade['hullXZ']);center=np.array(grade['gradePlaneCenterXYZ']);a0,b0,y0=grade['gradePlaneXZSlopeIntercept']
def vdist(p,poly):
 d=1e6;inside=True
 for e0,e1 in zip(poly,np.roll(poly,-1,axis=0)):
  dv=e1-e0;t=np.clip(np.dot(p-e0,dv)/max(np.dot(dv,dv),1e-10),0,1);d=min(d,np.linalg.norm(p-e0-dv*t))
  # convex hull orientation; inside irrelevant for point already clipped
 return float(d)
def area(poly):return abs(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1)))*.5
def rcast(c,target):
 dd=world(target-c).normalized();orig=world(c);L=float(np.linalg.norm(target-c));hit,pt,n,i,ob,_=s.ray_cast(dg,orig,dd,distance=L+.12)
 return {'hit':ob.name if hit else 'no-hit','hitWorld':[float(pt.x),float(pt.z),float(-pt.y)]if hit else None,'hitDistanceM':float((pt-orig).length)if hit else None,'targetDistanceM':L}
train=[64,65,66,68];mask_reserve=[69,70,71];defs=[]
for key,matches in q0['tracks'].items():
 target=np.array(reg['points'][key])
 for i in map(int,matches):
  defs.append((key,i,target))
before=[];pts=[]
for k,i,target in defs:
 r=rcast(cams[i],target);r.update({'feature':k,'camera':i,'maskTrain':i in train});before.append(r)
 if i not in train or r['hit']not in ('actual west land underlying existing promenade','extended physical Huangpu water') or r['hitDistanceM']>=r['targetDistanceM']-.2:continue
 q=np.array(r['hitWorld']);d=vdist(q[[0,2]],hull0)
 if d<=1.25 and q[1]<-3.65:pts.append({'camera':i,'pointXZ':q[[0,2]].tolist(),'distanceToHullEdgeM':d})
# Need corroboration by distinct source cameras, otherwise do not cut.
qualified=[]
for r in pts:
 c=np.array(r['pointXZ']);other=[t for t in pts if t['camera']!=r['camera'] and np.linalg.norm(np.array(t['pointXZ'])-c)<1.1]
 if other:qualified.append(c)
# A modest physical exclusion skirt only at corroborated LOS samples.
# Limit area and distance; never extrapolate entire plaza.
extras=[]
for q in qualified:
 for delta in [[-.18,-.18],[.18,-.18],[.18,.18],[-.18,.18]]:
  x=q+delta
  if vdist(x,hull0)<=1.45:extras.append(x)
H=convex(np.vstack([hull0,np.array(extras).reshape(-1,2)])) if extras else hull0
newarea=area(H)-area(hull0);selected=len(qualified)>=2 and 0.001<newarea<=18.0
cuts={}
if selected:
 for ob in list(bpy.data.objects):
  if ob.type!='MESH':continue
  if ob.name in ('actual west land underlying existing promenade','extended physical Huangpu water')or ob.name.startswith(('1606 lower-terrace supported patches','1608 inferred local lower stone cell')):
   n=clip_convex_mesh(ob,H)
   if n:cuts[ob.name]=n
 # Preserve original measured plane+texture; fill only added ring with
 # explicitly inferred constant-slope physical stone, no copied pixels.
 if np.sum(hull0[:,0]*np.roll(hull0[:,1],-1)-hull0[:,1]*np.roll(hull0[:,0],-1))<0:hull0=hull0[::-1]
 edges=[(a,b-a)for a,b in zip(hull0,np.roll(hull0,-1,axis=0))]
 cons=[lambda x,v=v,d=d:d[0]*(x[2]-v[1])-d[1]*(x[0]-v[0])for v,d in edges]
 P=[(np.array([x,y0+a0*(x-center[0])+b0*(z-center[2]),z]),np.zeros((0,2)))for x,z in H]
 parts=subtract(P,cons);V=[];F=[]
 for part in parts:
  vv=[x[0]for x in part];ix=len(V);V.extend(vv)
  for j in range(1,len(vv)-1):
   if np.linalg.norm(np.cross(vv[j]-vv[0],vv[j+1]-vv[0]))>.00002:F.append([ix,ix+j,ix+j+1])
 mat=m0('1626 inferred limited stone grade skirt',(.43,.40,.36),.86);me=bpy.data.meshes.new('1626 inferred near-hull visibility skirt');me.from_pydata([tuple(world(v))for v in V],[],F);me.materials.append(mat);me.update();ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob)
 bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
after=[]
for k,i,t in defs:
 r=rcast(cams[i],t);r.update({'feature':k,'camera':i,'maskTrain':i in train});after.append(r)
def summarize(rs):
 o={}
 for state in [True,False]:
  S=[x for x in rs if x['maskTrain']==state];o['maskTraining'if state else 'maskReserve']={'rays':len(S),'legacyTerrainBlocks':sum(x['hit'] in ('actual west land underlying existing promenade','extended physical Huangpu water') and x['hitDistanceM']<x['targetDistanceM']-.2 for x in S),'benchFirstHits':sum(x['hit']=='1622 observed L bench candidate' for x in S),'otherObjects':{n:sum(x['hit']==n for x in S)for n in sorted({x['hit']for x in S})}}
 return o
r={'observedFeatureRayCount':len(defs),'maskTrainCameras':train,'maskReserveCameras':mask_reserve,'candidateObstructionsNearHull':pts,'corroboratedObstructionSamples':len(qualified),'addedInferredPlanAreaM2':float(newarea),'selectedDiagnostic':bool(selected),'cuts':cuts,'before':summarize(before),'after':summarize(after),'limits':'Local source-visible training bench points constrain exclusion of legacy flat old terrain, not measured ground beyond original 45.5m2 hull. Mask-reserve views withheld from cut selection only, not independent geometry fit. Added skirt inferred plane, no access/continuous route claim. Any remaining legitimate railing or unmeasured obstruction preserved.'}
(O/'visibility-skirt-1626-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
# Render same previous source65 camera for direct diagnostic only.
if selected:
 c=cams[65];tar=np.array([191.,-5.5,546.8]);fw=tar-c;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*850./1080;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;s.render.resolution_x=810;s.render.resolution_y=540;s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075;s.render.filepath=str(O/'source65-bench.png');t=time.time();bpy.ops.render.render(write_still=True);r['actualRender']=True;r['seconds']=time.time()-t;(O/'visibility-skirt-1626-public.json').write_text(json.dumps(r,indent=2))
