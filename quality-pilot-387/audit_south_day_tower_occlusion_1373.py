"""Actual active scene raycast audit for the new south-day alternative.
Determine which existing mesh occludes the physically authored finance
candidate, using fixed reserve camera geometry and annotated tower-region
mask (no reserve colors). No deletion or geometry changes."""
from pathlib import Path
import bpy,json,os,numpy as np
from mathutils import Vector
from collections import Counter
from PIL import Image
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348/native-towers-1363';q=json.load(open(p/'south-held-02-pose-1363-private.json'));assert q['qualifiedGeometryOnly'];C=np.asarray(q['cameraWorldM']);R=np.asarray(q['rotationWorldToCamera']);fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*[1024,768,1024,768]
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
origin=B(C);targets={'finance':(np.array([172.86,630.78]),85.),'bund':(np.array([-296.13,573.42]),90.)};rows=[];obReport={}
# Actual mesh bounds, select only city objects in local geography.
for name,(a,rad) in targets.items():
 meshes=[]
 for ob in bpy.data.objects:
  if ob.type!='MESH':continue
  bb=np.asarray([list(ob.matrix_world@Vector(x)) for x in ob.bound_box]);xz=bb[:,[0,1]]*[1,-1]
  if bb[:,2].max()<25 or not ((xz.min(0)<a+rad)&(xz.max(0)>a-rad)).all():continue
  meshes.append(ob)
 mask=np.asarray(Image.open(p/('south-held-02-'+name+'-mask.png')).convert('L'))>0;yy,xx=np.where(mask);idx=np.linspace(0,len(xx)-1,min(96,len(xx))).astype(int);xx=xx[idx];yy=yy[idx]
 for v in ('base','native'):
  os.environ['BUND_SOUTH_DAY_NATIVE']='1' if v=='native' else '0';bpy.app.driver_namespace['apply_selected_923']('day');bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
  hit=Counter();distances={};obs=[]
  for ob in meshes:
   if ob.hide_render:continue
   oe=ob.evaluated_get(dg);inv=ob.matrix_world.inverted();obs.append((ob,oe,inv,inv@origin))
  for x,y in zip(xx,yy):
   ray=np.array([(x+.5-cx)/fx,(y+.5-cy)/fy,1.]);ray=ray@R;dv=B(ray).normalized();best=1.e9;chosen=None
   for ob,oe,inv,org in obs:
    r=(inv.to_3x3()@dv).normalized();ok,loc,_,face=oe.ray_cast(org,r,distance=4000.)
    if not ok:continue
    w=ob.matrix_world@loc;l=(w-origin).length
    if l<best:best=l;chosen=ob.name
   hit[chosen or 'no hit']+=1
   if chosen:distances.setdefault(chosen,[]).append(best)
  for k,vv in distances.items():
   if k not in obReport:
    ob=bpy.data.objects[k];bb=np.asarray([list(ob.matrix_world@Vector(z)) for z in ob.bound_box]);obReport[k]={'boundsBlenderMin':bb.min(0).tolist(),'boundsBlenderMax':bb.max(0).tolist(),'faceCount':len(ob.data.polygons)}
  row={'tower':name,'variant':v,'rays':len(xx),'localCandidateMeshCount':len(obs),'frontmostCounts':dict(hit),'medianDistanceByObject':{k:float(np.median(vv)) for k,vv in distances.items()}};rows.append(row);print(row,flush=True)
(p/'occlusion-1373-public.json').write_text(json.dumps({'rows':rows,'frontmostObjectBounds':obReport,'limits':'Physical mesh ray intersection in geographically relevant mesh bounds. Render-hidden objects excluded; shader transparency not evaluated. No color input or mesh deletion. Use actual reserve render to verify visible effect.'},indent=2))
