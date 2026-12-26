"""Actual exterior first-hit audit for rejected northwestern night view.
No render, instead identify which material/object actually produces the
pale skyline and test source-constrained Pearl visibility from the gallery.
Candidate diagnostic only."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from collections import Counter
p=Path.cwd()/'quality-pilot-387';src=(p/'render_shanghai_gallery_night_1636.py').read_text();exec(compile(src.split("s.render.use_simplify=True;s.cycles.texture_limit_render=")[0].replace("O=D7/'actual-1636-night'","O=D7/'actual-1638-night-audit-setup'"),'night_candidate_setup','exec'));O=D7/'actual-1638-night-audit';O.mkdir(exist_ok=True)
# Hidden source proxies excluded from direct casts. Material attribution
# for actual first opaque exterior after the double pane.
for ob0 in s.objects:
 if ob0.hide_render:
  try:ob0.hide_set(True)
  except:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def cast(origin,direction,dist=15000):
 result=[];a=origin.copy();travel=0
 for _ in range(22):
  hit,pt,n,idx,o,_=s.ray_cast(dg,a,direction,distance=max(.1,dist-travel));
  if not hit:break
  travel=float((pt-origin).length);ob0=o.original if hasattr(o,'original') else o;mat=None;mi=None
  if o.type=='MESH' and 0<=idx<len(o.data.polygons):
   mi=o.data.polygons[idx].material_index
   if mi<len(o.data.materials) and o.data.materials[mi]:mat=o.data.materials[mi].name
  result.append({'object':ob0.name,'material':mat,'materialIndex':mi,'distanceM':travel,'pointWorld':[float(pt.x),float(pt.z),float(-pt.y)]})
  if (ob0.name.startswith('1609 actual 118F') and mi==4) or ob0.hide_render:a=pt+direction*.03;continue
  break
 return result
# Fixed camera audit at original actual view and independently aimed view.
axis=T['axisXZ'];targets={'Pearl top':[axis[0],T.get('topY',464.57),axis[1]],'Pearl upper sphere':[axis[0],274.82756,axis[1]],'Pearl lower sphere':[axis[0],92.96218,axis[1]]}
results={};frame=cam.data.view_frame(scene=s)
for case in ['prior-northwest-wide','pearl-aimed']:
 if case=='pearl-aimed':
  aim=np.array([axis[0],245.,axis[1]]);direction=world(aim-CN).normalized();cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 # Camera-space ray direction built from the real view-plane bounds.
 coords=np.array([tuple(v) for v in cam.data.view_frame(scene=s)]);x0,x1=coords[:,0].min(),coords[:,0].max();y0,y1=coords[:,1].min(),coords[:,1].max();z=float(coords[:,2].mean());R=cam.matrix_world.to_quaternion();origin=cam.location.copy();rays=[]
 for iy in range(14):
  for ix in range(22):
   dx=x0+(ix+.5)/22*(x1-x0);dy=y0+(iy+.5)/14*(y1-y0);u=R@Vector((dx,dy,z)).normalized();hits=cast(origin,u);rays.append({'x':ix,'y':iy,'lastHit':hits[-1]if hits else None,'path':hits})
 targetrows={}
 for k,pos in targets.items():
  tg=world(pos);d0=tg-origin;proj=world_to_camera_view(s,cam,tg);targetrows[k]={'ndc':list(proj),'targetM':d0.length,'rayHits':cast(origin,d0.normalized(),d0.length+1.)}
 exterior=[r['lastHit']for r in rays if r['lastHit'] and r['lastHit']['distanceM']>50];counts=dict(Counter(x['object']for x in exterior));mats=dict(Counter(x['material']or 'unknown'for x in exterior));results[case]={'cameraWorld':CN.tolist(),'cameraQuaternionXY':list(cam.matrix_world.to_quaternion()),'exteriorHits':len(exterior),'actualFirstExteriorObjects':counts,'actualFirstExteriorMaterials':mats,'targetRays':targetrows,'rays':rays}
 print(case,counts,mats,flush=True)
(O/'night-exterior-rays-public.json').write_text(json.dumps({k:{a:b for a,b in r.items()if a!='rays'}for k,r in results.items()},indent=2));(O/'night-exterior-rays-private.json').write_text(json.dumps(results));print('actual diagnostic complete',flush=True)
