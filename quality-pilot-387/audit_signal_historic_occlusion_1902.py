"""Actual Blender ray audit of training-visible masonry and classified foliage."""
import bpy,numpy as np,json,time,collections
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-forward-source-1868';O=J/'signal-historic-occlusion-1902';cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};S=json.load(open(O/'source-occlusion-samples-private.json'))
scene=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();out=[];counts=collections.defaultdict(collections.Counter)
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def w(p):return Vector((p[0],-p[2],p[1]))
for i,r in S.items():
 i=int(i);C,f,R,u,q=frame(i);Cw=w(C)
 for x,y,typ in r['samples']:
  d=f+(x-(q['W']-1)/2)*R/q['F']-(y-(q['H']-1)/2)*u/q['F'];d/=np.linalg.norm(d);hit,loc,no,face,ob,mat=scene.ray_cast(dg,Cw,w(d),distance=450);name=ob.name if hit else 'none'
  X=[loc.x,loc.z,-loc.y]if hit else None;counts[name][typ]+=1;out.append({'row':i,'xy':[x,y],'type':typ,'object':name,'hitXYZ':X})
 print(i,len(out),flush=True)
res={k:dict(v)for k,v in sorted(counts.items(),key=lambda q:-q[1]['masonry'])};print(json.dumps(res,indent=2));(O/'ray-hits-private.json').write_text(json.dumps(out));(O/'ray-counts-public.json').write_text(json.dumps(res,indent=2))
