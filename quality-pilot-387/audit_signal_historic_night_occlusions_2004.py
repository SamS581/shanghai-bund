"""Find visible geometry blocking the public historic reference view; no removal."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';d=json.load(open(R/'heritage-night-public-references/hsbc-customs-combined-fit-private.json'));C=np.array(d['position']);Q=np.array(d['frame']);w,h=d['sourceResolution'];f=d['parameters'][3];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();groups={'left':(30,250,300,650),'dome':(330,310,450,365),'HSBCfacade':(350,480,680,700),'customs':(730,400,805,630)}
result={}
for key,(xa,ya,xb,yb)in groups.items():
 counts=Counter();depth={};bounds={}
 for y in np.linspace(ya,yb,15):
  for x in np.linspace(xa,xb,15):
   direction=Q@np.array([(x-w/2)/f,(h/2-y)/f,1.]);direction/=np.linalg.norm(direction)
   hit,p,n,i,o,mat=s.ray_cast(deps,Vector(C),Vector(direction),distance=1500)
   if not hit:continue
   counts[o.name]+=1;depth.setdefault(o.name,[]).append(float(np.linalg.norm(np.asarray(p)-C)));bounds[o.name]=[list(o.matrix_world@Vector(v))for v in o.bound_box]
 result[key]=[dict(object=k,pixels=v,medianDepth=float(np.median(depth[k])),bounds=bounds[k])for k,v in counts.most_common(8)]
(R/'heritage-night-occlusions-private.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:[(a['object'],a['pixels'],a['medianDepth'])for a in v]for k,v in result.items()}))
