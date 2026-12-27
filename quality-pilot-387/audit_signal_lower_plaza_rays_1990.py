"""Map source-visible lower plaza to current exact physical ground.
Training-only ray geometry; no reserved colors or model-directed paint.
"""
import bpy,numpy as np,json,collections,math
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(v):return Vector((v[0],-v[2],v[1]))
def mp(v):return np.array([v.x,v.z,-v.y])
rows=[62,63,65,67,68,69];allP=[];allUV=[];allI=[];counts={};detail={}
for i in rows:
 hist=collections.Counter();P=[];pix=[]
 for y in range(345,601,8):
  for x in range(435,900,8):
   v=np.array([(x*2+.5-K[0,2])/K[0,0],(y*2+.5-K[1,2])/K[1,1],1.])@A
   hit,l,n,ix,o,ma=s.ray_cast(deps,w(C[i]),w(v).normalized(),distance=80)
   if not hit or n.z<.75:continue
   ob=o.evaluated_get(deps);m=ob.data.materials[ob.data.polygons[ix].material_index].name
   if l.z>C[i,1]-3:continue
   hist[m]+=1
   if any(v in m for v in ['lower stone and city land','inferred local pale plaza backing','source-informed pale plaza apron']):
    P.append(mp(l));pix.append([x,y]);allP.append(mp(l));allUV.append([x,y]);allI.append(i)
 counts[i]={'materialHitCounts':dict(hist),'lowerStoneSamples':len(P)}
 print(i,counts[i],flush=True)
 if P:detail[i]={'bounds':np.percentile(P,[0,5,50,95,100],axis=0).tolist()}
np.savez_compressed(O/'lower-plaza-training-ground-ray-private.npz',points=np.array(allP),uv=np.array(allUV),rows=np.array(allI))
(O/'lower-plaza-ground-ray-private.json').write_text(json.dumps({'counts':counts,'bounds':detail},indent=2))
