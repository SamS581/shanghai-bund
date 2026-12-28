"""Trace existing geometry visible in approximate source angular warm facade
regions. Source camera and appearance are not photometrically calibrated.
Only audit, no modification of a model or light."""
from pathlib import Path
import bpy,numpy as np,json,collections
from mathutils import Vector,Euler
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();Q=np.load(R/'nearby-night-facade-pixels-private.npz');out={};priv={}
for k in ['0','2']:
 D=json.loads((R/f'nearby-night-optic-fit-{k}-private.json').read_text());c=Vector(D['cameraXYZ']);M=Euler(D['rotation']).to_matrix();f=D['lensMm']*330/36;cnt=collections.Counter();behind=collections.Counter();mat=collections.Counter();pts=[]
 for x,y in Q[f'pixels{k}']:
  direction=(M@Vector(((float(x)+.5-165)/f,-(float(y)+.5-124)/f,-1))).normalized();start=c
  for j in range(12):
   hit,l,n,ix,o,ma=s.ray_cast(deps,start,direction,distance=2500)
   if not hit:
    if j==0:cnt['SKY']+=1
    break
   name=o.name
   if j==0:
    cnt[name]+=1
    if o.type=='MESH' and 0<=ix<len(o.data.polygons):
     mi=o.data.polygons[ix].material_index
     if mi<len(o.data.materials)and o.data.materials[mi]:mat[o.data.materials[mi].name]+=1
    pts.append({'uv':[int(x),int(y)],'object':name,'hit':list(l),'distanceM':float((l-c).length)})
   else:behind[name]+=1
   if j>=1 and not any(t in name.lower()for t in ('leaf','canopy','tree','foliage','visitor','person','billboard')):break
   start=l+direction*.035
 out[k]={'samples':int(len(Q[f'pixels{k}'])),'visibleObjects':dict(cnt.most_common(25)),'visibleMaterials':dict(mat.most_common(25)),'behindOccluders':dict(behind.most_common(15))}
 priv[k]=pts;print(k,out[k],flush=True)
(R/'nearby-night-facade-visibility-private.json').write_text(json.dumps(priv,indent=2))
(R/'nearby-night-facade-visibility-public.json').write_text(json.dumps({'limits':'Source sky/roof angular alignment approximate; warm photo regions ray-classified, not proof of surface identity.','views':out},indent=2))
