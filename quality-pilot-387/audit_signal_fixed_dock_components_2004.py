"""Read-only audit local scenery components by actual material and connected
world-space vertex positions. No geometry changes or boarding feature."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from collections import defaultdict,Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';q=json.loads((R/'fixed-dock-physical-front-fit-private.json').read_text());W=lambda p:np.array([p[0],-p[2],p[1]],np.float64);a,b=[W(q['points'][k])for k in ('fasciaLeftTop','fasciaRightTop')];u=b-a;u[2]=0;L=np.linalg.norm(u);u/=L;v=np.array([-u[1],u[0],0.])
o=bpy.data.objects['1691 observed adjacent private dock visual-only'];m=o.data;V=np.array([tuple(o.matrix_world@x.co)for x in m.vertices]);par=np.arange(len(V))
def find(i):
 while par[i]!=i:par[i]=par[par[i]];i=par[i]
 return int(i)
def join(i,j):
 a,b=find(i),find(j)
 if a!=b:par[max(a,b)]=min(a,b)
keys={}
for i,p in enumerate(V):
 k=tuple(np.round(p*10000).astype(int))
 if k in keys:join(i,keys[k])
 else:keys[k]=i
for f in m.polygons:
 for i in f.vertices[1:]:join(f.vertices[0],i)
comps=defaultdict(list)
for f in m.polygons:comps[find(f.vertices[0])].append(f.index)
out=[]
for rid,fi in comps.items():
 ii=np.unique([i for k in fi for i in m.polygons[k].vertices]);pts=V[ii];p=pts-a;t=p@u;lat=p@v;z=pts[:,2];ma=Counter(m.materials[m.polygons[i].material_index].name for i in fi)
 out.append(dict(root=int(rid),faces=fi,materials=dict(ma),min=pts.min(0).tolist(),max=pts.max(0).tolist(),along=[float(t.min()),float(t.max())],lateral=[float(lat.min()),float(lat.max())]))
(R/'fixed-dock-component-audit-private.json').write_text(json.dumps(out,indent=2))
for k in out:
 if any('dock_white' in m or 'dock_gray' in m or 'dock_plank' in m for m in k['materials']):print(k['root'],len(k['faces']),k['materials'],np.round(k['min'],2),np.round(k['max'],2),np.round(k['along'],2),np.round(k['lateral'],2))
print('components',len(out),flush=True)
