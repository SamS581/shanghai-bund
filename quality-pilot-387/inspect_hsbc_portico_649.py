"""Identify existing authored portico meshes and connected components before
replacing with measured actual column geometry. Inspect only geometry, no
scene modification; avoid cutting walls or decorative architecture blindly."""
import bpy,numpy as np,json
from pathlib import Path
from collections import defaultdict
p=Path.cwd()/'quality-pilot-387';R=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));C=np.array(R['centerXZ']);ang=np.deg2rad(R['eastNormalAngleDeg']);E=np.array([np.cos(ang),np.sin(ang)]);N=np.array([np.sin(ang),-np.cos(ang)]);rows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or not o.name.startswith('landmark 178407325 part ') or o.hide_render or any('part '+str(k)+' ' in o.name for k in [623,637,643]):continue
 me=o.data;V=np.array([o.matrix_world@v.co for v in me.vertices]);P=V[:,[0,1]].copy();P[:,1]*=-1;ee=(P-C)@E;nn=(P-C)@N;y=V[:,2];adj=[[] for _ in V]
 for e in me.edges:
  i,j=e.vertices;adj[i].append(j);adj[j].append(i)
 visited=set();groups=[]
 for i in range(len(V)):
  if i in visited:continue
  group=[i];visited.add(i);stack=[i]
  while stack:
   u=stack.pop()
   for v in adj[u]:
    if v not in visited:visited.add(v);stack.append(v);group.append(v)
  a=np.array(group);zmin,zmax=float(y[a].min()),float(y[a].max());xmin,xmax=float(ee[a].min()),float(ee[a].max());nmin,nmax=float(nn[a].min()),float(nn[a].max())
  if zmax>3 and zmin<19 and xmax>-5 and xmin<4 and nmax>-13 and nmin<13:
   groups.append({'minVertexId':int(a.min()),'vertices':len(a),'eastRangeM':[xmin,xmax],'alongRangeM':[nmin,nmax],'heightRangeM':[zmin,zmax],'candidateTallColumn':bool(zmax-zmin>9 and xmax-xmin<4 and nmax-nmin<4)})
 rows.append({'object':o.name,'meshVertices':len(V),'nearPorticoComponents':groups})
(p/'hsbc-front-646/existing-portico-components-649-public.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
