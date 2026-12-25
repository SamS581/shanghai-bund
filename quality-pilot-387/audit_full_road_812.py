"""Extract mapped full road footprint and continuous horizontal sections
from existing scene. No new road geometry or lanes asserted by this audit.
"""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'road-route-812';d.mkdir(exist_ok=True)
o=bpy.data.objects['mapped road west/east carriageways'];polys=[];rows=[]
for f in o.data.polygons:
 V=np.array([o.matrix_world@o.data.vertices[i].co for i in f.vertices]);V=V[:,[0,2,1]];V[:,2]*=-1;polys.append(V)
for z in np.arange(-255,280,1.):
 # Intersect polygons and merge adjoining cross-sections. Gaps greater
 # than 0.4m are explicitly tracked rather than spanning the whole width.
 ints=[]
 for V in polys:
  if not V[:,2].min()<=z<=V[:,2].max():continue
  Q=[]
  for a,b in zip(V,np.roll(V,-1,axis=0)):
   if min(a[2],b[2])<=z<=max(a[2],b[2]) and abs(a[2]-b[2])>1e-6:
    Q.append(a+(b-a)*(z-a[2])/(b[2]-a[2]))
  if len(Q)>=2:
   Q=np.array(Q);ints.append([float(Q[:,0].min()),float(Q[:,0].max()),float(np.median(Q[:,1]))])
 ints.sort()
 merged=[]
 for a,b,y in ints:
  if merged and a<=merged[-1][1]+.4:
   merged[-1][1]=max(b,merged[-1][1]);merged[-1][2]=(merged[-1][2]+y)*.5
  elif b-a>.4:merged.append([a,b,y])
 if merged:rows.append({'station':float(z),'intervals':merged})
(d/'mapped-812-private.json').write_text(json.dumps(rows,indent=2))
widths=[max(b-a for a,b,y in q['intervals']) for q in rows]
print('812',len(rows),rows[0],rows[-1],np.percentile(widths,[0,25,50,75,100]),flush=True)
