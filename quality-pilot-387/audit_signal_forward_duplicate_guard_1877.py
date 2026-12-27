"""Classify existing modeled river guard faces geometrically against new measured lamp alignment.
No scene changes. Distinguish nearby duplicate railing from existing retaining wall and other scene elements."""
import bpy,numpy as np,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-guard-audit-1877';O.mkdir(exist_ok=True)
s=bpy.context.scene;L=np.array([json.load(open(J/'signal-forward-rail-fit-1874/forward-rail-fit-public.json'))['pointsXYZ'][f'L{i}_shade']for i in range(1,5)])
a=L[0,[0,2]];b=L[-1,[0,2]];t=b-a;ln=np.linalg.norm(t);t/=ln;n=np.array([t[1],-t[0]])
ob=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];V=np.array([[q.x,q.z,-q.y]for v in ob.data.vertices for q in [ob.matrix_world@v.co]])
rr=[]
for p in ob.data.polygons:
 v=V[list(p.vertices)];along=(v[:,[0,2]]-a)@t;off=(v[:,[0,2]]-a)@n
 if along.max()< -4 or along.min()>ln+5 or off.max()<-4 or off.min()>4:continue
 rr.append({'face':p.index,'mat':p.material_index,'matName':ob.data.materials[p.material_index].name,'alongRange': [float(along.min()),float(along.max())],'offsetRange':[float(off.min()),float(off.max())],'Yrange':[float(v[:,1].min()),float(v[:,1].max())]})
(O/'existing-guard-audit-public.json').write_text(json.dumps({'limits':'Existing modeled guard face ranges relative to 4 source measured lamp centers; no deletion or claim surveyed fence.','lengthM':float(ln),'faces':rr},indent=2));print('faces',len(rr));from collections import Counter;print(Counter((q['mat'],q['matName'])for q in rr))
