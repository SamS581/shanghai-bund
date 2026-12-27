"""Audit the existing tower's actual broad shaft wall polygons, excluding projected texture planes."""
import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-guangming-shaft-1778';ob=bpy.data.objects['1651 Bright source-consistent physical crown'];v=np.asarray([tuple(ob.matrix_world@q.co)for q in ob.data.vertices])[:,[0,2,1]];v[:,2]*=-1
# Broad near-vertical main-wall triangles, identify distinct planes by rounded normal and offset.
fac=[];counts={}
for p in ob.data.polygons:
 q=v[list(p.vertices)];yy=q[:,1];m=ob.data.materials[p.material_index].name
 if yy.min()<23 or yy.max()>145 or 'stone' not in m.lower():continue
 N=np.cross(q[1]-q[0],q[2]-q[0]);area=np.linalg.norm(N)/2
 if area<10 or abs(N[1])/np.linalg.norm(N)>.05:continue
 n=N[[0,2]];n/=np.linalg.norm(n)
 if n[0]<0:n=-n
 c=float(n@q[0,[0,2]])
 fac.append({'polygon':p.index,'areaM2':float(area),'normalXZ':n.tolist(),'offset':c,'vertsXYZ':q.tolist(),'material':m})
(O/'existing-shaft-faces-public.json').write_text(json.dumps({'limits':'Broad existing shaft stone polygons only, area>=10m2; tiny window details excluded.','faces':fac},indent=2));print(len(fac))
for a in sorted(fac,key=lambda q:-q['areaM2'])[:14]:print(a['areaM2'],a['normalXZ'],a['offset'],a['vertsXYZ'])
