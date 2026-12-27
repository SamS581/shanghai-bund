import bpy,numpy as np,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';q=np.load(O/'stairwall-guard-post-triangulated-private.npz');F=q['foot'];T=q['top'];c=F.mean(0);v=np.mean(np.diff(F,axis=0),axis=0);v[1]=0;v/=np.linalg.norm(v);n=np.array([v[2],0,-v[0]]);u=(F-c)@v
ob=bpy.data.objects['1742 source-constrained long recessed stair and guard'];P=np.array([ob.matrix_world@k.co for k in ob.data.vertices]);P=P[:,[0,2,1]];P[:,2]*=-1;groups={}
for p in ob.data.polygons:
 a=P[np.array(p.vertices)];mean=a.mean(0);along=np.dot(mean-c,v);side=np.dot(mean-c,n)
 if not (u.min()-.7<along<u.max()+.7 and abs(side)<.9 and -3.05<mean[1]<-.7):continue
 m=ob.data.materials[p.material_index].name;g=groups.setdefault(m,[]);g.append([float(along),float(side),float(mean[1]),float(a[:,1].min()),float(a[:,1].max()),int(p.index)])
for k,a in groups.items():
 aa=np.array(a);print(k,len(a),'min',np.round(aa[:,:5].min(0),3),'max',np.round(aa[:,:5].max(0),3))
(O/'stairwell-guard-mesh-audit-private.json').write_text(json.dumps({'lineCenter':c.tolist(),'direction':v.tolist(),'normal':n.tolist(),'postAlongBounds':u.tolist(),'materialGroups':groups},indent=2))
