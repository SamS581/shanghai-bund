"""Inspect existing render-visible physical hotel material-group geometry.
No modifications. Use exact adjacent shell, not a free-floating reconstructed plane.
"""
import bpy,numpy as np,json,collections
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-hotel-renderable-shell-1928';R=json.load(open(O/'hotel-facet-endpoints-public.json'))
o=bpy.data.objects['1759 Oriental Hotel native geometry constrained exterior'];M=o.matrix_world
P=json.load(open(J/'signal-hotel-window-relief-1923/hotel-relief-plan-public.json'));C=np.array(P['wallCentreXZ']);t=np.array(P['alongXZ']);n=np.array(P['facingXZ']);B=np.stack([t,n],axis=1)
V=np.asarray([tuple(M@v.co)for v in o.data.vertices]);UD=(V[:,[0,1]]*np.array([1,-1])-C)@B;UVD=np.stack([UD[:,0],V[:,2],UD[:,1]],1)
rep={'limits':'Actual original existing hotel physical faces. Material classifications and surface extents; not survey. All geometry intact.','materials':[],'visibleFacets':[]}
for mi,m in enumerate(o.data.materials):
 q=[p for p in o.data.polygons if p.material_index==mi];ifaces=[p.index for p in q]
 centers=np.asarray([UVD[list(p.vertices)].mean(0) for p in q])
 if len(centers):
  rep['materials'].append({'materialIndex':mi,'name':m.name if m else None,'faceCount':len(q),'centreBoundsUVD':[centers.min(0).tolist(),centers.max(0).tolist()]})
for a in R:
 pts=np.asarray(a['vertices']);p0=pts[0,[0,2]];p1=pts[1,[0,2]];axis=(p1-p0)/np.linalg.norm(p1-p0);normal=np.array([axis[1],-axis[0]]);
 if normal[1]<0:normal=-normal
 dx=UD-p0;along=dx@axis;signed=dx@normal;L=np.linalg.norm(p1-p0);groups={}
 for p in o.data.polygons:
  ids=list(p.vertices);ss=signed[ids];aa=along[ids];h=V[ids,2]
  if (aa.mean()<-.25 or aa.mean()>L+.25 or h.mean()<34 or h.mean()>65 or abs(ss.mean())>1.5):continue
  mi=p.material_index;mat=o.data.materials[mi].name;v=groups.setdefault(mat,[]);v.append([float(aa.mean()),float(h.mean()),float(ss.mean()),float(np.ptp(aa)),float(np.ptp(h))])
 rep['visibleFacets'].append({'name':a['name'],'lengthM':L,'groups':{k:{'count':len(v),'medianAlongHeightDepthWidthHeight':np.median(v,axis=0).tolist(),'centersPrivateLocal':v if 'glass' in k.lower()else []}for k,v in groups.items()}})
(O/'hotel-physical-window-audit-public.json').write_text(json.dumps(rep,indent=2));print([(q['name'],q['faceCount'])for q in rep['materials']])
