"""Actual existing tree-object duplication and ground support audit for
independently measured mature canopy group. No new geometry."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-mature-canopy-candidate';O.mkdir(exist_ok=True);s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();pts={'peak':[105.43,14.14,432.04],'leftShoulder':[104.36,9.35,445.62],'saddle':[111.79,9.46,410.05]}
def local(v):return np.array([v[0],v[2],-v[1]],float)
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
report={'limits':'Actual first-hit rays and existing scene bounding/nearest vertex diagnostics, not surveyed tree or trunk locations. Candidate large group depth unidentified. No scene changes.','candidateAnchors':pts,'nearExistingFoliage':[],'supportRays':[]}
for o in s.objects:
 if o.type!='MESH' or o.hide_render or not any(k in o.name.lower() for k in ('tree','foliage','canopy','mature','trunk','shrub','hedge','vegetation')):continue
 v=np.array([local(o.matrix_world@Vector(a))for a in o.bound_box]);lo=v.min(0);hi=v.max(0);ds={k:float(np.linalg.norm(np.maximum(np.maximum(lo-q,np.array(q)-hi),0)))for k,q in pts.items()}
 if min(ds.values())>50:continue
 vt=np.array([local(o.matrix_world@q.co)for q in o.data.vertices]);nearest={k:float(np.linalg.norm(vt-np.array(q),axis=1).min())if len(vt)else None for k,q in pts.items()}
 report['nearExistingFoliage'].append({'name':o.name,'vertices':len(vt),'bounds':(lo.tolist(),hi.tolist()),'anchorBBoxDistance':ds,'anchorNearestVertexDistance':nearest})
for k,q in pts.items():
 for offset in [-3,0,3]:
  xyz=np.array(q)+[offset,8,0];p=w(xyz);hit,loc,n,ix,ob,M=s.ray_cast(dg,p,Vector((0,0,-1)),distance=50)
  row={'anchor':k,'horizontalOffsetM':offset,'firstHit':None}
  if hit:row['firstHit']={'object':ob.name,'xyz':local(loc).tolist()}
  # Existing object or building at crown point is an obstacle; ground ray from Y=0 reveals mapped terrain or road.
  p=w([xyz[0],0.,xyz[2]]);hit,loc,n,ix,ob,M=s.ray_cast(dg,p,Vector((0,0,-1)),distance=20)
  row['lowRay']=None if not hit else {'object':ob.name,'xyz':local(loc).tolist()}
  report['supportRays'].append(row)
# Identify dark lower-road pixels without hiding actual structure. Same diagnostic camera pose as CP1718.
q=next(z for z in json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-public.json'))['cameraDiagnostics']if z['name']=='mapped-footway');C=np.array(q['xyz']);target=np.array([170.,-1.8,497.]);F=target-C;F/=np.linalg.norm(F);R=np.cross(F,[0,1,0]);R/=np.linalg.norm(R);U=np.cross(R,F);from collections import Counter
counts=Counter();rows=[]
for px in np.linspace(0.05,0.95,26):
 for py in np.linspace(.55,.88,14):
  D=F+R*((px-.5)*36/30)+U*((.5-py)*36/30*533/800);b,p,n,ix,ob,m=s.ray_cast(dg,w(C),w(D).normalized(),distance=140)
  if not b:counts[('none','none')]+=1;continue
  mt=ob.data.materials[ob.data.polygons[ix].material_index].name if ob.type=='MESH'and 0<=ix<len(ob.data.polygons) and len(ob.data.materials) else 'unknown';counts[(ob.name,mt)]+=1
  rows.append({'px':float(px),'py':float(py),'hit':ob.name,'material':mt,'xyz':local(p).tolist()})
report['lowerStreetDarkRegionRayAudit']={'pose':q,'target':target.tolist(),'histogram':[{'object':k[0],'material':k[1],'count':v}for k,v in counts.most_common(30)],'sampleCount':364}
(O/'mature-canopy-existing-audit-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

