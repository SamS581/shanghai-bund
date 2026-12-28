"""Find physically supported sidewalk/road-edge bases for two confirmed
streetlight heads. Source head positions measured, bases/arm profile inferred.
Do not force a base into traffic or the walk corridor."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'northern-road-lamp-refined-private.json').read_text());Q=np.load(R/'northern-lawn-landward-calibration-private.npz');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();res={}
route=Q['C'][:,[0,2]]
def ground(x,z,y):
 p=Vector((x,-z,y+.5))
 for _ in range(40):
  hit,l,n,ix,o,ma=s.ray_cast(deps,p,Vector((0,0,-1)),distance=24)
  if not hit:break
  if n.z>.65 and o.type=='MESH' and 0<=ix<len(o.data.polygons):
   j=o.data.polygons[ix].material_index;mat=o.data.materials[j]if j<len(o.data.materials)else None
   if mat and any(k in o.name.lower()for k in ('terrain','road','paving','ground','plaza','footway','walk','deck','land')):
    nm=mat.name;road='carriageway' in nm.lower() or 'road marking' in nm.lower()
    return float(l.z),o.name,nm,road
  p=l+Vector((0,0,-.025))
 return None
for k in ('head11','head28'):
 p=np.array(D[k]['point']);xy=p[[0,2]]
 if k=='head11':
  direction=np.array(D['visibleArm11Hint']['point'])[[0,2]]-xy;direction/=np.linalg.norm(direction)
 else:direction=None
 cand=[]
 for radius in np.arange(.4,3.61,.20):
  for ang in np.linspace(0,2*np.pi,36,endpoint=False):
   u=np.array([np.cos(ang),np.sin(ang)]);x,z=xy+radius*u;g=ground(x,z,p[1])
   if not g:continue
   h=p[1]-g[0];dist=float(np.min(np.linalg.norm(route-[x,z],axis=1)))
   if not 6<h<12 or dist<10:continue
   # Prefer non-road dark-neutral plaza/footway/mapped land; minimize
   # extension, and follow real visible curved arm hint where available.
   score=(4 if g[3]else 0)+abs(radius-(1.6 if k=='head11'else .8))+(2.0*(1-float(u@direction))if direction is not None else 0)
   cand.append({'baseLocal':[float(x),g[0],float(z)],'headLocal':p.tolist(),'groundObject':g[1],'groundMaterial':g[2],'onCarriageway':g[3],'armHorizontalSpanM':float(radius),'heightM':float(h),'routeClearanceM':dist,'score':score})
 cand.sort(key=lambda x:x['score']);res[k]={'candidateCount':len(cand),'baseCandidates':cand[:40]}
 if cand:print(k,'best',cand[:3],flush=True)
(R/'northern-road-lamp-base-candidates-private.json').write_text(json.dumps(res,indent=2));print('counts',{k:v['candidateCount']for k,v in res.items()},flush=True)
