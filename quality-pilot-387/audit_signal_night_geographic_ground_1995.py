"""Diagnose possible missing deck near actual night source positions.
GPS sources are priors, not survey; ground ray audit compares scene levels."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();Q=np.load(R/'local-canopy-calibrated-private.npz');C=Q['C'];D=json.loads((R/'nearby-night-geographic-priors-private.json').read_text())['anchors']
def probe(p,dy):
 x,z=p;start=Vector((x,-z,dy+5));out=[]
 for j in range(25):
  hit,l,n,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=18)
  if not hit:break
  if n.z>.65:out.append({'height':float(l.z),'name':o.name})
  start=l+Vector((0,0,-.025))
 return out
out=[];forpub=[]
for i,a in enumerate(D):
 k=a['nearestDuskIndex'];c=C[k];p=np.asarray(a['priorLocalXZ']);v=p-c[[0,2]];r=[]
 for f in np.linspace(0,1,11):
  pt=c[[0,2]]+f*v;g=probe(pt,c[1]);r.append({'fraction':float(f),'ground':g})
 primary=[h for h in r[0]['ground'] if h['height']<c[1]-.2];ref=primary[0]['height'] if primary else None
 first=[h for h in r[-1]['ground'] if h['height']<c[1]-.2];target=first[0]['height']if first else None
 out.append({'sourceIndex':i,'nearestDuskIndex':k,'line':r,'primaryGround':ref,'targetGround':target,'deltaM':target-ref if target is not None and ref is not None else None})
 forpub.append({'sourceIndex':i,'separationM':a['nearestDuskDistanceM'],'deckRelativeGroundDeltaM':target-ref if target is not None and ref is not None else None,'primarySupportClass':primary[0]['name']if primary else None,'targetSupportClass':first[0]['name']if first else None})
 print(i,forpub[-1],flush=True)
(R/'nearby-night-ground-audit-private.json').write_text(json.dumps(out,indent=2))
(R/'nearby-night-ground-audit-public.json').write_text(json.dumps({'limits':'GPS priors only. Height difference means a scene support mismatch, not proved real deck survey.','rows':forpub},indent=2))
