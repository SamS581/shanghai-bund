"""Actual BVH diagnostics for proposed west-shore lawn and source camera.
No scene mutation, no proposed access or scene culling."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';G=J/'signal-north-planting-border-candidate';T=J/'signal-tower-daylight-candidate-1709';O=J/'signal-local-ground-audit-1715';O.mkdir(exist_ok=True);s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def hit(C,dir,dist=100):
 o=w(C);d=w(dir).normalized();b,p,n,ix,ob,m=s.ray_cast(dg,o,d,distance=dist)
 if not b:return None
 return {'name':ob.name,'xyz':[p.x,p.z,-p.y],'distance':float((p-o).length),'face':int(ix)}
g=json.load(open(G/'north-planting-border-public.json'));origin=np.array(g['originXZ']);d=np.array(g['directionXZ']);n=np.array(g['normalXZ']);s0,s1=g['stationRangeM'];oh,ol=g['hedgeGrassEdgeOffset'],g['promenadeGrassEdgeOffset'];Y=g['grassY'];rows=[]
for u in np.linspace(s0+.12,s1-.12,18):
 for v in np.linspace(ol+.08,oh-.08,6):
  xz=origin+d*u+n*v;q=[xz[0],Y,xz[1]]
  near=hit([xz[0],Y+.1,xz[1]],[0,-1,0],14);above=hit([xz[0],Y+8,xz[1]],[0,-1,0],22)
  up=hit([xz[0],Y-.1,xz[1]],[0,1,0],1)
  rows.append({'station':float(u),'edgeOffset':float(v),'q':q,'near':near,'above':above,'nearUp':up,'targetMinusNearY':Y-near['xyz'][1] if near else None})
sites=[]
for i,q in enumerate(g['approximateHedgeSitesXYZ']):
 near=hit([q[0],q[1]+.1,q[2]],[0,-1,0],14);above=hit([q[0],q[1]+8,q[2]],[0,-1,0],22);sites.append({'i':i,'q':q,'near':near,'above':above,'targetMinusNearY':q[1]-near['xyz'][1] if near else None})
q=json.load(open(T/'commons163-165-near-pose-private.json'))['163'];c=q['centerBlender'];C=[c[0],c[2],-c[1]];F=q['forwardBlender'];F=[F[0],F[2],-F[1]];cams=[{'name':'invalid-source163-pose','xyz':C,'forwardFirstHit':hit(C,F)}]
for name,xz,target in [('mapped-footway',[117.7193,532.7007],[156,1,503]),('door-5m',[164.4021,513.9445],[161.448,-3.8,509.911]),('door-6m',[164.9930,514.7513],[161.448,-3.8,509.911])]:
 h=hit([xz[0],5,xz[1]],[0,-1,0],20)
 if h:
  C=[xz[0],h['xyz'][1]+1.65,xz[1]];F=np.array(target)-C;f=hit(C,F);cams.append({'name':name,'xyz':C,'ground':h,'forwardFirstHit':f,'target':target,'eyeHeightM':1.65})
 else:cams.append({'name':name,'ground':None})
v=[q['targetMinusNearY'] for q in rows if q['targetMinusNearY']is not None];from collections import Counter
rep={'limits':'First-hit physical scene only, not proof of real corridor access. Positive support gap requires measured/source-supported infill; avoid floating lawn. Near-up catches potential original floor above desired level. No changes made.','lawnSamples':len(rows),'lawnNearHitNames':Counter(q['near']['name']if q['near'] else 'none' for q in rows),'lawnAboveHitNames':Counter(q['above']['name']if q['above'] else 'none' for q in rows),'gapM_min_median_max':[float(min(v)),float(np.median(v)),float(max(v))]if v else None,'lawnRows':rows,'shrubSites':sites,'cameraDiagnostics':cams}
(O/'near-ground-audit-private.json').write_text(json.dumps(rep,indent=2));agg={k:v for k,v in rep.items()if k!='lawnRows'};(O/'near-ground-audit-public.json').write_text(json.dumps(agg,indent=2));print(json.dumps(agg,indent=2),flush=True)
