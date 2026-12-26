"""Map-plan ray diagnostic at exact 1591 actual camera orientations.
Not a scene raycast: only intersections with mapped footprint edges, no heights.
"""
from pathlib import Path
import json,numpy as np,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;B=P/'dongchang-elevated-passage-candidate';a=np.load(B/'engineering-profile-variant/centerline-private-reference.npz')
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];r=ET.parse(P/'map/journey-corridor.osm').getroot();n={x.get('id'):np.array([(float(x.get('lon'))-o['lon'])*o['metersPerDegLon'],-(float(x.get('lat'))-o['lat'])*o['metersPerDegLat']])for x in r.findall('node')}
def path(st):return np.array([np.interp(st,a['station'],a['xz'][:,0]),np.interp(st,a['station'],a['Y']),np.interp(st,a['station'],a['xz'][:,1])])
def poly(id):
 w=r.find("way[@id='%s']"%id);return np.array([n[x.get('ref')]for x in w.findall('nd')])
def inside(q,p):
 x,z=q;xx=p[:,0];zz=p[:,1];b=((zz[:-1]>z)!=(zz[1:]>z))&(x<(xx[1:]-xx[:-1])*(z-zz[:-1])/(zz[1:]-zz[:-1]+1e-15)+xx[:-1]);return bool(b.sum()%2)
# Unlabelled outer ways of actual apartment relations included.
rel={'964405390':'12966760','964405395':'12966761'}
polys=[]
for w in r.findall('way'):
 t={x.get('k'):x.get('v')for x in w.findall('tag')};wid=w.get('id')
 if not ('building'in t or wid in rel):continue
 p=poly(wid)
 if len(p)<4:continue
 if wid in rel:t['building']='apartments';t['relation']=rel[wid]
 polys.append((wid,p,t))
obs=[]
for st in [304.,255.]:
 C=path(st)+[0,1.65,0];f=path(st-13)-path(st);f[1]-=.12;f/=np.linalg.norm(f);rt=np.cross(f,[0,1,0]);rt/=np.linalg.norm(rt)
 rays=[]
 for pix in [384,420,460,500,540,580,620,660,700,740,767]:
  d=(f+rt*(pix-384)/512)[[0,2]];d/=np.linalg.norm(d);hits=[]
  for wid,p,t in polys:
   if np.min(np.linalg.norm(p-C[[0,2]],axis=1))>500:continue
   e=np.diff(p,axis=0);v=p[:-1]-C[[0,2]]
   den=d[0]*e[:,1]-d[1]*e[:,0]; good=abs(den)>1e-8
   u=(v[:,0]*e[:,1]-v[:,1]*e[:,0])/np.where(good,den,1)
   h=(v[:,0]*d[1]-v[:,1]*d[0])/np.where(good,den,1)
   m=(u>0)&(h>=0)&(h<=1)&good
   if m.any():hits.append(dict(distanceM=float(u[m].min()),wayId=wid,tags=t))
  rays.append(dict(pixelX=pix,nearestThreePlanHits=sorted(hits,key=lambda v:v['distanceM'])[:3]))
 obs.append(dict(stationM=st,actual1591CameraXYZ=C.tolist(),actual1591Heading=f.tolist(),rays=rays))
checks=[]
for wid in ['964405396','964405397','964405398','964405399','964405390','964405395','964405391','964405392','961322841','961322842','961322843','961322844','961322837','961322838','961322860']:
 q=poly(wid);checks.append(dict(wayId=wid,parcelVertexCounts={label:sum(inside(i,p)for i in q)for label,p in [('TomsonRiviera',poly('729214969')),('OceanOne',poly('729214970'))]},vertexCount=len(q),relationId=rel.get(wid)))
report=dict(status='geographic line-of-sight plan audit, not actual renderer hit test',camera=obs,parcelChecks=checks,limitations=['No height, scene occlusion or texture proof.','Four Ocean One and four Tomson apartment candidates are geographically source-informed; unlabelled neighboring structures not inferred as same buildings.'])
(ROOT/'actual1591-map-plan-ray-audit-public.json').write_text(json.dumps(report,indent=2));print('Saved',sum(len(v['rays'])for v in obs),'plan rays.')
