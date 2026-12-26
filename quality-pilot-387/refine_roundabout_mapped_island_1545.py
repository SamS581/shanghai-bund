"""Use exact OSM central-island geometry instead of poorly restricted
photo circle fit, compare independent source picks. Re-filter candidate
2023/2026 corroborated paint segments outside actual mapped grass."""
from pathlib import Path
import json,numpy as np,xml.etree.ElementTree as ET
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ring-road-geometry-1545';D.mkdir(exist_ok=True)
g=json.load(open(P/'journey-map-plan-1493-public.json'));o=g['originWGS84'];r=ET.parse(P/'map/pearl-context.osm').getroot();N={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in r.findall('node')};w=next(w for w in r.findall('way')if w.get('id')=='165367190');a=np.array([N[q.get('ref')]for q in w.findall('nd')]);a[:,0]=(a[:,0]-o['lon'])*o['metersPerDegLon'];a[:,1]=(o['lat']-a[:,1])*o['metersPerDegLat'];m=np.linalg.lstsq(np.c_[2*a[:-1],np.ones(len(a)-1)],(a[:-1]**2).sum(1),rcond=None)[0];center=m[:2];radius=float(np.median(np.linalg.norm(a-center,axis=1)))
fit=json.load(open(P/'pearl-ring-aerial-fit-1521/ring-aerial-fit-1521-public.json'));C=np.array(fit['cameraCandidateXYZ']);F=np.array(fit['cameraForwardCandidate']);rr=np.cross(F,[0,1,0]);rr/=np.linalg.norm(rr);up=np.cross(rr,F);ro=fit['parameters'][4];rr,up=rr*np.cos(ro)+up*np.sin(ro),up*np.cos(ro)-rr*np.sin(ro);fx=1000*35/35.7*fit['parameters'][5];cy=1000*6336/9504/2+fit['parameters'][6]
def project(xz,y=-3.18):
 v=np.c_[xz[:,0],np.full(len(xz),y),xz[:,1]]-C;d=v@F;return np.stack([500+fx*(v@rr)/d,cy-fx*(v@up)/d],1)
obs=np.array([[477,355],[420,361],[382,378],[357,405],[361,432],[388,457],[438,473],[477,477],[523,472],[560,455],[587,429],[594,405],[579,388],[550,373],[515,361]],float);theta=np.linspace(0,2*np.pi,1440);uv=project(center+radius*np.stack([np.cos(theta),np.sin(theta)],1));err=cKDTree(uv).query(obs)[0];old=json.load(open(P/'ring-road-geometry-1540/ring-road-1540-public.json'));selected=[]
for q in old['paintSegments']:
 a0=np.array(q['startXZ']);b=np.array(q['endXZ']);L=np.linalg.norm(b-a0);pts=np.linspace(a0,b,max(10,int(L/.10)));dist=np.linalg.norm(pts-center,axis=1)
 if np.min(dist)>radius+.6:selected.append(q)
 else:
  # Keep only contiguous outer portion of actual line outside grass.
  ok=dist>radius+.6;idx=np.flatnonzero(np.diff(np.r_[False,ok,False].astype('i1'))!=0)
  for a0,b0 in idx.reshape(-1,2):
   if b0-a0<10:continue
   s=pts[a0];e=pts[b0-1];L1=np.linalg.norm(e-s);selected.append({**q,'startXZ':s.tolist(),'endXZ':e.tolist(),'lengthM':float(L1)})
rep={'mappedGrassWay':'https://www.openstreetmap.org/way/165367190','centerXZ':center.tolist(),'radiusM':radius,'mapNodeMedianRadialDeviationM':float(np.median(abs(np.linalg.norm(a-center,axis=1)-radius))),'sourceReserveMedianPx':float(np.median(err[np.arange(len(obs))%4==1])),'priorWeakPhotoFitReserveMedianPx':old['islandReserveMedianPx'],'retainedCorroboratedStripeSegments':len(selected),'retainedPaintLengthM':sum(q['lengthM']for q in selected),'trimmedOriginalSegmentCount':old['recentCorroboratedSegments'],'paintSegments':selected,'limits':'Exact mapped grass outline in shared geographic frame; edge contour from archival aerial only approximate independent check. 2026 contrast-correlated paint segment candidates clipped against mapped island, not a survey or traffic navigation system.'}
(D/'mapped-roundabout-1545-public.json').write_text(json.dumps(rep,indent=2))
im=Image.open(P/'licensed-reference-1518/pearl_ring_aerial_2023.jpg').convert('RGB').resize((1000,667));d=ImageDraw.Draw(im);d.line([tuple(q)for q in uv],fill='#42ef91',width=3)
for q in selected:
 p=project(np.array([q['startXZ'],q['endXZ']]),-3.40);d.line([tuple(z)for z in p],fill='#ffcf52',width=2)
d.rectangle((0,0,1000,27),fill='#19232b');d.text((7,7),'Mapped grass island (green), 2026 cross-view corroborated 2023 road stripe candidates (gold)',fill='white');im.save(D/'mapped-road-proof-1545-private.jpg',quality=93);print({k:v for k,v in rep.items()if k!='paintSegments'},flush=True)
