"""Fit candidate low retail roof level to actual 2023 aerial source.
Three foreground blockers identified by actual shared-scene raycast.
Mapped footprints preserved, only height candidate; no building removed.
CNBH2020 heights corroborate old generic estimate but conflict with photo;
roof corner picks approximate, remaining two roofs weakly constrained."""
import numpy as np,json,xml.etree.ElementTree as ET,math
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ring-foreground-roofs-1535';D.mkdir(exist_ok=True);j=json.load(open(P/'journey-map-plan-1493-public.json'));o=j['originWGS84'];r=ET.parse(P/'map/pearl-context.osm').getroot();N={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in r.findall('node')};W={q.get('id'):q for q in r.findall('way')};fit=json.load(open(P/'pearl-ring-aerial-fit-1521/ring-aerial-fit-1521-public.json'));C=np.array(fit['cameraCandidateXYZ']);F=np.array(fit['cameraForwardCandidate']);rr=np.cross(F,[0,1,0]);rr/=np.linalg.norm(rr);up=np.cross(rr,F);ro=fit['parameters'][4];rr,up=rr*np.cos(ro)+up*np.sin(ro),up*np.cos(ro)-rr*np.sin(ro);fx=1000*35/35.7*fit['parameters'][5];cy=1000*6336/9504/2+fit['parameters'][6]
def poly(id):
 w=W[id];q=np.array([N[n.get('ref')]for n in w.findall('nd')]);q[:,0]=(q[:,0]-o['lon'])*o['metersPerDegLon'];q[:,1]=(o['lat']-q[:,1])*o['metersPerDegLat'];return q
def project(v,y):
 p=np.c_[v[:,0],np.full(len(v),y),v[:,1]]-C;d=p@F;return np.stack([500+fx*(p@rr)/d,cy-fx*(p@up)/d],1)
# Left/right roof corners and internal divider knees visible in the
# lower row of actual source. Manual approximate 1000px-scale picks.
v=poly('1211163027');idx=np.array([0,5,6,11]);obs=np.array([[679,652],[303,655],[303,618],[677,614]],float);train=np.array([True,False,True,True]);res=lambda x: (project(v[idx],x[0])[:,1]-obs[:,1])[train];f=least_squares(res,[1.0],bounds=(-1.2,7),loss='soft_l1',f_scale=3.);h=float(f.x[0]);old=[26.6,30.6,30.6]
# Adjacent 3026 and 5926 partly clipped or occluded. Bounds from low
# visible white canopy/green roof and deck, NOT exact roof surveys.
roofs=[{'id':'1211163027','oldRoofY':26.6,'candidateRoofY':h,'method':'fixed aerial pose, projected roof corner y fit','fitMedianVerticalPx':float(np.median(abs(project(v[idx],h)[:,1]-obs[:,1])[train])),'reserveVerticalPx':float(abs(project(v[idx],h)[:,1]-obs[:,1])[~train][0]),'oldReserveVerticalPx':float(abs(project(v[idx],26.6)[:,1]-obs[:,1])[~train][0]),'color':'green roof retail'},{'id':'1211163026','oldRoofY':30.6,'candidateRoofY':1.0,'method':'photo-confirmed low clipped green roof, candidate only','color':'green roof retail'},{'id':'166125926','oldRoofY':30.6,'candidateRoofY':2.0,'method':'photo-visible low white canopy volume, candidate only','color':'light roof pavilion'}]
rep={'roofs':roofs,'source':'https://commons.wikimedia.org/wiki/File:明珠环.jpg','actualAudit':json.load(open(P/'pearl-ring-physical-1523/ring-occlusion-1533-public.json')),'limits':'Approximate source pose not surveyed; one reserved roof corner, two weakly constrained heights. Candidate correction retains mapped footprints and is limited to new context, no deletion or overclaim actual roof dimensions. Need render and low-level source checks.'}
(D/'ring-foreground-roofs-1535-public.json').write_text(json.dumps(rep,indent=2));(D/'roof-polygons-1535-public.json').write_text(json.dumps({q['id']:poly(q['id']).tolist()for q in roofs}))
im=Image.open(P/'licensed-reference-1518/pearl_ring_aerial_2023.jpg').convert('RGB').resize((1000,667));d=ImageDraw.Draw(im)
for q in roofs:
 a=poly(q['id'])
 for y,color in [(q['oldRoofY'],'#ff4545'),(q['candidateRoofY'],'#16f783')]:
  uv=project(a,y);d.line([tuple(x)for x in uv],fill=color,width=3)
for z,(x,y) in enumerate(obs):d.ellipse((x-3,y-3,x+3,y+3),outline='#ffcd08'if train[z]else '#ff4aac',width=3)
d.rectangle((0,0,1000,30),fill='#1a2028');d.text((8,8),'Red: old generic roof; green: source-based candidate; orange/pink: fit/reserve picks',fill='white');im.save(D/'roof-height-overlay-1535-private.jpg',quality=94)
print(rep,flush=True)
