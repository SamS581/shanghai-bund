"""Align mapped historic frontages to the frozen training stereo point cloud.
Use actual licensed historic photographs later, never an unrelated facade."""
import numpy as np,json
from pathlib import Path
m=json.load(open('bund-progress/data/bund-osm.json'));a=np.load('historic-static-cloud.npy');P=a[(a[:,5]==2)&(a[:,4]>2)&(a[:,4]<80)]
params={'177930855':('no27-east','no27-night',31.6),'177931019':('no26-east','no26-night-detail',31.2),'177993356':('yokohama-facade','yokohama-night',32),'177995050':('bank-of-china-facade','bank-of-china-night',65.9),'177998982':('palace-facade','palace-panorama-night',28),'177998986':('peace-facade','peace-night-body',48),'178405872':('communications-facade','communications-panorama-night',30.8),'178405875':('russo-facade','russo-panorama-night',18.5),'178407318':('customs-facade','customs-night-body',40),'178407325':('hsbc-facade','hsbc-night-body',30),'178408810':('telegraph-facade','telegraph-night',21.5),'178408820':('merchants-facade',None,14.1),'178408827':('no6-gothic-front',None,24.5),'1196704496':('taiwan-facade',None,24),'1196704497':('daily-news-facade','daily-news-night',33.5),'1196704498':('chartered-facade','chartered-night',26.3)}
rows=[]
for b in m['west']:
 if b['id'] not in params:continue
 r=np.array(b['ring']);edges=[]
 for i,a0 in enumerate(r):
  b0=r[(i+1)%len(r)]
  if a0[1]>b0[1]:a0,b0=b0,a0
  v=b0-a0;d=np.linalg.norm(v);c=(a0+b0)/2
  if d<8 or v[1]/d<.8:continue
  edges.append((c[0]+min(30,d)*.25,c,v/d,d))
 if not edges:continue
 _,c,v,w=max(edges,key=lambda t:t[0]);n=np.array([v[1],-v[0]]);rel=r-c;aligned=rel[abs(rel@n)<.85]@v
 if len(aligned)>1:
  c=c+(aligned.min()+aligned.max())/2*v;w=aligned.max()-aligned.min()
 rel=P[:,[0,2]]-c;u=rel@v;d=rel@n;sel=(abs(u)<w*.45)&(abs(d)<14)&(P[:,4]<params[b['id']][2]+4)
 points=P[sel];off=d[sel]
 if len(points)<80:continue
 hist,ed=np.histogram(off,bins=np.arange(-14,14.25,.25));peak=ed[np.argmax(hist)]+.125;k=abs(off-peak)<.8;pts=points[k]
 if len(pts)<50:continue
 med=float(np.median(off[k]));mad=float(np.median(abs(off[k]-med)));views=len(np.unique(pts[:,6]));day,night,height=params[b['id']]
 rows.append({'id':b['id'],'name':b.get('name'),'frontXZ':(c+med*n).tolist(),'tangentXZ':v.tolist(),'eastNormalXZ':n.tolist(),'widthM':float(w),'frontOffsetM':med,'medianPlaneResidualM':mad,'stereoSupport':int(k.sum()),'distinctTrainingViews':int(views),'photoDay':day+'.webp','photoNight':night+'.webp' if night else None,'modeledFacadeHeightM':height,'sampleMedianHeightAbovePromenadeM':float(np.median(pts[:,4]))})
json.dump({'source':'OpenStreetMap mapped footprints and Mapillary frozen static stereo','rows':rows,'limits':'Front line fit only; not full historic structure. Texture provenance original repo. Height from existing modeled facade and source rectification.'},open('historic-front-fit-wide.json','w'),indent=2)
for r in rows:print(r['id'],r['name'],round(r['frontOffsetM'],2),round(r['medianPlaneResidualM'],2),r['stereoSupport'],r['distinctTrainingViews'])
