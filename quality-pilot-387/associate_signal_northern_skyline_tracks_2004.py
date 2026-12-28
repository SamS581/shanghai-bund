"""Associate independently verified ray tracks with existing public mapped footprints.
Map IDs and source-regional observations remain hypotheses until actual matching renders."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];metadata={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));pairs=[]
for i,x in enumerate(cams):
 if str(x['id']) in metadata:
  q=metadata[str(x['id'])];g=q.get('computed_geometry',q.get('geometry'))['coordinates'];pairs.append((g,[C[i,0],-C[i,2]]))
G=np.array([p[0]for p in pairs]);X=np.array([p[1]for p in pairs]);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
import xml.etree.ElementTree as ET
xml=ET.parse(R/'northern-missing-skyline-public-osm-2026-12-28.xml').getroot()
nodes={int(n.get('id')):[float(n.get('lon')),float(n.get('lat'))]for n in xml.findall('node')}
ways={}
for w in xml.findall('way'):
 tags={t.get('k'):t.get('v')for t in w.findall('tag')};nd=[int(n.get('ref'))for n in w.findall('nd')]
 if 'building'in tags and len(nd)>=4:ways[int(w.get('id'))]={'tags':tags,'nodes':nd}

T=json.load(open(R/'northern-missing-skyline-tracks-private.json'))['tracks'];P=np.array([q['world']for q in T])[:,[0,2,1]]*[1,-1,1]
D=[]
for id,w in ways.items():
 if not all(n in nodes for n in w['nodes']):continue
 q=(np.array([nodes[n]for n in w['nodes']])-center)*scale-O
 if np.linalg.norm(q.mean(0))>5000:continue
 if np.linalg.norm(q[0]-q[-1])>.1:q=np.r_[q,q[:1]]
 a=q[:-1];b=q[1:];v=b-a;den=np.maximum(np.sum(v*v,-1),1e-8);p=P[:,None,:2];f=np.clip(np.sum((p-a)*v,-1)/den,0,1);closest=a+f[...,None]*v;d=np.linalg.norm(closest-p,axis=-1).min(-1)
 # Association favors actual ray-derived facade or roof positions, not center.
 D.append((id,d,q,w.get('tags',{})))
if not D:raise ValueError('no public footprints')
dist=np.stack([q[1]for q in D]);idx=np.argmin(dist,axis=0);groups=[]
for k in np.unique(idx):
 j=np.flatnonzero((idx==k)&(dist[k]<38));id,d,q,tag=D[k]
 if len(j)<2:continue
 zz=P[j,2];groups.append(dict(publicOSMWay=int(id),tags={k:v for k,v in tag.items()if k in ('name','name:en','height','building:levels','building')},trackIndices=j.tolist(),trackCount=len(j),medianEdgeDistanceM=float(np.median(d[j])),heightRangeM=[float(zz.min()),float(zz.max())],mappedBase=q.tolist()))
groups.sort(key=lambda t:(-t['trackCount'],t['medianEdgeDistanceM']));(R/'northern-missing-skyline-map-association-private.json').write_text(json.dumps(groups,indent=2));print('groups',len(groups),'tracks',sum(q['trackCount']for q in groups))
for q in groups:print({k:v for k,v in q.items()if k not in ('mappedBase','trackIndices')})
