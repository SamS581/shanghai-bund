"""Public mapped northern foliage row candidates corroborated by actual source
photos. Appearance detection only; each tree remains inferred within a
mapped row, not a surveyed individual. No route expansion."""
import json,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};metadata={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));G=[];X=[]
for i,x in enumerate(cams):
 if str(x['id']) in metadata:
  q=metadata[str(x['id'])];G.append(q.get('computed_geometry',q.get('geometry'))['coordinates']);X.append([C[i,0],-C[i,2]])
G=np.array(G);X=np.array(X);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
trees=[];seen=set()
for name in ['mid-bund-bank-public-osm-2026-12-28.xml','northern-missing-skyline-public-osm-2026-12-28.xml']:
 root=ET.parse(R/name).getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')}
 for w in root.findall('way'):
  id=w.get('id');tags={t.get('k'):t.get('v')for t in w.findall('tag')}
  if tags.get('natural')!='tree_row' or id in seen:continue
  seen.add(id);nodes=[n.get('ref')for n in w.findall('nd')]
  if not all(n in nd for n in nodes):continue
  p=(np.array([nd[n]for n in nodes])-center)*scale-O;ds=np.linalg.norm(np.diff(p,axis=0),axis=-1);distance=np.r_[0,np.cumsum(ds)]
  if distance[-1]<3:continue
  for s in np.arange(2,distance[-1],6.5):
   xy=np.array([np.interp(s,distance,p[:,i])for i in [0,1]])
   # Only north scenic surroundings outside the active route end.
   if xy[1]<-399 or xy[1]>1200 or xy[0]<-500 or xy[0]>500:continue
   trees.append(dict(publicOSMWay=int(id),worldXY=xy.tolist(),alongRowM=float(s)))
(R/'northern-mapped-tree-row-all-seeds-private.json').write_text(json.dumps(trees))
images={i:np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB')).astype(float)/255 for i,q in cs.items()}
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:2]/v[2],v[2]
def green(i,xy,h,radius):
 p=np.array([xy[0],-3.4+h,-xy[1]]);uv,z=project(i,p)
 if z<80 or z>1800 or uv[0]<3 or uv[0]>1497 or uv[1]<3 or uv[1]>550:return None
 rp=max(2,min(22,int(cs[i]['focalPx']*radius/z)));x,y=np.round(uv).astype(int);im=images[i];x0=max(0,x-rp);x1=min(im.shape[1],x+rp+1);y0=max(0,y-rp);y1=min(im.shape[0],y+rp+1);a=im[y0:y1,x0:x1];u,v=np.meshgrid(np.arange(x0,x1)-x,np.arange(y0,y1)-y);circle=u*u+v*v<=rp*rp
 # Green foliage in the dusk capture, allowing olive shadow tones.
 Rr,Gg,Bb=a[...,0],a[...,1],a[...,2];m=(Gg>Rr*.82)&(Gg>Bb+.018)&(Gg<.38)&(Gg>.035)&circle
 return float(m.sum()/max(circle.sum(),1))
out=[]
for t in trees:
 xy=t['worldXY'];opts=[]
 for h in (7.,10.,13.,16.,19.):
  train=[v for i,q in cs.items()if q['part']=='training' and (v:=green(i,xy,h,4.0)) is not None]
  reserve=[v for i,q in cs.items()if q['part']=='reserve' and (v:=green(i,xy,h,4.0)) is not None]
  if len(train)<2 or np.median(train)<.40 or sum(v>.40 for v in train)<2:continue
  opts.append((float(np.median(train)),h,train,reserve))
 if not opts:continue
 v,h,tr,rv=max(opts,key=lambda x:x[0]);out.append(dict(**t,canopyCenterHeightM=h,trainGreenFractions=tr,reserveGreenFractions=rv,medianTrainGreen=v,medianReserveGreen=float(np.median(rv))if rv else None))
(R/'northern-mapped-tree-row-relaxed-candidates-private.json').write_text(json.dumps(out,indent=2));print('map row sample count',len(trees),'photo-supported',len(out),'reserved median',np.median([q['medianReserveGreen']for q in out if q['medianReserveGreen'] is not None])if out else None)
from collections import Counter
print(Counter(q['publicOSMWay']for q in out))
