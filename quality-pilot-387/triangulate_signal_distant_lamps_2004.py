"""Public 2025 and 2026 visual lamp detection and mapped bank intersection.
No assumption that every detected bright dot is a lamp: retain only the
2025 line plus geometric/map/2026 corroboration. Output diagnostic only."""
from pathlib import Path
import numpy as np,json,xml.etree.ElementTree as ET
from PIL import Image,ImageDraw
from scipy.ndimage import label,center_of_mass
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references';J=R.parent
a=json.load(open(P/'hsbc-customs-independent-2025-fit-private.json'));b=json.load(open(P/'hsbc-customs-contemporary-fit-private.json'))
q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=q['C'];md={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));pairs=[]
for i,x in enumerate(cams):
 if str(x['id'])in md:
  t=md[str(x['id'])];g=t.get('computed_geometry',t.get('geometry'))['coordinates'];pairs.append((g,[C[i,0],-C[i,2]]))
G=np.array([p[0]for p in pairs]);X=np.array([p[1]for p in pairs]);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
root=ET.parse(R/'south-proxy-public-osm-2026-12-28.xml').getroot();nd={n.get('id'):[float(n.get('lon')),float(n.get('lat'))]for n in root.findall('node')};way=next(w for w in root.findall('way')if w.get('id')=='160033684');g=np.array([nd[x.get('ref')]for x in way.findall('nd')]);bank=(g-center)*scale-O
# Highest east intersection per latitude is the riverward perimeter.
ys=np.arange(bank[:,1].min(),bank[:,1].max(),2);edge=[]
for y in ys:
 values=[]
 for p0,p1 in zip(bank[:-1],bank[1:]):
  if (p0[1]-y)*(p1[1]-y)>0 or abs(p0[1]-p1[1])<1e-8:continue
  t=(y-p0[1])/(p1[1]-p0[1])
  if 0<=t<=1:values.append(p0[0]+t*(p1[0]-p0[0]))
 if values:edge.append([max(values),y])
edge=np.array(edge)
def detect(path,W,H,region):
 im=np.array(Image.open(path).convert('RGB').resize((W*2,H*2)),np.float32)/255;Y,X=np.mgrid[:H*2,:W*2];mask=region(X/2,Y/2)&(im.min(-1)>.55)&(im.max(-1)-im.min(-1)<.27)
 l,n=label(mask);obs=[]
 for i in range(1,n+1):
  count=(l==i).sum()
  if not 2<=count<=150:continue
  y,x=center_of_mass(mask,l,i);obs.append([x/2,y/2,int(count)])
 return np.array(sorted(obs,key=lambda p:p[0]))
s25=detect(P/'bund-2025-jourdier.jpg',1100,733,lambda x,y:(x>352)&(x<1095)&(abs(y-(508-.010*(x-350)))<6.0))
s26=detect(P/'bund-2026-dvtor8303.jpg',1100,480,lambda x,y:(x>5)&(x<1095)&(y>326)&(y<353))
def ray(d,x,y):
 w,h=d['sourceResolution'];return np.array(d['frame'])@np.array([(x-w/2)/d['parameters'][3],(h/2-y)/d['parameters'][3],1.])
def project(d,P):
 q=(P-np.array(d['position']))@np.array(d['frame']);w,h=d['sourceResolution'];return np.array([w/2,h/2])+q[:2]/q[2]*np.array([d['parameters'][3],-d['parameters'][3]])
# Restrict the second photo to the visible white lamppost row, not
# reflections or boats. Match two viewing rays with a public-bank gate.
s26=detect(P/'bund-2026-dvtor8303.jpg',1100,480,lambda x,y:(x>5)&(x<1095)&(abs(y-(329+.014*x))<4.2))
c=np.array(a['position']);d=np.array(b['position']);result=[]
for x,y,n in s25:
 u=ray(a,x,y);u/=np.linalg.norm(u);candidates=[]
 for xx,yy,nn in s26:
  v=ray(b,xx,yy);v/=np.linalg.norm(v);T=np.column_stack([u,-v]);t=np.linalg.lstsq(T,d-c,rcond=None)[0]
  if min(t)<35:continue
  p0=c+t[0]*u;p1=d+t[1]*v;p=(p0+p1)/2;gap=np.linalg.norm(p0-p1)
  if not (-1.5<p[2]<3.2 and gap<4.5):continue
  j=np.argmin(np.linalg.norm(edge-p[:2],axis=1));distMap=np.linalg.norm(edge[j]-p[:2])
  if distMap>7:continue
  q25=project(a,p);q26=project(b,p);e25=np.linalg.norm(q25-[x,y]);e26=np.linalg.norm(q26-[xx,yy]);score=e25+e26+.33*distMap+.20*gap
  if e25>4 or e26>4:continue
  candidates.append((score,p.tolist(),[float(xx),float(yy),int(nn)],float(e25),float(e26),float(gap),float(distMap)))
 if candidates:
  q=min(candidates,key=lambda x:x[0]);result.append(dict(observation2025=[float(x),float(y),int(n)],worldTop=q[1],observation2026=q[2],error2025=q[3],error2026=q[4],rayGapM=q[5],mapDistanceM=q[6],score=q[0]))
# One-to-one associations and a conservative separation cut; no interpolation.
used=set();chosen=[]
for r in sorted(result,key=lambda p:p['score']):
 key=tuple(r['observation2026'][:2]);p=np.array(r['worldTop'])
 if key in used or any(np.linalg.norm(p[:2]-np.array(q['worldTop'])[:2])<3 for q in chosen):continue
 used.add(key);chosen.append(r)
chosen.sort(key=lambda q:q['worldTop'][1]);out=dict(observations2025=s25.tolist(),observations2026=s26.tolist(),candidateMatches=chosen,limits='Two inferred source camera rays, bank-distance and height gates; candidate lamp associations pending actual deck clearance and independent views.')
(P/'distant-lamp-triangulated-private.json').write_text(json.dumps(out,indent=2));print('2025 detections',len(s25),'2026 detections',len(s26),'selected associations',len(chosen))
if chosen:
 V=np.array([q['worldTop']for q in chosen]);print('height',np.quantile(V[:,2],[0,.25,.5,.75,1]),'errors2025',np.quantile([q['error2025']for q in chosen],[0,.5,1]),'errors2026',np.quantile([q['error2026']for q in chosen],[0,.5,1]),'range',V.min(0),V.max(0))
for d,src,k in ((a,P/'bund-2025-jourdier.jpg','2025'),(b,P/'bund-2026-dvtor8303.jpg','2026')):
 im=Image.open(src).resize(tuple(d['sourceResolution']));draw=ImageDraw.Draw(im)
 for g in chosen:
  x,y=g['observation2025'][:2] if k=='2025' else g['observation2026'][:2];draw.ellipse((x-3,y-3,x+3,y+3),outline='lime',width=1)
 im.save(P/f'distant-lamp-{k}-triangulated-private.jpg')
