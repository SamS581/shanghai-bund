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
# Ray-to-riverward boundary intersections; test a small inland offset family.
c=np.array(a['position']);result=[]
for x,y,n in s25:
 v=ray(a,x,y);candidates=[]
 for offset in (0.,-1.,-2.,-3.):
  e=edge.copy();e[:,0]+=offset
  for p0,p1 in zip(e[:-1],e[1:]):
   if np.linalg.norm(p1-p0)>15:continue
   M=np.column_stack([v[:2],p0-p1]);det=np.linalg.det(M)
   if abs(det)<1e-9:continue
   t,u=np.linalg.solve(M,p0-c[:2]);p=c+t*v
   if not (t>35 and 0<=u<=1 and -1<p[2]<6):continue
   px=project(b,p);dist=np.linalg.norm(s26[:,:2]-px,axis=1);j=int(np.argmin(dist));err=float(dist[j]);
   if err>6:continue
   score=err+.30*abs(p[2]-2.5)+.12*abs(offset+1)
   candidates.append((score,p.tolist(),px.tolist(),s26[j].tolist(),err,offset))
 if candidates:
  q=min(candidates,key=lambda x:x[0]);result.append(dict(observation2025=[float(x),float(y),int(n)],worldTop=q[1],projected2026=q[2],observation2026=q[3],sourceDisagreementPx=q[4],mapInlandOffsetM=q[5]))
out=dict(observations2025=s25.tolist(),observations2026=s26.tolist(),candidateMatches=result,limits='Approximate 2025 camera, public mapped bank, and 2026 source; inferred candidate associations only. Do not select until physical spacing, height and actual view checks.')
(P/'distant-lamp-observations-private.json').write_text(json.dumps(out,indent=2));print('2025 detections',len(s25),'2026 detections',len(s26),'candidate pairs',len(result))
if result:
 V=np.array([q['worldTop']for q in result]);errors=np.array([q['sourceDisagreementPx']for q in result]);print('height',np.quantile(V[:,2],[0,.25,.5,.75,1]),'errors',np.quantile(errors,[0,.5,1]),'range',V.min(0),V.max(0))
for d,src,k in ((a,P/'bund-2025-jourdier.jpg','2025'),(b,P/'bund-2026-dvtor8303.jpg','2026')):
 im=Image.open(src).resize(tuple(d['sourceResolution']));draw=ImageDraw.Draw(im)
 for g in result:
  x,y=g['observation2025'][:2] if k=='2025' else g['projected2026'];draw.ellipse((x-3,y-3,x+3,y+3),outline='lime',width=1)
 im.save(P/f'distant-lamp-{k}-audit-private.jpg')
