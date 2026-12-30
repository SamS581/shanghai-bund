"""Relative static road/foliage source appearance near actual triangulated lamps.
Native ground is a modeled proxy, not a surveyed road or measured lux/spectrum.
No direct photometric power fit or geometry mutation."""
import json,zipfile,io,sys,math,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import minimum_filter,gaussian_filter
from osgeo import ogr
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);L=json.load((P/'west-no14-street-lamps-frozen-private.json').open());lamps=np.array([q['point']for q in L['lamps']])
native=json.load((P/'west-no14-native-lamp-audit-private.json').open());ground=np.median([p['hit']['point'][2]for a in native['lamps']for p in a['downwardFirstHits']if p['hit']]);assert -4<ground<-3
O=np.array([121.48613,31.2397]);S=np.array([111320*math.cos(math.radians(O[1])),111125]);D=json.load((P/'overture-segment-00121-public-wkb.json').open());ids=['c8e10922-8b9d-4fe8-b858-dcfd82f27ab6','db805d32-c387-4bd3-a16a-dbdc15062fd6'];lines=[]
for r in D['features']:
 if r['id'] in ids:lines.append((np.asarray(ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry'])).GetPoints())[:,:2]-O)*S)
def distance(xy):
 out=np.full(len(xy),np.inf)
 for a in lines:
  for p,q in zip(a[:-1],a[1:]):
   d=q-p;t=np.clip((xy-p)@d/(d@d),0,1);out=np.minimum(out,np.linalg.norm(xy-(p+t[:,None]*d),axis=1))
 return out
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];role=sys.argv[1];rows=json.load((P/f'west-no14-heritage-{role}-cameras-private.json').open());result=[]
def stat(c):
 if len(c)<30:return None
 m=np.median(c,axis=0);l=float(m@np.array([.2126,.7152,.0722]));return dict(count=len(c),medianLinearRGB=m.tolist(),luma=l,redGreen=float(m[0]/max(m[1],1e-6)),blueGreen=float(m[2]/max(m[1],1e-6)))
for c in rows:
 row=c['row'];p=poses[row];assert p['role']==role;W,H=c['size'];pr=np.asarray(c['principal']);F=c['focal'];A=np.array(c['nativeFrame']);cam=B@np.array(c['cameraLocalM']);im=np.asarray(Image.open(P/f'west-no14-heritage-{row}-{role}-private.jpg').convert('RGB'),float)/255
 # Exclude fine stripes/vehicle edges with gradient limit; semantic road/vegetation eroded.
 lum=im.mean(-1);dy,dx=np.gradient(gaussian_filter(lum,.7));grad=np.hypot(dx,dy)
 x,y=np.meshgrid(np.arange(0,W,3),np.arange(0,H,3));r=np.stack([(x+.5-pr[0])/F,(y+.5-pr[1])/F,np.ones_like(x)],-1)@A;r=r.reshape(-1,3);r/=np.linalg.norm(r,axis=1)[:,None]
 l=r@B@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[:,0],l[:,2]);e=np.arcsin(np.clip(l[:,1],-1,1));sem=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-labels.png'))));lh,lw=sem.shape;Y=np.clip(((.5-e/np.pi)*lh).astype(int),0,lh-1);X=(((theta/(2*np.pi)+.5)%1)*lw).astype(int)
 road=(minimum_filter((sem==0).astype(np.uint8),size=3)[Y,X]>0);veg=(minimum_filter((sem==8).astype(np.uint8),size=3)[Y,X]>0)
 x=x.ravel();y=y.ravel();rgb=im[y,x];lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);clean=(grad[y,x]<.018)&(rgb.max(1)<.86)&(rgb.mean(1)>.055)
 lam=np.divide(ground-cam[2],r[:,2],out=np.full(len(r),np.inf),where=abs(r[:,2])>1e-7);valid=(lam>20)&(lam<100)
 pts=np.zeros_like(r);pts[valid]=cam+lam[valid,None]*r[valid];valid &= (pts[:,0]>-55)&(pts[:,0]<-15)&(pts[:,1]>-100)&(pts[:,1]<-32)
 valid &= distance(pts[:,:2])<13
 # Source road class is not assumed exact physical correspondence. Same-view
 # relative appearance around modeled ground projection only.
 dd=np.min(np.linalg.norm(pts[:,None,:2]-lamps[None,:,:2],axis=-1),axis=1)
 near=road&clean&valid&(dd<9);far=road&clean&valid&(dd>15)
 # Match static vegetation within source image below each observed globe vs
 # flanking source vegetation at similar y. No foliage depth or power claim.
 uv=[]
 for Lp in lamps:
  q=(Lp-cam)@A.T;uv.append(pr+F*q[:2]/q[2])
 nearv=np.zeros(len(x),bool);farv=np.zeros(len(x),bool)
 for u,v in uv:
  nearv |= (abs(x-u)<50)&(y>v+15)&(y<v+125)
  farv |= (abs(x-u)>90)&(abs(x-u)<160)&(y>v+15)&(y<v+125)
 farv &= ~nearv
 a=stat(lin[near]);b=stat(lin[far]);c1=stat(lin[veg&clean&nearv]);c2=stat(lin[veg&clean&farv])
 rec=dict(row=row,roadNear=a,roadReference=b,vegNear=c1,vegReference=c2);result.append(rec)
 if a and b:print(row,'road',a['count'],b['count'],'luma ratio',round(a['luma']/b['luma'],2),'R/G',round(a['redGreen']/b['redGreen'],2),'B/G',round(a['blueGreen']/b['blueGreen'],2),flush=True)
 if c1 and c2:print(row,'veg',c1['count'],c2['count'],'luma ratio',round(c1['luma']/c2['luma'],2),'R/G',round(c1['redGreen']/c2['redGreen'],2),'B/G',round(c1['blueGreen']/c2['blueGreen'],2),flush=True)
(P/f'west-street-lamp-{role}-appearance-private.json').write_text(json.dumps(dict(rows=result,limits='Observed relative source appearance against static same-view reference. Modeled native unmeasured ground projection, no attribution to specific light, spectrum, intensity or lux.'),indent=2))
