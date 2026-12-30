"""Direct source upper tower silhouette vs exact native extrusion. Fixed
map identity and official height; training-only first, reserved whole held
after freeze. RGB edge extraction validated by class and flanking sky."""
import io,json,zipfile,numpy as np,sys,hashlib
from pathlib import Path
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d,binary_closing,binary_opening
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];D=json.load((P/'magnolia-native-exact-mesh-material-private.json').open());V=np.asarray(D['vertices']);MAP=json.load((P/'magnolia-public-map-native-private.json').open());center=np.asarray(MAP['footprintNativeXY'])[:-1].mean(0);role=sys.argv[1];C=json.load((P/f'magnolia-{role}-cameras-private.json').open());heights=np.arange(170,311,20);out=[]
def project(q,c):
 v=(q-B@np.array(c['cameraLocalM']))@np.array(c['nativeFrame']).T;return np.array(c['principal'])+c['focal']*v[...,:2]/v[...,2:]
def xbounds(poly,y):
 vals=[]
 for p,q in zip(poly,np.roll(poly,-1,axis=0)):
  if min(p[1],q[1])<=y<=max(p[1],q[1])and abs(p[1]-q[1])>1e-8:vals.append(p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1]))
 return (min(vals),max(vals))if len(vals)>=2 else None
for c in C:
 row=c['row'];p=poses[row];assert p['role']==role;im=np.asarray(Image.open(P/f'magnolia-{row}-{role}-private.jpg').convert('RGB'))/255.;H,W=im.shape[:2];uv=project(V,c);poly=uv[ConvexHull(uv).vertices];sem=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-labels.png'))));lh,lw=sem.shape;rec=[]
 for z in heights:
  mid=project(np.r_[center,z],c);y=int(round(mid[1]));bounds=xbounds(poly,y)
  if not bounds or y<6 or y>=H-6:continue
  a,b=bounds;u0=max(0,int(a)-25);u1=min(W,int(b)+25);xs=np.arange(u0,u1);Y=np.repeat(y,len(xs));rays=np.stack([(xs+.5-c['principal'][0])/c['focal'],(Y+.5-c['principal'][1])/c['focal'],np.ones_like(xs)],-1)@np.array(c['nativeFrame']);rays/=np.linalg.norm(rays,axis=1)[:,None];l=rays@B@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[:,0],l[:,2]);e=np.arcsin(np.clip(l[:,1],-1,1));sy=np.clip(((.5-e/np.pi)*lh).astype(int),0,lh-1);sx=(((theta/(2*np.pi)+.5)%1)*lw).astype(int);cl=sem[sy,sx];L=np.median(im[y-2:y+3,u0:u1]@np.array([.2126,.7152,.0722]),axis=0);L=gaussian_filter1d(L,1.);outer=((xs<a-10)|(xs>b+10))&(cl==10)
  if outer.sum()<12:continue
  sky=float(np.median(L[outer]));dark=(L<sky-.09);dark=binary_closing(dark,structure=np.ones(7));dark=binary_opening(dark,structure=np.ones(3));idx=np.flatnonzero(dark)
  if not len(idx):continue
  seg=np.split(idx,np.where(np.diff(idx)>1)[0]+1);seg=[q for q in seg if len(q)>=12 and xs[q[0]]<mid[0]<xs[q[-1]]]
  if len(seg)!=1:continue
  q=seg[0];left=float(xs[q[0]]);right=float(xs[q[-1]]+1);inside=(xs>=left+3)&(xs<right-3);outside=((xs>=left-10)&(xs<left-3))|((xs>=right+3)&(xs<right+10));
  if inside.sum()<8 or outside.sum()<8:continue
  building=float(np.mean(cl[inside]==2));skyoutside=float(np.mean(cl[outside]==10));
  if building<.65 or skyoutside<.65 or left<=u0+2 or right>=u1-2:continue
  rec.append(dict(zM=int(z),y=y,sourceBounds=[left,right],nativeBounds=[a,b],sourceWidth=right-left,nativeWidth=b-a,widthRatio=(right-left)/(b-a),centerDeltaPx=(left+right-a-b)/2,buildingFraction=building,skyOutsideFraction=skyoutside))
 if len(rec):out.append(dict(row=row,records=rec));print(row,len(rec),[(a['zM'],round(a['widthRatio'],3),round(a['centerDeltaPx'],1))for a in rec],flush=True)
profiles=[]
for z in heights:
 a=[r for d in out for r in d['records']if r['zM']==z]
 if a:profiles.append(dict(zM=int(z),views=len(a),medianWidthRatio=float(np.median([r['widthRatio']for r in a])),medianCenterDeltaPx=float(np.median([r['centerDeltaPx']for r in a])),medianNativeWidth=float(np.median([r['nativeWidth']for r in a])),medianSourceWidth=float(np.median([r['sourceWidth']for r in a]))))
print(profiles);(P/f'magnolia-source-silhouette-{role}-private.json').write_text(json.dumps(dict(views=out,profile=profiles,limits='Upper tower source silhouette, actual RGB/semantic gates with fixed native map identity and world height bands. Limited azimuth spread; not full 3D shape. No held tuning or geometry change.'),indent=2))
