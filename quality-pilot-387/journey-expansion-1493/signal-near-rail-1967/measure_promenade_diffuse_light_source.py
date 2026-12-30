"""Fixed world-grid same-station pavement color contrast vs actual source
lamp distance. Existing measured plane; same-photograph stripe controls.
No inferred light power or material mutation. Held phase only after freeze."""
import io,json,hashlib,zipfile,numpy as np,sys
from pathlib import Path
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];D=json.load((P/'middle-promenade-ground-reflectance-training-private.json').open());L=np.array(D['lampPoint']);origin=np.array(D['groundOriginXY']);plane=np.array(D['groundPlane']);role=sys.argv[1];rows=[i for i in range(68,97)if poses[i]['role']==role];
# Source x is measured East-West, lamp beside east rail; transverse paving
# stripe material controlled by exactly matched longitudinal 0.25m bins.
# Fixed bands relative to source lamp; nearest band remains inland of rail.
Y=np.arange(-4,4.001,.25)+L[1];bands={'near':np.arange(1.25,3.751,.25),'middle':np.arange(4.25,6.251,.25),'far':np.arange(6.75,9.001,.25)};X=np.concatenate([L[0]-v for v in bands.values()]);band=np.concatenate([np.full(len(v),i)for i,v in enumerate(bands.values())]);xx,yy=np.meshgrid(X,Y);P0=np.c_[xx.ravel(),yy.ravel(),(np.stack([xx-origin[0],yy-origin[1]],-1)@plane[:2]+plane[2]).ravel()];BAND=np.tile(band,len(Y));YB=np.repeat(np.arange(len(Y)),len(X));gate={'minStationBinsPerView':4,'minStaticCellsPerBandStation':4,'minTrainEligibleViews':6,'minHeldEligibleViews':2,'minPositiveViewFraction':.7,'minMedianNearFarWarmDelta':.02,'minMedianNearFarLumaDelta':.03,'minMonotonicStationFraction':.6};
if role=='holdout':
 f=P/'middle-promenade-diffuse-light-training-private.json';assert hashlib.sha256(f.read_bytes()).hexdigest()==sys.argv[2];old=json.load(f.open());assert old['passed'];assert old['gate']==gate
out=[]
for row in rows:
 p=poses[row];O=B@np.array(p['cameraLocalM']);ray=P0-O;ray/=np.linalg.norm(ray,axis=1)[:,None];l=ray@B@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[:,0],l[:,2]);e=np.arcsin(np.clip(l[:,1],-1,1));lab=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-labels.png'))));h,w=lab.shape;sy=np.clip(((.5-e/np.pi)*h).astype(int),0,h-1);sx=(((theta/(2*np.pi)+.5)%1)*w).astype(int);ok=minimum_filter((lab==0).astype(np.uint8),size=3)>0;valid=ok[sy,sx]
 if role=='train':
  d=np.load(io.BytesIO(Z.read(f'depth/{p["id"]}.npz')));dh,dw=d['shape'];y,x=np.divmod(d['index'],dw);t=((x+.5)/dw-.5)*2*np.pi;a=(.5-(y+.5)/dh)*np.pi;rr=np.stack([-np.sin(t)*np.cos(a),np.sin(a),np.cos(t)*np.cos(a)],-1)@np.array(p['rotationCameraToWorld']).T@B.T;W=O+rr*d['depth'][:,None];cl=lab[np.clip(((y+.5)/dh*h).astype(int),0,h-1),np.clip(((x+.5)/dw*w).astype(int),0,w-1)];depth=(d['agree']>=2)&(cl==0)&(np.abs(W[:,2]-((W[:,:2]-origin)@plane[:2]+plane[2]))<.19)
  if not depth.any():continue
  dist,_=cKDTree(W[depth]).query(P0);valid&=dist<=.23
 im=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-rgb.webp'))).convert('RGB'));ih,iw=im.shape[:2];iy=np.clip(((.5-e/np.pi)*ih).astype(int),0,ih-1);ix=(((theta/(2*np.pi)+.5)%1)*iw).astype(int);rgb=im[iy,ix]/255.;lum=rgb@np.array([.2126,.7152,.0722]);warm=rgb[:,0]-rgb[:,2];valid&=(lum>.12)&(lum<.95);records=[]
 for j,y in enumerate(Y):
  rec=[]
  for b in range(3):
   ii=(YB==j)&(BAND==b)&valid
   if ii.sum()<gate['minStaticCellsPerBandStation']:break
   rec.append(dict(count=int(ii.sum()),luma=float(np.median(lum[ii])),warm=float(np.median(warm[ii]))))
  if len(rec)==3:records.append(dict(y=float(y),bands=rec,lumaDelta=rec[0]['luma']-rec[2]['luma'],warmDelta=rec[0]['warm']-rec[2]['warm'],monotonicWarm=rec[0]['warm']>rec[1]['warm']>rec[2]['warm']))
 if len(records)<gate['minStationBinsPerView']:continue
 rec=dict(row=row,stationBins=len(records),medianLumaDelta=float(np.median([r['lumaDelta']for r in records])),medianWarmDelta=float(np.median([r['warmDelta']for r in records])),monotonicWarmFraction=float(np.mean([r['monotonicWarm']for r in records])),records=records);out.append(rec);print(row,rec['stationBins'],round(rec['medianLumaDelta'],4),round(rec['medianWarmDelta'],4),round(rec['monotonicWarmFraction'],3),flush=True)
positive=sum(r['medianLumaDelta']>0 and r['medianWarmDelta']>0 for r in out)/len(out)if out else 0;medl=float(np.median([r['medianLumaDelta']for r in out]))if out else 0;medw=float(np.median([r['medianWarmDelta']for r in out]))if out else 0;mono=float(np.median([r['monotonicWarmFraction']for r in out]))if out else 0;passed=len(out)>=gate['minTrainEligibleViews' if role=='train'else'minHeldEligibleViews']and positive>=gate['minPositiveViewFraction']and medl>=gate['minMedianNearFarLumaDelta']and medw>=gate['minMedianNearFarWarmDelta']and mono>=gate['minMonotonicStationFraction'];print('summary',len(out),positive,medl,medw,mono,passed)
(P/f'middle-promenade-diffuse-light-{role}ing-private.json' if role=='train' else P/'middle-promenade-diffuse-light-held-private.json').write_text(json.dumps(dict(role=role,gate=gate,views=out,eligibleViews=len(out),positiveViewFraction=positive,medianLumaDelta=medl,medianWarmDelta=medw,medianMonotonicWarmFraction=mono,passed=bool(passed),limits='Relative source image color vs same longitudinal pavement station and actual lamp distance. Training depth/static gate; held semantic static gate without held depth. Other lamps, ambient light, actual stone variation and camera tone mapping confound. No exact irradiance, lamp power, BRDF or source albedo.'),indent=2))
