"""Full-route direct broad stone band geometry from individually
orthorectified native 2026 training panoramas. Correct per-tile direction
from independently validated native line families. Relative local radiance
rather than absolute dusk lighting, camera-level fit/reserve split. Fit
actual band centers and widths, do not assume periodic stripe pattern."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d,label
p=Path('quality-pilot-387');o=p/'route-native-joints-1399/stripe-1402';o.mkdir(exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);F=json.load(open(p/'route-native-joints-1399/fit-1401/route-joints-1401-public.json'));P0={t['tile']:t for t in json.load(open(p/'paving-patterns.json'))['tiles']};tiles={t['tile']:t for t in G['tiles']};cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];v=np.clip((z-lo)/(hi-lo),0,1);t=v*v*(3-2*v);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(ray,w,h):
 n=np.linalg.norm(ray,axis=-1);return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(ray[...,1]/np.maximum(n,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
step=.035;bs=.075;summary=[];allrows=[]
for tile,t in tiles.items():
 ft=next((q for q in F['tiles'] if q['tile']==tile),None);pri=P0[tile];theta=ft['orientationRadians'] if ft and ft.get('qualifiedOrientation') else float(np.arctan(pri['slopeDzDx']));loZ,hiZ=t['boundsXZ'][1::2];cams=[q for q in Q if loZ<=q['cameraLocalM'][2]<hiZ]
 if len(cams)<5:continue
 # Predeclare per-camera role: every third source in station order.
 T={q['id'] for i,q in enumerate(cams) if i%3!=1};R={q['id'] for i,q in enumerate(cams) if i%3==1};x0,z0,x1,z1=t['boundsXZ'];corn=np.array([[x0,z0],[x0,z1],[x1,z0],[x1,z1]]);V0=float(np.min(-np.sin(theta)*corn[:,0]+np.cos(theta)*corn[:,1]))-1;V1=float(np.max(-np.sin(theta)*corn[:,0]+np.cos(theta)*corn[:,1]))+1;bins=int((V1-V0)/bs)+2;vv=V0+(np.arange(bins)+.5)*bs;S=[]
 for q in cams:
  id=q['id'];C=np.asarray(q['cameraLocalM'],'f4');z=C[2];cx=float(np.interp(z,E[:,0],E[:,1]));ox=cx-5.25;oz=max(loZ,z-7);nx=300;nz=int(min(hiZ,z+7)-oz)//1
  nz=max(1,int(round((min(hiZ,z+7)-oz)/step)));X,Z=np.meshgrid(ox+(np.arange(nx,dtype='f4')+.5)*step,oz+(np.arange(nz,dtype='f4')+.5)*step);P=np.stack([X,gy(X,Z),Z],-1).astype('f4');delta=P-C;dist=np.linalg.norm(delta,axis=-1);inc=np.maximum(0,-delta[...,1]/np.maximum(dist,1e-5));ray=delta@np.asarray(q['rotationCameraToWorld'],'f4');g0=np.interp(Z,E[:,0],E[:,1]);lo=g0+np.interp(Z,E[:,0],E[:,2]);hi=g0+np.interp(Z,E[:,0],E[:,3]);corr=(X>=lo-1.1)&(X<=hi+1.1)
  lab=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));u,v=project(ray,lab.shape[1],lab.shape[0]);L=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);im=cv2.imread(str(Path('native-route-train')/(id+'.jpg')));u,v=project(ray,im.shape[1],im.shape[0]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY).astype('f4')/255
  ok=np.isin(L,[0,1])&(dy==0)&(dist<11)&(inc>.28)&corr&(gray>.12)&(gray<.83);ok=cv2.erode(ok.astype('u1'),np.ones((5,5),'u1'))>0
  if ok.sum()<3000:continue
  # Source-local smooth lighting estimate; broad actual dark stone bands
  # remain as relative negative luminance. Moving shadow edges should
  # not agree across separate source positions.
  den=cv2.GaussianBlur(ok.astype('f4'),(0,0),1.25/step);bg=cv2.GaussianBlur(gray*ok,(0,0),1.25/step)/np.maximum(den,1e-6);ok&=den>.62;signal=np.clip((bg-gray)/np.maximum(bg,.15),-.35,.35);V=-np.sin(theta)*X+np.cos(theta)*Z;ind=np.clip(((V-V0)/bs).astype('i4'),0,bins-1);cnt=np.bincount(ind[ok],minlength=bins);sum0=np.bincount(ind[ok],weights=signal[ok],minlength=bins);s=gaussian_filter1d(sum0,1.)/np.maximum(gaussian_filter1d(cnt.astype(float),1.),1.);S.append({'id':id,'z':float(z),'profile':s,'count':cnt,'samples':int(ok.sum()),'ind':ind[ok],'sig':signal[ok],'X':X[ok],'Z':Z[ok]});print(tile,id,'fit' if id in T else 'reserve',int(ok.sum()),flush=True)
 if len(S)<5:continue
 tr=[s for s in S if s['id'] in T];rs=[s for s in S if s['id'] in R];pro=np.stack([s['profile'] for s in tr]);cover=np.stack([s['count']>70 for s in tr]);num=cover.sum(0);mean=(pro*cover).sum(0)/np.maximum(num,1);support=num>=2;dark=(mean>.047)&support;labels,n=label(dark);bands=[]
 for i in range(1,n+1):
  v=vv[labels==i];width=float(v.max()-v.min()+bs)
  if .28<=width<=2.8:bands.append({'centerVM':float((v.min()+v.max())/2),'widthM':width,'fitRelativeContrast':float(mean[labels==i].mean()),'medianCameraSupport':float(np.median(num[labels==i]))})
 # Camera-level direct dark band classification validation on modeled
 # ground, masked to train-covered bins. Compare prior periodic stripe.
 rows=[]
 for s in rs:
  k=support[s['ind']];v=vv[s['ind']];new=np.zeros(len(v),bool)
  for b in bands:new|=abs(v-b['centerVM'])<b['widthM']/2
  old=abs(((s['Z']-pri['slopeDzDx']*s['X'])/pri['pitchM']-pri['phaseCenter']+.5)%1-.5)<pri['bandWidthFraction']*.5
  truth=s['sig']>.05
  if k.sum()<300:continue
  def measure(m):
   a=k&m;b=k&~m
   if a.sum()<50 or b.sum()<50:return None
   tp=int((k&m&truth).sum());fp=int((k&m&~truth).sum());fn=int((k&~m&truth).sum())
   return {'darkF1':float(2*tp/max(1,2*tp+fp+fn)),'darkRelativeContrast':float(s['sig'][a].mean()-s['sig'][b].mean()),'darkPixels':int(a.sum())}
  row={'camera':s['id'],'stationM':s['z'],'supportedSamples':int(k.sum()),'prior':measure(old),'candidate':measure(new)};rows.append(row)
 good=[r for r in rows if r['prior'] and r['candidate']];win=sum(r['candidate']['darkF1']>r['prior']['darkF1'] and r['candidate']['darkRelativeContrast']>r['prior']['darkRelativeContrast'] for r in good);mean0=float(np.mean([r['prior']['darkF1'] for r in good])) if good else None;mean1=float(np.mean([r['candidate']['darkF1'] for r in good])) if good else None;qual=bool(len(good)>=2 and win>=max(2,int(np.ceil(.65*len(good)))) and mean1>mean0+.035)
 r={'tile':tile,'directionRadians':theta,'fitCameras':len(tr),'geometryReservedCameras':len(rs),'profileSupportBins':int(support.sum()),'bands':bands,'validReservedComparisons':len(good),'reservedWinsBothMetrics':win,'meanPriorF1':mean0,'meanCandidateF1':mean1,'qualifiedBandCandidate':qual,'reserveRows':rows};summary.append(r);print('tile summary',r,flush=True)
rep={'tiles':summary,'qualifiedTiles':sum(t['qualifiedBandCandidate'] for t in summary),'limits':'Direct single-source overcast/dusk normalized luminance, source geometry only; shadows/scene lighting may confound dark classification. Entire appearance-reserve photos excluded. Fixed prior comparisons camera-level; actual renderer test required.'};(o/'route-stripes-1402-public.json').write_text(json.dumps(rep,indent=2))
