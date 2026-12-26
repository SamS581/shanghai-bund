"""Source-only metric grain audit for physically measured route paving.
Rectify short, static interior patches at 5mm on the measured pavement
plane. Exclude real people/dynamic labels, grout and candidate stripe
boundaries. Compare independent TRAIN-role source cameras, not whole
appearance holdouts. Compare source-relative luminance spectrum to the
actual existing native physical texture at the same metric scale. No
absolute albedo, shadow or exact texture recovery claim.
"""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'route-native-joints-1399';o=d/'grain-spectrum-1448';o.mkdir(exist_ok=True);cv2.setNumThreads(1);rng=np.random.default_rng(1448)
F={q['tile']:q for q in json.load(open(d/'fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(d/'stripe-1402/route-stripes-1402-public.json'))['tiles']};A={q['tile']:q for q in json.load(open(d/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);step=.005;N=64;D=np.arange(N,dtype='f4')*step-(N-1)*step/2;U0,V0=np.meshgrid(D,D);bandsig=[.0075,.020,.050];region=['fine 5–15 mm','medium 15–40 mm','coarse 40–100 mm'];rows=[];samples={'light':[],'dark':[]}
def ground(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(r,w,h):
 n=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])/(2*np.pi)%1)*w-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/np.maximum(n,1e-7),-1,1))/np.pi)*h-.5).astype('f4')
def spectrum(v):
 # relative source log luminance after excluding patch rim and planar
 # illumination gradients. Three non-overlapping Difference-of-Gaussian
 # octave-style physical length bands.
 M=[v]+[cv2.GaussianBlur(v,(0,0),s/step,borderType=cv2.BORDER_REFLECT)for s in bandsig]
 out=[float(np.std((M[i]-M[i+1])[8:-8,8:-8]))for i in range(3)]
 return out
for i,q in enumerate(Q):
 C=np.asarray(q['cameraLocalM'],'f4');st=float(C[2]);tile=next((t['tile'] for t in G['tiles'] if t['boundsXZ'][1]<=st<t['boundsXZ'][3]),None);f=F.get(tile);b=B.get(tile);a=A.get(tile)
 if not f or not b or not b['qualifiedBandCandidate'] or not all(k.get('qualifiedWorldGrid') for k in f['axes']):continue
 th=f['orientationRadians'];ct,ss=np.cos(th),np.sin(th);cx=float(np.interp(st,E[:,0],E[:,1]));bandbounds=[(z['candidateStartVM'],z['candidateEndVM']) for z in a['bands']] if a else [(z['centerVM']-z['widthM']/2,z['centerVM']+z['widthM']/2)for z in b['bands']];sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),'u1'));I=cv2.imread(str(Path('native-route-train')/(sid+'.jpg')));R=np.asarray(q['rotationCameraToWorld'],'f4');result={'light':[],'dark':[]}
 for j in range(100):
  x=float(cx+rng.uniform(-4.1,4.1));z=float(st+rng.uniform(-4.5,4.5));u=ct*x+ss*z;v=-ss*x+ct*z
  if any(abs((a0/k['pitchM']-k['phase']+.5)%1-.5)*k['pitchM']<.24 for a0,k in zip((u,v),f['axes'])):continue
  near=min((abs(v-l) for pair in bandbounds for l in pair),default=0.)
  if near<.25:continue
  cls='dark' if any(l<v<h for l,h in bandbounds) else 'light';X=x+ct*U0-ss*V0;Z0=z+ss*U0+ct*V0;P=np.stack([X,ground(X,Z0),Z0],-1);delta=P-C;dist=np.linalg.norm(delta,axis=-1)
  if dist.max()>7.5 or dist.min()<2 or (-delta[...,1]/dist).min()<.5:continue
  r=delta@R;m,n=project(r,lab.shape[1],lab.shape[0]);L=cv2.remap(lab,m,n,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn0=cv2.remap(dyn,m,n,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  if not np.isin(L,[0,1]).all() or dyn0.any():continue
  m,n=project(r,I.shape[1],I.shape[0]);rgb=cv2.remap(I,m,n,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY).astype('f4')/255
  if gray.min()<.10 or gray.max()>.88:continue
  y=np.log(np.maximum(np.where(gray<.04045,gray/12.92,((gray+.055)/1.055)**2.4),.012))
  if np.quantile(y,.95)-np.quantile(y,.05)>.80:continue
  vals=spectrum(y);result[cls].append(vals)
  if i%4!=0 and len(samples[cls])<100:samples[cls].append((y-np.median(y)).astype('f4'))
  if sum(len(a)for a in result.values())>=18:break
 for cls,v in result.items():
  if v:rows.append({'cameraOrdinal':i,'tile':tile,'role':'reserve' if i%4==0 else 'fit','class':cls,'patchCount':len(v),'medianRelativeLogBandRMS':np.median(v,axis=0).tolist()})
 if i%24==0:print('1448',i,'patches',sum(q['patchCount'] for q in rows),flush=True)
# Existing physical native material at equivalent world-space sampling.
mat=p/'north-context-1016/active-day-1104/original-granite-1336/material-1338';T=json.load(open(mat/'material-1338-public.json'))['materials'];report={}
for cls in ('light','dark'):
 t=T[cls];im=np.asarray(Image.open(mat/t['file']).convert('RGB'),'f4')/255;h,w=im.shape[:2];sx,sy=t['tileExtentM'];gain=np.maximum(2*(im@np.array([.2126,.7152,.0722],dtype='f4')),.08);m=np.log(gain);ms=[]
 for _ in range(100):
  x=float(rng.uniform(0,w));y=float(rng.uniform(0,h));v=cv2.remap(m,(x+U0/ sx*w).astype('f4'),(y+V0/sy*h).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);ms.append(spectrum(v))
 source={k:[q for q in rows if q['class']==cls and q['role']==k]for k in ('fit','reserve')};A0=np.median([q['medianRelativeLogBandRMS']for q in source['fit']],axis=0);A1=np.median([q['medianRelativeLogBandRMS']for q in source['reserve']],axis=0);prior=np.median(ms,axis=0);ratio=A0/np.maximum(prior,.002);stable=abs(A0-A1)/np.maximum(A0,.002);report[cls]={'fitCameraCount':len(source['fit']),'cameraReserveCount':len(source['reserve']),'fitPatchCount':sum(q['patchCount']for q in source['fit']),'cameraReservePatchCount':sum(q['patchCount']for q in source['reserve']),'fitRelativeLogBandRMS':A0.tolist(),'reserveRelativeLogBandRMS':A1.tolist(),'existingPhysicalTextureBandRMS':prior.tolist(),'fitToExistingBandRatios':ratio.tolist(),'fitReserveRelativeDifference':stable.tolist(),'independentBandQualified':[bool(len(source['reserve'])>=5 and v<.25)for v in stable]}
rep={'metricPatchSizeM':N*step,'texelM':step,'physicalBands':region,'uniqueTrainingCameras':len({q['cameraOrdinal']for q in rows}),'classes':report,'limits':'Actual source radiance relative spectrum, not absolute albedo or exact same-patch texture. Source camera interior patches, semantic and geometry grid exclusion; existing physical texture resampled at same metric scale. Candidate material changes require actual rendered source comparison.'};(o/'grain-spectrum-1448-public.json').write_text(json.dumps(rep,indent=2));(o/'camera-aggregate-1448-private.json').write_text(json.dumps(rows,indent=2));np.savez_compressed(o/'relative-sample-patches-1448-private.npz',**{k:np.asarray(v,'f4') for k,v in samples.items()})
im=Image.new('RGB',(900,450),'#242424');g=ImageDraw.Draw(im);g.text((8,8),'Measured source physical grain bands vs current source-native material',fill='white')
for j,(cls,q) in enumerate(report.items()):
 for i,(a,b,c) in enumerate(zip(q['fitRelativeLogBandRMS'],q['reserveRelativeLogBandRMS'],q['existingPhysicalTextureBandRMS'])):
  x=60+i*270;y=205+j*210;g.text((x,y-150),cls+' '+region[i],fill='white')
  for k,(v,col,name) in enumerate(zip((a,b,c),('#ffb862','#78aed7','#c7c7c7'),('train','reserve','material'))):
   h=min(115,int(v/.12*115));g.rectangle((x+k*64,y-h-5,x+40+k*64,y-5),fill=col);g.text((x+k*64,y+1),name,fill='white');g.text((x+k*64,y+15),f'{v:.3f}',fill='white')
im.save(o/'grain-spectrum-1448-private.jpg',quality=94);print(rep,flush=True)
