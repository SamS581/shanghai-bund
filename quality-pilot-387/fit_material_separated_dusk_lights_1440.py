"""Train-only source radiance test of individual physical promenade lamp
profiles, after removing measured light/dark stone material classes.
Camera/class centered observations remove global exposure and class
reflectance; robustly fit nonnegative illumination basis with real
lamp positions. Separate TRAIN-role camera reserve; no whole appearance
heldout images, no absolute power claim. Source RGB color is not albedo.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import lsq_linear
p=Path('quality-pilot-387');s=p/'route-native-joints-1399';o=s/'dusk-material-light-fit-1440';o.mkdir(exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);F={q['tile']:q for q in json.load(open(s/'fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(s/'stripe-1402/route-stripes-1402-public.json'))['tiles']};A={q['tile']:q for q in json.load(open(s/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);Lamps=np.asarray([q['lightPosition'] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']]);Lamps=Lamps[:,[0,2,1]]*[1,1,-1];N=len(Lamps);rng=np.random.default_rng(1440);cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def proj(r,w,h):
 n=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])/(2*np.pi)%1)*w-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/np.maximum(n,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
src=[];step=.105
for i,q in enumerate(Q):
 C=np.asarray(q['cameraLocalM']);z=C[2];tile=next((t['tile'] for t in G['tiles'] if t['boundsXZ'][1]<=z<t['boundsXZ'][3]),None);b=B.get(tile);a=A.get(tile)
 if not b or not b['qualifiedBandCandidate']:continue
 f=F[tile];tl=next(t for t in G['tiles'] if t['tile']==tile);lo,hi=tl['boundsXZ'][1::2];bands=[(q['candidateStartVM'],q['candidateEndVM']) for q in a['bands']] if a else [(q['centerVM']-q['widthM']/2,q['centerVM']+q['widthM']/2) for q in b['bands']]
 cx=float(np.interp(z,E[:,0],E[:,1]));X,Z=np.meshgrid(np.arange(cx-4.3,cx+4.3,step),np.arange(max(lo,z-7),min(hi,z+7),step));P=np.stack([X,gy(X,Z),Z],-1);delta=P-C;dist=np.linalg.norm(delta,axis=-1);r=delta@np.asarray(q['rotationCameraToWorld']);cen=np.interp(Z,E[:,0],E[:,1]);valid=(dist<11)&(dist>2)&(-delta[...,1]/np.maximum(dist,1e-8)>.28)&(abs(X-cen)<3.7);lab=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));u,v=proj(r,lab.shape[1],lab.shape[0]);L=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((13,13),'u1')),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);I=cv2.imread(str(Path('native-route-train')/(q['id']+'.jpg')));u,v=proj(r,I.shape[1],I.shape[0]);rgb=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype('f4')/255.;Y=rgb@np.array([.2126,.7152,.0722]);valid&=np.isin(L,[0,1])&(dyn==0)&(Y>.12)&(Y<.83);valid=cv2.erode(valid.astype('u1'),np.ones((3,3),'u1'))>0
 th=f['orientationRadians'];U=np.cos(th)*X+np.sin(th)*Z;V=-np.sin(th)*X+np.cos(th)*Z
 for k,v in enumerate([U,V]):
  h=next((q for q in f['axes'] if q['axis']==k),{})
  if h.get('qualifiedWorldGrid'):valid&=abs((v/h['pitchM']-h['phase']+.5)%1-.5)*h['pitchM']>.055
 dark=np.zeros(X.shape,bool);near=np.zeros(X.shape,bool)
 for l,h in bands:dark|=(V>l+.13)&(V<h-.13);near|=(abs(V-l)<.13)|(abs(V-h)<.13)
 valid&=~near;M=[valid&~dark,valid&dark]
 if min(m.sum() for m in M)<180:continue
 med=[np.median(rgb[m],axis=0) for m in M]
 if np.mean(med[0]-med[1])<.025:continue
 row={'cameraIndex':i,'tile':tile,'role':'reserve' if i%4==1 else 'fit','groups':[]}
 for k,m in enumerate(M):
  idx=np.flatnonzero(m.ravel());idx=rng.choice(idx,min(550,len(idx)),replace=False);pp=P.reshape(-1,3)[idx];v=rgb.reshape(-1,3)[idx];rgbLin=lin(v);logY=np.log(np.maximum(rgbLin@np.array([.2126,.7152,.0722]),.003));target=logY-np.median(logY)
  # Basis actual up-facing irradiance from measured lights. Normalize
  # coefficients relatively; omit occlusions here, no watts inferred.
  delta=Lamps[None,:,:]-pp[:,None,:];D=np.linalg.norm(delta,axis=-1);inc=np.maximum(delta[:,:,1]/np.maximum(D,.01),0);iso=inc/(D**2+.05);direction=np.array([-.30,-1,0]);direction/=np.linalg.norm(direction);co=np.maximum((-delta@direction)/np.maximum(D,.01),0);direct=4*inc*co/(D**2+.05)
  row['groups'].append({'class':k,'points':pp.astype('f4'),'rgb':v.astype('f4'),'target':target.astype('f4'),'iso':iso.astype('f4'),'direct':direct.astype('f4')})
 src.append(row)
 if i%18==0:print('source',i,len(src),flush=True)
# Center within each actual camera/material group; use equal camera-class
# weight and robust Huber reweighting rather than treating all pixels as
# independent camera measurements. Broad material bands not fit to light.
train=[r for r in src if r['role']=='fit'];reserve=[r for r in src if r['role']=='reserve'];assert len(train)>55 and len(reserve)>12
def design(group,blend,indiv):
 B=(1-blend)*group['iso']+blend*group['direct'];B=B if indiv else B.sum(1)[:,None];B-=np.median(B,axis=0,keepdims=True);return B
def arrays(data,blend,indiv):
 X=[];Y=[];W=[]
 for r in data:
  for g in r['groups']:
   X.append(design(g,blend,indiv));Y.append(g['target']);W.extend([1/np.sqrt(len(g['target']))]*len(g['target']))
 return np.concatenate(X),np.concatenate(Y),np.asarray(W)
def score(data,blend,indiv,coef):
 per=[];prior=[];wins=0
 for r in data:
  a=[];b=[]
  for g in r['groups']:
   t=g['target'];a.append(float(np.median(abs(t))));b.append(float(np.median(abs(t-design(g,blend,indiv)@coef))))
  x=np.mean(a);y=np.mean(b);wins+=y<x;per.append(float(y));prior.append(float(x))
 return {'ambientError':float(np.mean(prior)),'candidateError':float(np.mean(per)),'cameraWins':int(wins),'perCamera':per,'ambientPerCamera':prior,'meanReductionPct':100*(1-np.mean(per)/max(np.mean(prior),1e-8))}
models=[]
for blend in [0.,.5,1.]:
 for indiv in (False,True):
  X,Y,W=arrays(train,blend,indiv);scale=np.sqrt(np.sum((X*W[:,None])**2,axis=0));Xn=X/np.maximum(scale,1e-4);reg=.15 if indiv else .01;coef=np.zeros(X.shape[1])
  for k in range(4):
   err=Y-Xn@coef;rob=np.sqrt(np.minimum(1.,.17/np.maximum(abs(err),.001)));w=W*rob;AA=np.r_[Xn*w[:,None],np.eye(X.shape[1])*reg];bb=np.r_[Y*w,np.zeros(X.shape[1])];coef=lsq_linear(AA,bb,bounds=(0,np.inf),max_iter=60,lsmr_tol='auto').x
  coef/=np.maximum(scale,1e-4);a=score(train,blend,indiv,coef);b=score(reserve,blend,indiv,coef);rep={'directionalFraction':blend,'individualLampWeights':indiv,'training':{k:v for k,v in a.items() if not k.endswith('Camera')},'reserve':{k:v for k,v in b.items() if not k.endswith('Camera')},'fitNonzeroWeights':int((coef>.02).sum()),'relativeWeights':coef.tolist()};models.append(rep);print('model',blend,indiv,b['meanReductionPct'],b['cameraWins'],flush=True)
# Models are evaluated on geometry-reserved TRAIN camera source masks.
# Only consider individual model if robust transfer, not an absolute light solution.
best=max([m for m in models if m['individualLampWeights']],key=lambda m:m['reserve']['meanReductionPct']);shared=max([m for m in models if not m['individualLampWeights']],key=lambda m:m['reserve']['meanReductionPct'])
qual=bool(best['reserve']['meanReductionPct']>5 and best['reserve']['meanReductionPct']>shared['reserve']['meanReductionPct']+2 and best['reserve']['cameraWins']>=.70*len(reserve))
out={'fitSourceCameraCount':len(train),'geometryReserveSourceCameraCount':len(reserve),'materialSeparatedSamples':sum(len(g['target']) for r in src for g in r['groups']),'realLampCount':N,'models':[{k:v for k,v in m.items() if k!='relativeWeights'} for m in models],'bestIndividual':{k:v for k,v in best.items() if k!='relativeWeights'},'bestShared':{k:v for k,v in shared.items() if k!='relativeWeights'},'qualifiedIndividualSourceFit':qual,'limits':'Approximate linear centered log-luminance per known actual material class within each source camera. Lamp basis uses real positions but not actual measured light output, visibility or dynamic cast shadows. No whole appearance heldout used, actual scene selection requires physical calibration and independent render.'};(o/'dusk-light-fit-1440-public.json').write_text(json.dumps(out,indent=2));(o/'relative-lamp-weights-1440-private.json').write_text(json.dumps({'models':models,'lampWorldM':Lamps.tolist()},indent=2));print({k:v for k,v in out.items() if k not in ('models','bestIndividual','bestShared')},flush=True)
