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
p=Path('quality-pilot-387');s=p/'route-native-joints-1399';o=s/'dusk-material-light-fit-1440'/'radial-source-1463';o.mkdir(parents=True,exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);F={q['tile']:q for q in json.load(open(s/'fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(s/'stripe-1402/route-stripes-1402-public.json'))['tiles']};A={q['tile']:q for q in json.load(open(s/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);Lamps=np.asarray([q['lightPosition'] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']]);Lamps=Lamps[:,[0,2,1]]*[1,1,-1];N=len(Lamps);rng=np.random.default_rng(1440);cv2.setNumThreads(1)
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
# Direct measured source near/far luma per camera and same stone class.
# This is complementary to 1440 parametric fit and does not assume
# lamp output. Camera groups balanced, no source whole appearance holdout.
rows=[]
for r in src:
 for g in r['groups']:
  P=g['points'];D=np.linalg.norm(P[:,None,[0,2]]-Lamps[None,:,[0,2]],axis=2);nearest=D.min(1);near=(nearest>=2)&(nearest<=4);far=(nearest>=6)&(nearest<=9);Y=g['target']
  if near.sum()<25 or far.sum()<25:continue
  rows.append({'cameraOrdinal':int(r['cameraIndex']),'tile':r['tile'],'role':r['role'],'stoneClass':int(g['class']),'nearSamples':int(near.sum()),'farSamples':int(far.sum()),'observedNearMinusFarCenteredLogLuma':float(np.median(Y[near])-np.median(Y[far]))})
stats={}
for role in ('fit','reserve'):
 stats[role]={}
 for cls in (0,1):
  a=[q for q in rows if q['role']==role and q['stoneClass']==cls];v=np.array([q['observedNearMinusFarCenteredLogLuma']for q in a]);stats[role][str(cls)]={'cameraGroups':len(a),'nearSamples':sum(q['nearSamples']for q in a),'farSamples':sum(q['farSamples']for q in a),'medianNearFarContrastLogLuma':float(np.median(v))if len(v)else None,'fractionNearBrighter':float((v>0).mean())if len(v)else None,'p10p90':np.quantile(v,[.1,.9]).tolist()if len(v)else []}
rep={'nativeSourceCameraCount':len(src),'qualifyingCameraGroups':len(rows),'horizontalNearRangeM':[2,4],'horizontalFarRangeM':[6,9],'roleStats':stats,'limits':'Actual source within-camera same-material brightness difference, nearest measured lamp horizontal distance. Shadows and other lights may contribute; approximate effective radial target, not actual lamp watts or causal illumination. Whole-photo appearance reserves excluded.'};(o/'radial-source-1463-public.json').write_text(json.dumps(rep,indent=2));(o/'per-camera-radial-1463-private.json').write_text(json.dumps(rows,indent=2));print(rep,flush=True)
