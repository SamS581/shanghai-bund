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
p=Path('quality-pilot-387');s=p/'route-native-joints-1399';o=s/'dusk-material-light-fit-1440'/'persistent-field-1469';o.mkdir(parents=True,exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);F={q['tile']:q for q in json.load(open(s/'fit-1401/route-joints-1401-public.json'))['tiles']};B={q['tile']:q for q in json.load(open(s/'stripe-1402/route-stripes-1402-public.json'))['tiles']};A={q['tile']:q for q in json.load(open(s/'stripe-anchored-1406/stripe-anchored-phase-1406-public.json'))['tiles']};Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);Lamps=np.asarray([q['lightPosition'] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']]);Lamps=Lamps[:,[0,2,1]]*[1,1,-1];N=len(Lamps);rng=np.random.default_rng(1440);cv2.setNumThreads(1)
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

# Group source relative-luma samples into fixed metric ground cells.
# Multiple independent observations per cell reject unstable shadows/
# people boundaries. Each camera counts once per cell. Fit/geometry
# reserve remains source TRAIN-role; no whole appearance holdouts.
from collections import defaultdict
pitch=.40
cells=defaultdict(list)
for r in src:
 for g in r['groups']:
  P=np.asarray(g['points']);V=np.asarray(g['target']);ij=np.floor(P[:,[0,2]]/pitch).astype('i4');k=np.unique(ij,axis=0)
  for a,b in k:
   m=(ij[:,0]==a)&(ij[:,1]==b);cells[(r['tile'],int(g['class']),int(a),int(b))].append((int(r['cameraIndex']),r['role'],float(np.median(V[m]))))
rows=[];fit=[];reserve=[];allrows=[]
for key,v in cells.items():
 t,c,a,b=key;A=np.array([q[2]for q in v if q[1]=='fit']);B=np.array([q[2]for q in v if q[1]=='reserve'])
 if len(A)<3:continue
 med=float(np.median(A));mad=float(np.median(abs(A-med)));x,z=(a+.5)*pitch,(b+.5)*pitch;d0=float(np.min(np.hypot(Lamps[:,0]-x,Lamps[:,2]-z)));r={'tile':t,'class':c,'X':x,'Z':z,'fitCameraSupport':len(A),'geometryReserveSupport':len(B),'fitRelativeLogLuma':med,'fitMAD':mad,'reserveRelativeLogLuma':float(np.median(B))if len(B)else None,'distanceHorizontalToNearestLampM':d0,'qualifiedFitStability':mad<.13};allrows.append(r)
 if not r['qualifiedFitStability'] or not len(B):continue
 rows.append(r)
stats=[]
for t in sorted({q['tile']for q in rows}):
 for c in (0,1):
  q=[r for r in rows if r['tile']==t and r['class']==c];n=[r for r in q if 2<=r['distanceHorizontalToNearestLampM']<=4];f=[r for r in q if 6<=r['distanceHorizontalToNearestLampM']<=9]
  if min(len(n),len(f))<8:continue
  fit0=float(np.median([r['fitRelativeLogLuma']for r in n])-np.median([r['fitRelativeLogLuma']for r in f]));res0=float(np.median([r['reserveRelativeLogLuma']for r in n])-np.median([r['reserveRelativeLogLuma']for r in f]));stats.append({'tile':t,'class':c,'nearQualifiedCells':len(n),'farQualifiedCells':len(f),'persistentFitNearFarContrast':fit0,'independentReserveNearFarContrast':res0})
summary={}
for c in (0,1):
 q=[v for v in stats if v['class']==c]
 if not q:continue
 a=np.array([r['persistentFitNearFarContrast']for r in q]);b=np.array([r['independentReserveNearFarContrast']for r in q]);summary[str(c)]={'qualifiedTiles':len(q),'medianFitNearFarContrast':float(np.median(a)),'medianIndependentReserveNearFarContrast':float(np.median(b)),'tileFractionNearBrighterFit':float((a>0).mean()),'tileFractionNearBrighterReserve':float((b>0).mean())}
rep={'metricCellPitchM':pitch,'cellsWith3FitCameras':len(allrows),'stableFitAndIndependentReserveCells':len(rows),'qualifiedTileMaterialGroups':len(stats),'byMaterial':summary,'rows':stats,'limits':'Camera-centered relative radiance at repeated world cells, source fit MAD stability, separate source geometry camera reserve. Not exact lighting decomposition, static reflectance or measured lamp watts; moving shadows may still contribute. No whole-photo appearance holdout fit.'};(o/'persistent-field-1469-public.json').write_text(json.dumps(rep,indent=2));(o/'persistent-cells-1469-private.json').write_text(json.dumps(allrows));print(rep,flush=True)
