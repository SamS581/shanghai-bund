"""Source-calibrated facade candidate. Source images/masks private.
Map outlines are preserved separately. Pose and shift not surveyed.
Photometry source dusk appearance, not neutral PBR.
Run from repo root with python3 numpy scipy and opencv."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,numpy as np,cv2,xml.etree.ElementTree as ET,warnings,math
cv2.setNumThreads(1)
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
P=Path(__file__).resolve().parent.parent;O=Path(__file__).resolve().parent
F=P/'west-full-feature-refine-1559';A=np.load(F/'west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cam=json.load(open(F/'camera-list-1559-private.json')); M=P/'west-full-masks-1564'
files={f.stem:f for fo in [P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')}
root=ET.parse(P/'map/journey-corridor.osm').getroot();o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];ns={n.get('id'):[(float(n.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(n.get('lat')))*o['metersPerDegLat']]for n in root.findall('node')}
from crop_context import poly,unit
bid='439877626'
p=poly[bid]
grade=-5.5602907484100275
Y=16.0
tower=json.load(open(P/'gutzlaff-signal-physical-candidate/gutzlaff-signal-public.json'))
tower_axis=np.array(tower['axisXZ']);tower_box=np.array(tower['mapFootprintXZ'])
train=[36,38,40,42,44,46,48,50,52,54,56,58,60,62,64,66,68,70]
validation=[72,74,76,78,80]
def face_grid(p0,p1,y0,y1,pitch):
 length=np.linalg.norm(p1-p0);w=max(8,int(np.ceil(length/pitch)));h=max(8,int(np.ceil((y1-y0)/pitch)));u=(np.arange(w)+.5)/w;v=(np.arange(h)+.5)/h;pt=p0[None,None,:]+u[None,:,None]*(p1-p0)[None,None,:];q=np.empty((h,w,3),'f4');q[...,0]=pt[...,0];q[...,2]=pt[...,1];q[...,1]=y1-v[:,None]*(y1-y0);return q,length
def image(i,reduced=4):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_4 if reduced==4 else cv2.IMREAD_REDUCED_COLOR_2)
 assert im is not None
 l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0)>0
 # Only building / rigid wall semantic; not trees, people, vehicles, sidewalk, sky.
 mask=((l==2)|(l==3))&m
 mask=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'),iterations=1)
 return im,mask
def proj(q,c,r,h,w):
 v=(q-c)@r;d=np.linalg.norm(v,axis=-1);x=(np.mod(np.arctan2(v[...,0],-v[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(v[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
 return x,y
def blocked_tower(q,c):
 v=q[..., [0,2]]-c[[0,2]];w=tower_axis-c[[0,2]];den=(v*v).sum(-1);t=np.clip((v*w).sum(-1)/np.maximum(den,1e-8),0,1);pt=c[[0,2]]+t[...,None]*v;yy=c[1]+t*(q[...,1]-c[1]);d=np.linalg.norm(pt-tower_axis,axis=-1)
 # Shaft/crown silhouette expanded conservatively; tower base map oriented bounding box.
 a=tower_box[1]-tower_box[0];b=tower_box[3]-tower_box[0];ua=unit(a);ub=unit(b);w0=q[..., [0,2]]-c[[0,2]];mid=tower_box.mean(0);t0=np.clip(((mid-c[[0,2]])*w0).sum(-1)/np.maximum(den,1e-8),0,1);pt0=c[[0,2]]+t0[...,None]*w0;dd=pt0-mid;yy0=c[1]+t0*(q[...,1]-c[1])
 base=(abs((dd*ua).sum(-1))<np.linalg.norm(a)/2+1.0)&(abs((dd*ub).sum(-1))<np.linalg.norm(b)/2+1.0)&(yy0<grade+10)&(yy0>grade-.5)&(t0>.001)&(t0<.999)
 shaft=(d<2.65)&(yy>grade+6)&(yy<grade+50)&(t>.001)&(t<.999)
 return base|shaft
def sample(q,i,face0,face1,im_m=None,reduced=4):
 mid=(face0+face1)/2; d=unit(face1-face0);n=np.array([d[1],-d[0]])
 # incidence angle with positive-facing exterior; min 0.22 cosine
 v=C[i][[0,2]]-mid;cos=float(np.dot(unit(v),n));dist=np.linalg.norm(v)
 if cos<.22:return None
 im,mask=image(i,reduced) if im_m is None else im_m
 h,w=im.shape[:2];x,y=proj(q,C[i],R[i],h,w);cl=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')[...,::-1]/255.
 mh,mw=mask.shape;x1,y1=proj(q,C[i],R[i],mh,mw);valid=cv2.remap(mask,x1,y1,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 valid&=~blocked_tower(q,C[i]);cl[~valid]=np.nan
 return cl,cos,float(dist)
def consensus(stack):
 S=np.array(stack); med=np.nanmedian(S,axis=0);e=np.mean(abs(S-med[None]),axis=-1);valid=np.isfinite(e);agree=valid&(e<.095)
 cnt=agree.sum(0);obs=np.isfinite(S[...,0]).sum(0)
 # score: median-centered per-view deviations, weighted to prevent coverage dropping
 dev=np.nansum(np.where(agree,e,np.nan),axis=0)/np.maximum(cnt,1)
 return med,cnt,dev,obs

# Compare map translations only using the upper stone facade and static masks.
def fit_shift(shift,ids,cache):
 scores=[]
 for k in [0,1,2]:
  a,b=p[k]+shift,p[(k+1)%len(p)]+shift
  q,L=face_grid(a,b,8,15.5,.3);q=q[:,int(q.shape[1]*.15):int(q.shape[1]*.8)]
  rows=[sample(q,i,a,b,cache[i]) for i in ids];S=[r[0] for r in rows if r is not None]
  if len(S)<3:continue
  _,cnt,dev,_=consensus(S);ok=cnt>=3
  scores.append((float(np.where(ok,dev,.17).mean()),float(ok.mean())))
 return np.mean(scores,axis=0).tolist() if scores else [1.,0.]
cache={i:image(i,4) for i in train}
shifts=[np.array([x,z]) for x in [-4,-2,0,2,4]for z in [-4,-2,0,2,4]]
scores=[fit_shift(x,train,cache) for x in shifts];j=int(np.argmin([x[0] for x in scores]));shift=shifts[j]
if np.any(np.abs(shift)==4):print('boundary fit; using map prior',shift);shift=np.array([0.,0.])
print('selected',shift,'score',scores[j],flush=True)
p0=p.copy();p=p+shift;faces=[]
for k,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 q,L=face_grid(a,b,grade,Y,.09);rows=[]
 for i in train:
  r=sample(q,i,a,b,reduced=2)
  if r is not None:rows.append((i,*r))
 if len(rows)<3:faces.append(dict(edge=k,supportedTexels=0,supportedAreaM2=0,atlas=None));continue
 S=np.array([r[1]for r in rows]);med,cnt,dev,obs=consensus(S);agree=np.mean(abs(S-med[None]),axis=-1)<.085
 station=C[[r[0]for r in rows],2];span=np.nanmax(np.where(agree,station[:,None,None],np.nan),axis=0)-np.nanmin(np.where(agree,station[:,None,None],np.nan),axis=0)
 ok=(cnt>=3)&(dev<.045)&(span>=10)
 # exclude turret footprint and uncertain lower/moving object overlap
 ok&=q[...,1]>-2.0
 pick=np.where(agree,np.mean(abs(S-med[None]),axis=-1),999).argmin(0);yy,xx=np.indices(ok.shape);sharp=S[pick,yy,xx]
 rgb=np.nan_to_num(.6*sharp+.4*med)
 rgba=np.concatenate([np.clip(rgb*255,0,255).astype('u1'),np.where(ok,255,0).astype('u1')[...,None]],axis=-1)
 name=f'kaishi-edge-{k}-dusk-private.png';cv2.imwrite(str(O/name),rgba[..., [2,1,0,3]])
 rows=[]
 for i in validation:
  r=sample(q,i,a,b,reduced=2)
  if r is None:continue
  good=ok&np.isfinite(r[0][...,0]); 
  if good.sum()>50:rows.append({'i':i,'n':int(good.sum()),'MAE':float(np.mean(abs(rgb[good]-r[0][good])))})
 faces.append(dict(edge=k,supportedTexels=int(ok.sum()),supportedAreaM2=float(ok.mean()*L*(Y-grade)),totalAreaM2=float(L*(Y-grade)),atlas=name,appearanceReserve=rows))
 print(k,faces[-1],flush=True)
report={'way':bid,'originalMappedFootprintXZ':p0.tolist(),'candidateFootprintXZ':p.tolist(),'offsetXZ':shift.tolist(),'fitDomainTrainingScores':[{'shift':x.tolist(),'score':s}for x,s in zip(shifts,scores)],'corniceTopY':Y,'gradeYInferred':grade,'faces':faces,'supportedAreaM2':sum(f['supportedAreaM2']for f in faces),'supportedTexels':sum(f['supportedTexels']for f in faces),'limits':'Static source consensus not optical albedo; 2026 dusk appearance. Mask building confidence and multi-view agreement reject many foreground objects but geometry not independently surveyed. Separate refined reserve camera validation; not true whole-photo holdout.'}
(O/'kaishi-bake-public.json').write_text(json.dumps(report,indent=2))
