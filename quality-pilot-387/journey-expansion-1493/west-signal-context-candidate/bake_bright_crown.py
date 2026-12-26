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
bid='1156865543'
p=poly[bid]
grade=-5.5602907484100275
Y=100.4
tower=json.load(open(P/'gutzlaff-signal-physical-candidate/gutzlaff-signal-public.json'))
tower_axis=np.array(tower['axisXZ']);tower_box=np.array(tower['mapFootprintXZ'])
train=[16,18,20,22,24,26,28,32,34,36,38,40,44,46,48,50,52,56,58,60]
validation=[30,42,54]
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



d=json.load(open(O/'bright-bake-public.json'));p=np.array(d['towerFootprintXZCandidate'])
lm=json.load(open(O/'bright-landmarks-private.json'))['fits'];c=np.array(lm['crown_peak']['xyz'])[[0,2]]
d0=unit(p[1]-p[0]);n0=np.array([-d0[1],d0[0]])
def rect(center,w,l):return np.array([center+d0*u+n0*v for u,v in [(-w/2,-l/2),(w/2,-l/2),(w/2,l/2),(-w/2,l/2)]])
def chamfer(p):return np.array([q for i,pt in enumerate(p)for q in [pt+.21*(p[i-1]-pt),pt+.21*(p[(i+1)%len(p)]-pt)]])
# Shared exact shape of v1, for sharper source appearance on observed crown only.
parts=[('glass',rect(c,25,25),rect(c,25,25),100.4,119.)]
for j,(r0,r1,y0,y1) in enumerate([(1.00,.76,119.,126.),(.78,.57,126.,132.),(.59,.38,132.,138.),(.40,.23,138.,143.),(.25,.065,143.,148.08)]):
 parts.append((f'tier{j}',chamfer(rect(c,25*r0,25*r0)),chamfer(rect(c,25*r1,25*r1)),y0,y1))
# Native source crop pixel size ~0.15m at tower distance; use full-resolution.
def imgfull(i):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_COLOR)
 l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0)>0
 return im,cv2.erode((((l==2)|(l==3))&m).astype('u1'),np.ones((3,3),'u1'))
# Build all candidate faces then iterate source photos once. Limit memory by retaining projected small surfaces only.
grids=[]
for lab,p0,p1,y0,y1 in parts:
 for k in range(len(p0)):
  k1=(k+1)%len(p0);a,b=p0[k],p0[k1];aa,bb=p1[k],p1[k1];L=(np.linalg.norm(b-a)+np.linalg.norm(bb-aa))/2
  h=max(10,int((y1-y0)/.14));w=max(10,int(L/.14));u=(np.arange(w)+.5)/w;v=(np.arange(h)+.5)/h
  bot=a+u[:,None]*(b-a);top=aa+u[:,None]*(bb-aa);xz=top[None,:,:]+v[:,None,None]*(bot-top)[None,:,:];q=np.empty((h,w,3),'f4');q[...,[0,2]]=xz;q[...,1]=y1-v[:,None]*(y1-y0)
  grids.append(dict(part=lab,k=k,q=q,a=a,b=b,totalArea=float(L*(y1-y0)),samples=[]))
for i in train[::2]:
 im=imgfull(i)
 for g in grids:
  r=sample(g['q'],i,g['a'],g['b'],im,reduced=1)
  if r is not None:g['samples'].append((i,r[0]))
 print('source',i,flush=True)
 del im
rows=[]
for g in grids:
 if len(g['samples'])<3:continue
 S=np.array([r[1]for r in g['samples']]);med,cnt,dev,_=consensus(S);err=np.mean(abs(S-med[None]),axis=-1);agree=err<.075
 station=C[[r[0]for r in g['samples']],2];span=np.nanmax(np.where(agree,station[:,None,None],np.nan),axis=0)-np.nanmin(np.where(agree,station[:,None,None],np.nan),axis=0)
 ok=(cnt>=3)&(dev<.040)&(span>=18)
 # Any projection of crown onto a wrong neighboring tier usually disagrees between translated views.
 pick=np.where(agree,err,999).argmin(0);yy,xx=np.indices(ok.shape);rgb=np.nan_to_num(.7*S[pick,yy,xx]+.3*med);rgba=np.concatenate([np.clip(rgb*255,0,255).astype('u1'),np.where(ok,255,0).astype('u1')[...,None]],axis=-1)
 name=f'bright-{g["part"]}-{g["k"]}-crown-dusk-private.png';cv2.imwrite(str(O/name),rgba[..., [2,1,0,3]])
 rows.append(dict(part=g['part'],edge=g['k'],atlas=name,supportedTexels=int(ok.sum()),supportedAreaM2=float(ok.mean()*g['totalArea'])))
report={'rows':rows,'supportedTexels':sum(r['supportedTexels']for r in rows),'supportedAreaM2':sum(r['supportedAreaM2']for r in rows),'limits':'Candidate crown shape is inferred from source photographs; only observed colors are supported by projected multi-view agreement. No independent appearance holdout or render. Native color dusk. Whole-photo reserves excluded.'}
(O/'bright-crown-v2-public.json').write_text(json.dumps(report,indent=2));print(report['supportedTexels'],report['supportedAreaM2'])
