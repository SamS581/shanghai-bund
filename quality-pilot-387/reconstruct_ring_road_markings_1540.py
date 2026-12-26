"""2023 source-constrained central roundabout island and road stripe
geometry, with 2026 train-photo corroboration. No source vehicles,
people, displays or moving traffic baked. White-paint candidates are
only selected if multiple recent source views show local contrast."""
import numpy as np,json,cv2,math,warnings,time
from pathlib import Path
from scipy.optimize import least_squares
from functools import lru_cache
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ring-road-geometry-1540';D.mkdir(exist_ok=True)
fit=json.load(open(P/'pearl-ring-aerial-fit-1521/ring-aerial-fit-1521-public.json'));ring=json.load(open(P/'pearl-ring-physical-1523/ring-physical-1523-public.json'));RC=np.array(ring['centerXZ']);Y=ring['assumedGradeY'];C=np.array(fit['cameraCandidateXYZ']);F=np.array(fit['cameraForwardCandidate']);rr=np.cross(F,[0,1,0]);rr/=np.linalg.norm(rr);up=np.cross(rr,F);ro=fit['parameters'][4];rr,up=rr*np.cos(ro)+up*np.sin(ro),up*np.cos(ro)-rr*np.sin(ro);fx=1000*35/35.7*fit['parameters'][5];cy=1000*6336/9504/2+fit['parameters'][6]
def project(xz,y):
 n=xz.shape[:-1];q=np.stack([xz[...,0],np.full(n,y),xz[...,1]],-1)-C;d=q@F;return np.stack([500+fx*(q@rr)/d,cy-fx*(q@up)/d],-1),d
# Manual fixed aerial source green island boundary, 1000px preview.
OBS=np.array([[477,355],[420,361],[382,378],[357,405],[361,432],[388,457],[438,473],[477,477],[523,472],[560,455],[587,429],[594,405],[579,388],[550,373],[515,361]],float);sel=np.arange(len(OBS))%4!=1
from scipy.spatial import cKDTree
ang=np.linspace(0,2*np.pi,1440,endpoint=False)
def proj_island(x):
 return project(RC+x[:2]+x[2]*np.stack([np.cos(ang),np.sin(ang)],1),Y+.25)[0]
def fun(x):return cKDTree(proj_island(x)).query(OBS[sel])[0]
res=least_squares(fun,[0,0,22.],bounds=([-6,-6,16],[6,6,30]),loss='soft_l1',f_scale=2,max_nfev=200);off=res.x[:2];rad=float(res.x[2]);island=RC+off;uv=proj_island(res.x);err=cKDTree(uv).query(OBS)[0]
# Rectify actual licensed original ground view, 0.12m cells. Keep only
# asphalt area below bridge. Camera is approximate and not surveyed.
pitch=.12;half=56.4;N=int(2*half/pitch);lo=RC-half;zz,xx=np.meshgrid(lo[1]+(np.arange(N)+.5)*pitch,lo[0]+(np.arange(N)+.5)*pitch,indexing='ij');XZ=np.stack([xx,zz],-1);U,dep=project(XZ,Y+.02);src=cv2.imread(str(P/'licensed-reference-1518/pearl_ring_aerial_2023.jpg'),cv2.IMREAD_REDUCED_COLOR_2);H,W=src.shape[:2];im=cv2.remap(src,(U[...,0]*W/1000).astype('f4'),(U[...,1]*H/(1000*6336/9504)).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255.
mask=(np.linalg.norm(XZ-RC,axis=-1)<52.7)&(np.linalg.norm(XZ-island,axis=-1)>rad+1.0)&(dep>0)&(U[...,0]>0)&(U[...,0]<1000)&(U[...,1]>0)&(U[...,1]<666)
gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);top=gray-cv2.morphologyEx(gray,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)));white=mask&(gray>.48)&(top>.065)&((im.max(-1)-im.min(-1))<.23)
# Remove compact bright blobs (cars etc.), retain narrow paint.
num,lab,stats,_=cv2.connectedComponentsWithStats(white.astype('u1'));chosen=np.zeros(num,bool)
for i in range(1,num):
 x,y,w,h,area=stats[i];aspect=max(w,h)/max(1,min(w,h))
 if area>=4 and (area<75 or aspect>2.4 or area/(w*h)<.32):chosen[i]=True
clean=chosen[lab]
lines=cv2.HoughLinesP(clean.astype('u1')*255,1,np.pi/360,threshold=12,minLineLength=int(1.9/pitch),maxLineGap=int(.55/pitch))
assert lines is not None
print("aerial line candidates",len(lines),flush=True)
candidates=[]
for l0 in lines[:,0]:
 a=lo+(np.array(l0[:2])+.5)*pitch;b=lo+(np.array(l0[2:])+.5)*pitch;L=np.linalg.norm(b-a)
 if L<1.8 or L>23:continue
 candidates.append((a,b,L))
# Limit duplicate and crowded candidate line tests; long first.
cand=[];seen=np.zeros_like(white,dtype='u1')
for a,b,L in sorted(candidates,key=lambda q:-q[2]):
 p0=np.linspace(a,b,18);idx=np.clip(((p0-lo)/pitch).astype(int),0,N-1)
 if seen[idx[:,1],idx[:,0]].mean()>.35:continue
 cv2.line(seen,tuple(idx[0]),tuple(idx[-1]),1,4);cand.append((a,b,L))
# 2026 primary evidence: all train role, calibrated device height on ring.
poses=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));cam=[q for q in poses if q['sequence']=='r2KyS04ZVvRltxAJsOonIe'and q['role']=='train-candidate' and abs(np.linalg.norm(np.array([q['candidateCameraLocalM'][0],q['candidateCameraLocalM'][2]])-RC)-58.75)<4.25];CC=np.array([[q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]for q in cam],'f4');R=np.array([q['rotationCameraToWorld']for q in cam],'f4');files={f.stem:f for fo in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in fo.glob('*.jpg')}
cv2.setNumThreads(2)
@lru_cache(maxsize=12)
def load(i):
 a=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_4);assert a is not None;return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f4')/255.
def sample(q,i):
 im=load(i);H,W=im.shape;p=np.c_[q[:,0],np.full(len(q),Y+.02),q[:,1]].astype('f4');u=(p-CC[i])@R[i];d=np.linalg.norm(u,axis=1);x=np.mod(np.arctan2(u[:,0],-u[:,2]),2*np.pi)*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(u[:,1]/d,-1,1))/np.pi)*H-.5
 return cv2.remap(im,x.astype('f4')[None],y.astype('f4')[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[0]
selected=[];rows=[];out=np.zeros_like(clean,dtype='u1')
for k,(a,b,L) in enumerate(cand[:150]):
 t=(b-a)/L;n0=np.array([-t[1],t[0]]);m=(a+b)/2;indices=np.argsort(np.linalg.norm(CC[:,[0,2]]-m,axis=1));indices=[int(i)for i in indices if 11<np.linalg.norm(CC[i,[0,2]]-m)<55][:7]
 if len(indices)<3:continue
 line=np.linspace(a,b,max(10,int(L/.25)));offsets=np.arange(-1.2,1.21,.15);grid=line[None]+offsets[:,None,None]*n0[None,None];shape=grid.shape[:2];q=grid.reshape(-1,2);score=[]
 for i in indices:
  center0=sample(q,i).reshape(shape);side0=(sample(q+n0*.26,i).reshape(shape)+sample(q-n0*.26,i).reshape(shape))/2;diff=center0-side0;v=np.median(diff,axis=1);score.append(np.where(np.mean(diff>.01,axis=1)>.45,v,np.minimum(v,0.)))
 S=np.stack(score,axis=1); # candidate offset only; require >=3 recent source contrasts
 voting=(S>.035).sum(1);rank=np.median(np.sort(S,axis=1)[:,-3:],axis=1);best=int(np.argmax(rank));numAgree=int(voting[best]);strong=numAgree>=3 and rank[best]>.04
 print('road line',k,numAgree,round(float(rank[best]),3),strong,flush=True)
 rows.append({'candidate':k,'lengthM':float(L),'corroboratingTrainViews':numAgree,'offsetM':float(offsets[best]),'top3MedianContrast':float(rank[best]),'selected':bool(strong)})
 if not strong:continue
 aa=a+n0*offsets[best];bb=b+n0*offsets[best];selected.append({'startXZ':aa.tolist(),'endXZ':bb.tolist(),'widthM':.14,'lengthM':float(L),'agreeingTrainViews':numAgree});cv2.line(out,tuple(((aa-lo)/pitch).astype(int)),tuple(((bb-lo)/pitch).astype(int)),255,1)
rep={'sourceAerial':'https://commons.wikimedia.org/wiki/File:明珠环.jpg','sourceDate':'2023-09-17','islandCenterXZ':island.tolist(),'islandRadiusM':rad,'islandFitMedianPx':float(np.median(err[sel])),'islandReserveMedianPx':float(np.median(err[~sel])),'initialAerialLineCandidates':len(cand),'recentCandidateTested':len(rows),'recentCorroboratedSegments':len(selected),'recentCorroboratedLengthM':sum(q['lengthM']for q in selected),'roadGradeAssumedY':Y,'paintSegments':selected,'limits':'Approximate ground/camera height. Aerial source candidate markings corroborated by local 2026 intensity contrast in at least three train photos, not guaranteed current paint exactness; no dynamic vehicles or source texture baked. Whole holdout photos untouched. Physical road/land geometry candidate.'}
(D/'ring-road-1540-public.json').write_text(json.dumps(rep,indent=2));cv2.imwrite(str(D/'stripe-mask-1540.png'),out);cv2.imwrite(str(D/'aerial-rectified-private.jpg'),(im*255).clip(0,255).astype('u1'));cv2.imwrite(str(D/'aerial-candidates-private.png'),(clean*255).astype('u1'))
# Proof overlay actual source reference with reconstructed median and
# only genuinely corroborated lines. Actual photo, not render.
im0=Image.open(P/'licensed-reference-1518/pearl_ring_aerial_2023.jpg').convert('RGB').resize((1000,667));d=ImageDraw.Draw(im0);d.line([tuple(v)for v in uv],fill='#3aff91',width=3)
for q in selected:
 uv0,_=project(np.array([q['startXZ'],q['endXZ']]),Y+.02);d.line([tuple(v)for v in uv0],fill='#ffcc44',width=2)
d.rectangle((0,0,1000,27),fill='#171c26');d.text((6,7),f'Island fit (green); 2026-correlated paint candidates (gold): {len(selected)}',fill='white');im0.save(D/'road-markings-overlay-1540-private.jpg',quality=93);print(rep,flush=True)
