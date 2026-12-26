"""Audit inferred near-field granite pier surfaces against independent
cross-supported static stereo points. Fit offsets only (no shape change);
reserve a predeclared subset of training camera IDs for depth validation.
Entire photo holdouts remain excluded. No claims exact material or surfaces
where stereo cannot resolve a plane; report rejected/ambiguous candidates."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');out=p/'pier-plane-audit-1309';out.mkdir(exist_ok=True);faces=json.load(open(p/'pier-surface-faces-543-private.json'));Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda x:x['cameraLocalM'][2])
centers=np.array([np.asarray(q['world']).mean(0) for q in faces]);tree=cKDTree(centers);P=[];camera=[];geometric=[]
for j,q in enumerate(Q):
 path=Path('capture/depth')/(q['id']+'.npz')
 if not path.exists():continue
 D=np.load(path);h,w=D['shape'];i=D['index'];v,u=np.divmod(i,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=ray@np.asarray(q['rotationCameraToWorld']).T*D['depth'][:,None]+q['cameraLocalM']
 L=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));lh,lw=L.shape;lab=L[np.clip(((v+.5)/h*lh).astype(int),0,lh-1),np.clip(((u+.5)/w*lw).astype(int),0,lw-1)]
 ok=(D['agree']>=2)&(D['depth']<35)&np.isin(lab,[2,3,4]);X=X[ok];dist,_=tree.query(X);X=X[dist<1.2]
 if not len(X):continue
 P.append(X);camera.append(np.full(len(X),j,'i4'))
 if j%20==0:print('loaded',j,len(X),flush=True)
P=np.concatenate(P);camera=np.concatenate(camera);T=cKDTree(P);rows=[]
# Per-face parallel displacement candidate; robust across source cameras, not
# dozens of duplicated pixels from a single view. No adjustment of orientation.
for i,q in enumerate(faces):
 V=np.asarray(q['world']);C=V.mean(0);N=np.asarray(q['normal']);N/=np.linalg.norm(N);e=V[1]-V[0];a=np.linalg.norm(e);e/=a;f=V[3]-V[0];b=np.linalg.norm(f);f/=b
 if q['area']<.25:continue
 sel=np.array(T.query_ball_point(C,max(a,b)*.85+.40),dtype=int)
 if len(sel)<20:continue
 X=P[sel]-V[0];z=X@N;u=X@e/a;v=X@f/b
 # Inner face excludes corners/rail joins. Some quads nearly skewed;
 # constrain both parametric coordinates and parallel offsets.
 valid=(u>.12)&(u<.88)&(v>.12)&(v<.88)&(abs(z)<.33);z=z[valid];c=camera[sel][valid]
 if len(z)<24:continue
 per=[]
 for j in np.unique(c):
  r=z[c==j]
  if len(r)<6:continue
  # Choose dense mode rather than midpoint with a separate rail/edge.
  bins=np.linspace(-.33,.33,34);hist,_=np.histogram(r,bins);k=int(hist.argmax());mid=(bins[k]+bins[k+1])*.5
  r1=r[abs(r-mid)<.055]
  if len(r1)<5 or len(r1)/len(r)<.30:continue
  per.append({'cameraIndex':int(j),'reserve':bool(j%4==1),'n':int(len(r)),'modeSupport':int(len(r1)),'offsetM':float(np.median(r1)),'madM':float(np.median(abs(r1-np.median(r1))))})
 A=np.array([q['offsetM'] for q in per if not q['reserve']]);B=np.array([q['offsetM'] for q in per if q['reserve']])
 if len(A)<3 or len(B)<1:continue
 off=float(np.median(A));spread=float(np.median(abs(A-off)));before=float(np.median(abs(B)));after=float(np.median(abs(B-off)));accept=bool(abs(off)>.025 and abs(off)<.18 and spread<.055 and after<before*.70 and after<.075 and max(abs(B-off))<.14)
 rows.append({'index':i,'object':q['object'],'face':q['face'],'areaM2':q['area'],'sourceStatus':q['sourceStatus'],'centerWorldM':C.tolist(),'normalWorld':N.tolist(),'points':len(z),'fitCameras':len(A),'reserveCameras':len(B),'offsetM':off,'fitMADm':spread,'beforeReserveAbsM':before,'afterReserveAbsM':after,'accepted':accept,'perCamera':per})
 print(i,q['face'],len(A),len(B),round(off,3),round(before,3),round(after,3),accept,flush=True)
r={'rows':rows,'acceptedCount':sum(r['accepted'] for r in rows),'auditedFaces':len(rows),'sourceStaticCrossSupportedPoints':len(P),'limits':'Training camera depth sub-split (not whole-photo appearance holdouts); SEM and >=2 stereo agreement. Parallel offsets capped 18cm. No new surfaces or geometry selected; project independently before application.'};(out/'offsets-1309-private.json').write_text(json.dumps(r,indent=2));pub={**r,'rows':[{k:v for k,v in q.items() if k not in ['centerWorldM','normalWorld','perCamera']}for q in rows]};(out/'offsets-1309-public.json').write_text(json.dumps(pub,indent=2));print('accepted',r['acceptedCount'],'of',len(rows),'points',len(P),flush=True)
