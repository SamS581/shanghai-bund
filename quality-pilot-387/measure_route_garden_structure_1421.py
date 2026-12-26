"""Identify continuous potential low vertical retaining/seat structures from actual
static-label training stereo outside the active walking corridor.
Separate camera geometry reserve, camera-balanced 3D voxels, reject
unobserved gaps and existing central seat. No inference of rear width
or material, no geometry inserted yet. Whole appearance holdouts excluded.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');o=p/'route-garden-structure-1421';o.mkdir(exist_ok=True);G=json.load(open('release382/Full-scene/scene-manifest.json'));E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);N=G['westBorder']['nodes'];bz=np.array([q['zM'] for q in N]);bo=np.array([q['smoothOffsetM'] for q in N]);q0=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2])
def gy(x,z):
 a,b,c=G['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in G['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def border(z):return np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo)
P=[];A=[];I=[];C=[]
for i,q in enumerate(q0):
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));h,w=d['shape'];v,u=np.divmod(d['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);X=(ray@np.asarray(q['rotationCameraToWorld']).T)*d['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));lab=L[np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1),np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1)];x,y,z=X.T;relx=x-border(z);relh=y-gy(x,z);margin=np.interp(z,E[:,0],E[:,1]+E[:,2])-x
 # 1m beyond existing walk footprint. Interior of low masonry only, not
 # floor semantic or foliage, and enough independent stereo agreement.
 m=(z>E[0,0])&(z<E[-1,0])&(abs(relx)<3.1)&(relh>.08)&(relh<.95)&(margin>.85)&(d['agree']>=1)&(d['depth']<30)&np.isin(lab,[0,1,2,3,4,9])&(~np.isin(lab,[0,1])|(relh>.20));X=X[m]
 if not len(X):continue
 R=np.asarray(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'));rgb=R[np.clip(((v+.5)/h*R.shape[0]).astype(int),0,R.shape[0]-1),np.clip(((u+.5)/w*R.shape[1]).astype(int),0,R.shape[1]-1)];P.append(X.astype('f4'));A.append(np.c_[relx[m],relh[m]].astype('f4'));I.append(np.full(len(X),i,'i2'));C.append(rgb[m])
 if i%20==0:print('source',i,len(X),flush=True)
P=np.concatenate(P);A=np.concatenate(A);I=np.concatenate(I);C=np.concatenate(C);train=I%4!=1;print('points',len(P),'fit',int(train.sum()),'reserve',int((~train).sum()),flush=True)
rows=[];selected=[];pitch=.12;steps=np.arange(np.floor(E[0,0]/4)*4,E[-1,0],4)
for lo in steps:
 hi=lo+4;z=.5*(lo+hi)
 if hi>-10 and lo<76:continue # pre-existing measured central seat
 m=(P[:,2]>=lo)&(P[:,2]<hi);t=m&train;r=m&~train
 if t.sum()<60 or r.sum()<20:continue
 X=A[t];Y=A[r];cc=I[t];cr=I[r];Z=P[t,2];Zm=P[r,2]
 grid=np.arange(-3.,3.001,pitch);scores=[]
 for k,xc in enumerate(grid):
  s=abs(X[:,0]-xc)<.13
  if s.sum()<30:continue
  # Vertical front supports 0.3m minimum, with independently repeated
  # source-camera evidence across longitudinal subcells.
  v=np.unique(np.c_[np.floor((X[s,1]-.08)/.10).astype('i4'),np.floor((Z[s]-lo)/1.0).astype('i4'),cc[s]],axis=0);uv,n=np.unique(v[:,:2],axis=0,return_counts=True);good=uv[n>=2]
  if not len(good):continue
  hs=np.unique(good[:,0]);zs=np.unique(good[:,1]);cams=np.unique(cc[s]);
  if len(hs)<3 or len(zs)<3 or len(cams)<4:continue
  # Front wall rather than edge of rear face: prefer locally dense vertical
  # support, no arbitrary eastward bias beyond minor prior.
  score=float(np.minimum(n[n>=2],5).sum()-.3*abs(xc));scores.append((score,xc,s,good,len(cams)))
 if not scores:continue
 _,xc,s,good,ncam=max(scores,key=lambda q:q[0]);camOffsets=np.array([np.median(X[s&(cc==c),0]) for c in np.unique(cc[s])]);fit=float(np.median(camOffsets));md=float(np.median(abs(camOffsets-fit)));height=float(np.clip(.08+.10*(np.percentile(good[:,0],85)+1),.28,.80))
 # Reserve sees same hypothesized vertical slab; require support in
 # independent camera and longitudinal/height bins. Evaluate against
 # original mapped border x=0 using same height band, not a selected
 # nearest-pixel source appearance measure.
 rr=(abs(Y[:,0]-fit)<.18)&(Y[:,1]>.08)&(Y[:,1]<height+.10);base=(abs(Y[:,0])<.18)&(Y[:,1]>.08)&(Y[:,1]<height+.10);rc=np.unique(cr[rr]);rv=np.unique(np.c_[np.floor((Y[rr,1]-.08)/.10).astype('i4'),np.floor((Zm[rr]-lo)/1.).astype('i4'),cr[rr]],axis=0);u,n=np.unique(rv[:,:2],axis=0,return_counts=True) if len(rv) else (np.empty((0,2),int),np.empty(0,int));h2=len(np.unique(u[n>=1,0]));z2=len(np.unique(u[n>=1,1]));perR=[];perB=[]
 for c in np.unique(cr):
  s0=cr==c;near=(abs(Y[:,0]-fit)<.45)&s0&(Y[:,1]<height+.1)
  if near.sum()<6:continue
  perR.append(float(np.median(abs(Y[near,0]-fit))));perB.append(float(np.median(abs(Y[near,0]))))
 # Height/lateral stability only if held-out cameras corroborate
 # more than twice as much as nominal mapped x and within plausible uncertainty.
 q={'rangeM':[float(lo),float(hi)],'stationM':float(z),'fitOffsetM':fit,'supportedHeightM':height,'fitCameraCount':ncam,'fitCameraMADm':md,'reserveCameraCount':len(rc),'reservePoints':int(rr.sum()),'priorBorderReservePoints':int(base.sum()),'reserveHeightBins':h2,'reserveLongitudinalBins':z2,'reserveCameraResidualM':float(np.median(perR)) if perR else None,'priorReferenceResidualM':float(np.median(perB)) if perB else None}
 q['qualified']=bool(len(rc)>=2 and h2>=3 and z2>=3 and rr.sum()>=30 and md<.12 and perR and np.median(perR)<.15 and (rr.sum()>=1.35*max(1,base.sum()) or abs(fit)<.15))
 rows.append(q);print(q,flush=True)
# Retain only >=3 adjacent qualified bins and no abrupt lateral step >.55m.
cur=[]
for q in rows:
 if q['qualified'] and (not cur or (q['rangeM'][0]==cur[-1]['rangeM'][1] and abs(q['fitOffsetM']-cur[-1]['fitOffsetM'])<.55)):
  cur.append(q);continue
 if len(cur)>=3:selected.append(cur)
 cur=[q] if q['qualified'] else []
if len(cur)>=3:selected.append(cur)
segments=[]
for seg in selected:
 zs=np.array([r['stationM'] for r in seg]);offs=np.array([r['fitOffsetM'] for r in seg]);height=np.array([r['supportedHeightM'] for r in seg]);segments.append({'rangeM':[seg[0]['rangeM'][0],seg[-1]['rangeM'][1]],'stationM':zs.tolist(),'frontXM':(border(zs)+gaussian_filter1d(offs,.65)).tolist(),'heightM':gaussian_filter1d(height,.65).tolist(),'sourceFrontOffsetM':offs.tolist(),'independentQualifiedBins':len(seg)})
rep={'trainingFitCameras':int(len(q0)-sum(i%4==1 for i in range(len(q0)))),'geometryReserveCameras':int(sum(i%4==1 for i in range(len(q0)))),'staticElevatedStereoSamples':len(P),'fitSamples':int(train.sum()),'reserveSamples':int((~train).sum()),'intervalsAudited':len(rows),'qualifiedIsolatedBins':int(sum(r['qualified'] for r in rows)),'continuousSegments':len(segments),'qualifiedContinuousLengthM':float(sum(s['rangeM'][1]-s['rangeM'][0] for s in segments)),'rows':rows,'limits':'Relaxed static-semantic geometry candidate (ground-like returns constrained above ground; >=1 stereo support). Independent camera/vertical and longitudinal corroboration; could be another low object and not necessarily stone; no rear width, actual material or precise visual boundaries established. Existing central measured seat excluded. Continuous intervals only, whole appearance reserve never read. Verify active mesh and images before selection.'};(o/'structure-1421-public.json').write_text(json.dumps(rep,indent=2));(o/'segments-1421-private.json').write_text(json.dumps(segments,indent=2));np.savez_compressed(o/'structure-1421-points-private.npz',positions=P,relative=A,camera=I,rgb=C)
im=Image.new('RGB',(1450,530),'#22272d');d=ImageDraw.Draw(im);d.text((15,12),'North/south route low structures: static depth observations; no actual render',fill='white');z0,z1=E[[0,-1],0]
def x(z):return 45+(z-z0)/(z1-z0)*1370
for z in range(-200,301,50):
 if z0<=z<=z1:d.line((x(z),35,x(z),500),fill='#46535e');d.text((x(z)-15,505),str(z)+'m',fill='white')
for i in np.arange(0,len(P),8):d.point((x(P[i,2]),230-A[i,0]*64),fill='#516d8d' if train[i] else '#aa9472')
for seg in segments:
 a=np.array(seg['stationM']);r=np.array(seg['sourceFrontOffsetM']);d.line([(x(z),230-o*64) for z,o in zip(a,r)],fill='#73e1aa',width=5)
d.rectangle((x(-10),38,x(76),500),outline='#a1a1a1',width=2);d.text((x(-10)+5,42),'existing central seat preserved',fill='white');d.line((45,230,1415,230),fill='#bbb');im.save(o/'structure-1421-private.jpg',quality=94);print({k:v for k,v in rep.items() if k!='rows'},flush=True)
