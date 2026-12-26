"""Fit joint metric lateral/elevation rail-cap corrections from native
panorama line evidence. TRAIN-role sources only, predeclared full-camera
geometry split. No whole-photo appearance reserves used. Compare against
historical exported rail crest; verify active mesh before applying.
Conservative interval selection is geometry evidence, never a render claim.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');o=p/'route-rail-profile-1418';o.mkdir(exist_ok=True)
B=np.asarray(json.load(open(p/'rail-crest-current-549-private.json')));z=np.arange(B[:,0].min()+.1,B[:,0].max()-.1,.40);x=np.interp(z,B[:,0],B[:,1]);y=np.interp(z,B[:,0],B[:,2])-.035
Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);train=[q for i,q in enumerate(Q) if i%4!=1];reserve=[q for i,q in enumerate(Q) if i%4==1]
xx,yy=np.meshgrid(np.arange(-.6,.601,.10),np.arange(-.4,.401,.08));O=np.column_stack([xx.ravel(),yy.ravel()]);N=len(z);K=len(O);zero=np.argmin(np.linalg.norm(O,axis=1));P=np.stack([x,y,z],axis=1)[:,None,:]+np.c_[O,np.zeros(K)][None,:,:]
def uv(X,shape):
 h,w=shape;n=np.linalg.norm(X,axis=-1);return (np.arctan2(X[...,0],-X[...,2])/(2*np.pi)%1)*w-.5,(.5-np.arcsin(np.clip(X[...,1]/n,-1,1))/np.pi)*h-.5
def sample(I,u,v):
 h,w=I.shape;ix=np.floor(u).astype(int);iy=np.clip(np.floor(v).astype(int),0,h-1);a=u-ix;b=np.clip(v-iy,0,1);j=np.minimum(iy+1,h-1)
 return ((1-b)*((1-a)*I[iy,ix%w]+a*I[iy,(ix+1)%w])+b*((1-a)*I[j,ix%w]+a*I[j,(ix+1)%w]))/255.
def evidence(cams,tag):
 S=np.zeros((N,K),'f4');W=np.zeros_like(S);votes=np.zeros((N,K),'i2');cnt=np.zeros_like(votes)
 for ii,q in enumerate(cams):
  C=np.array(q['cameraLocalM']);R=np.asarray(q['rotationCameraToWorld']);idx=np.flatnonzero((abs(z-C[2])<19)&(x-C[0]>1.6)); 
  if not len(idx):continue
  f=Path('native-route-train')/(q['id']+'.jpg');I=np.asarray(Image.open(f).convert('L'));assert I.shape==(3840,7680),I.shape
  L=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));loc=P[idx]-C;dist=np.linalg.norm(loc,axis=-1);r=loc@R;u,v=uv(r,I.shape);lu,lv=uv(r,L.shape);lab=L[np.clip(np.rint(lv).astype(int),0,L.shape[0]-1),np.rint(lu).astype(int)%L.shape[1]]
  good=(dist>2.5)&(dist<19)&(~np.isin(lab,[5,6,7,10,11,12,13,14,15,16,17,18,255]))
  a=sample(I,u,v);offsets=[]
  for dy in [-.13,-.065,.065,.13,.24]:
   rr=(loc+np.array([0,dy,0.]))@R;uu,vv=uv(rr,I.shape);offsets.append(sample(I,uu,vv))
  below=np.maximum(offsets[0],offsets[1]);above=np.maximum.reduce(offsets[2:]);b=np.minimum(above,below);contrast=np.clip((above-a)/.15,0,1);ridge=np.clip((b-a)/.12,0,1)
  # Thin dark rail ridge rather than arbitrary edge. Two-sided evidence
  # remains useful but not mandatory when behind rail posts or wires.
  score=(.65*contrast+.35*ridge)*np.clip((.70-a)/.48,0,1)
  weight=good*(np.clip(loc[...,0]/dist,.1,1.)**.75)/(dist+3)**.65
  S[idx]+=score*weight;W[idx]+=weight;cnt[idx]+=good;votes[idx]+=good&(score>.42)
  if ii%18==0:print(tag,ii,len(cams),flush=True)
 return S/np.maximum(W,1e-8),cnt,votes
T,TC,TV=evidence(train,'fit');R,RC,RV=evidence(reserve,'reserve')
M=json.load(open('release382/Full-scene/scene-manifest.json'))['railDetail'];direct=[M['rangeZ']]+[q['rangeZ'] for q in M['segments']]+[[91.23,98.75]]
locked=np.zeros(N,bool)
for lo,hi in direct:locked|=(z>=lo-.65)&(z<=hi+.65)
lamps=-np.array([q['lightPosition'][1] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']]);locked|=np.min(abs(z[:,None]-lamps),axis=1)<.8
# Small strong regularity prior. Preserve prior wherever fewer than 4
# fit cameras/3 strong votes. Dynamic path in both metric axes.
mag=np.linalg.norm(O,axis=1);cost=-T+.08*mag[None,:]+.14*(TV<3)+.15*(TC<4);cost[locked,:]+=20*(mag[None,:]>.01);cost[TC.max(1)<4,:]+=20*(mag[None,:]>.01)
delta=np.abs(O[:,None,:]-O[None,:,:]);trans=.23*delta[:,:,0]+.32*delta[:,:,1]+4*((delta[:,:,0]>.201)|(delta[:,:,1]>.161))
dp=cost[0].copy();prev=np.zeros((N,K),'i2')
for i in range(1,N):
 a=dp[:,None]+trans;prev[i]=np.argmin(a,axis=0);dp=cost[i]+a.min(0)
j=np.zeros(N,'i4');j[-1]=dp.argmin()
for i in range(N-1,0,-1):j[i-1]=prev[i,j[i]]
smooth=gaussian_filter1d(O[j],1.0,axis=0);smooth[locked]=0;fit=np.argmin(np.linalg.norm(smooth[:,None,:]-O[None,:,:],axis=2),axis=1);ix=np.arange(N);fitGain=T[ix,fit]-T[ix,zero];testGain=R[ix,fit]-R[ix,zero]
candidate=(np.linalg.norm(smooth,axis=1)>=.08)&(TC[ix,fit]>=4)&(TV[ix,fit]>=3)&(fitGain>.055)&~locked
valid=candidate&(RC[ix,fit]>=2)&(RC[ix,zero]>=2)
# Fixed 8m independent interval gate; no whole-image appearance used.
tiles=[];accepted=np.zeros(N,bool);starts=np.arange(np.floor(z.min()/8)*8,z.max(),8)
for st in starts:
 a=(z>=st)&(z<st+8);s=a&candidate;v=a&valid
 if not s.any():continue
 q={'rangeM':[float(st),float(st+8)],'candidateStations':int(s.sum()),'reserveStations':int(v.sum()),'fitMeanGain':float(fitGain[s].mean()),'reserveMeanGain':float(testGain[v].mean()) if v.any() else None,'reserveMedianGain':float(np.median(testGain[v])) if v.any() else None,'reserveFractionImproved':float((testGain[v]>0).mean()) if v.any() else None}
 q['qualified']=bool(v.sum()>=6 and v.sum()>=.4*s.sum() and q['reserveMeanGain']>.045 and q['reserveMedianGain']>.025 and q['reserveFractionImproved']>=.67)
 if q['qualified']:accepted|=s
 tiles.append(q)
 print(q,flush=True)
np.savez_compressed(o/'joint-offsets-1418-private.npz',z=z,baselineX=x,baselineY=y,offsetXY=smooth,candidate=candidate,qualified=accepted,fitIndex=fit,fitScore=T,reserveScore=R,fitCount=TC,reserveCount=RC,fitVotes=TV,reserveVotes=RV,gridXY=O)
v=accepted&valid
rep={'nativeFitCameras':len(train),'nativeGeometryReserveCameras':len(reserve),'stationSpacingM':.4,'testedStationCount':N,'offsetGridCount':K,'protectedStationCount':int(locked.sum()),'candidateStations':int(candidate.sum()),'reserveCandidateStations':int(valid.sum()),'qualifiedStations':int(accepted.sum()),'qualifiedLengthM':float(accepted.sum()*.4),'qualifiedIntervals':sum(q['qualified'] for q in tiles),'qualifiedReserveStations':int(v.sum()),'qualifiedFitMeanGain':float(fitGain[accepted].mean()) if accepted.any() else None,'qualifiedReserveMeanBefore':float(R[ix[v],zero].mean()) if v.any() else None,'qualifiedReserveMeanAfter':float(R[ix[v],fit[v]].mean()) if v.any() else None,'qualifiedMedianAbsXCorrectionM':float(np.median(abs(smooth[accepted,0]))) if accepted.any() else None,'qualifiedMedianAbsYCorrectionM':float(np.median(abs(smooth[accepted,1]))) if accepted.any() else None,'rows':tiles,'limits':'Native line evidence only, compared to historical export, not exact active rail or triangulated mesh. No whole appearance holdout used. Must verify active baseline and physically constrained geometry, actual appearance reserve and translated walking views before selecting.'}
(o/'joint-offsets-1418-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='rows'},flush=True)
# Plot native source line support, not a render. No identifiable photos.
im=Image.new('RGB',(1400,540),'#20252b');d=ImageDraw.Draw(im);d.text((15,10),'Native rail evidence: horizontal/vertical offsets and independent geometry-reserve score',fill='white')
def X(a):return 45+(a-z[0])/(z[-1]-z[0])*1310
for a in np.arange(-200,301,50):
 if z[0]<=a<=z[-1]:d.line((X(a),42,X(a),510),fill='#46515d');d.text((X(a)-13,515),str(a)+'m',fill='white')
for i in range(N-1):
 x0,x1=X(z[i]),X(z[i+1]);col='#74dca2' if accepted[i] else '#79838d' if candidate[i] else '#404a54'
 for j,center in [(0,130),(1,285)]:d.line((x0,center-smooth[i,j]*110,x1,center-smooth[i+1,j]*110),fill=col,width=2)
 if valid[i]:d.line((x0,440,x0,440-testGain[i]*110),fill='#74dca2' if accepted[i] else '#c28a6c')
for h,label in [(130,'lateral correction'),(285,'height correction'),(440,'reserve line improvement')]:d.line((45,h,1355,h),fill='#b2b9bd');d.text((48,h-18),label,fill='white')
im.save(o/'joint-offsets-1418-private.jpg',quality=94)
