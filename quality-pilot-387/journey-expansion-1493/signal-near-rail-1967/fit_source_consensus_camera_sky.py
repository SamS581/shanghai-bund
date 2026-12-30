"""Source-only dusk directional appearance; no physical light calibration.
Frozen training rows, whole held rows, sky label erosion, and sky-scope confidence.
No held tuning. Output exact private source gate and coefficients only.
"""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion,gaussian_filter,map_coordinates
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
TRAIN=[i for i in range(62,95) if P[i]['role']=='train'];HOLD=[61,72,79,85,92,95,99];assert len(TRAIN)>=25 and all(P[i]['role']=='holdout' for i in HOLD)
AZ,EL=180,45 # 2 degree cells in world upper hemisphere
RULE=dict(trainingRows=TRAIN,untouchedWholeHeldRows=HOLD,grid=[AZ,EL],skyLabel=10,strictErosionLabelPx=6,subsample=6,minimumSamplesPerFrameBin=4,minimumFrameBinSupport=15,minimumSkyFractionPerFrameBin=.95,minimumTrainingSkyConsensus=.90,minimumElevationDeg=4,confidenceErosionBins=1,featherSigmaBins=.7,minimumGateWeightForHoldoutScope=.5,maxFalseSkyScopeFraction=.05,walkingSkyMaxElevationDeg=22,minimumWalkingSkyCoverage=.20,minimumHeldFramesMeetingCoverage=5,minimumRelativeColorErrorReduction=.20)
def basis(d):
 x,y,z=d.T;return np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x-y*y,z*z,x*(1-z)**2,y*(1-z)**2],-1)
def frame(i):
 q=P[i];base=f"{q['role']}/{q['id']}";lab=np.asarray(Image.open(io.BytesIO(Z.read(base+'-labels.png'))));h,w=lab.shape
 rgb=np.asarray(Image.open(io.BytesIO(Z.read(base+'-rgb.webp'))).convert('RGB').resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)/255
 y,x=np.mgrid[0:h:6,0:w:6];a=((x+.5)/w-.5)*2*np.pi;e=(.5-(y+.5)/h)*np.pi
 d=np.stack([-np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)],-1)@np.asarray(q['rotationCameraToWorld']).T@B.T
 d=d.reshape(-1,3);la=lab[y,x].ravel();strict=binary_erosion(lab==10,iterations=6)[y,x].ravel();col=rgb[y,x].reshape(-1,3)
 elev=np.arcsin(np.clip(d[:,2],-1,1));az=np.arctan2(d[:,1],d[:,0]);u=(az/(2*np.pi)+.5)*AZ;v=elev/(np.pi/2)*EL
 valid=(elev>0)&(la!=255);u=u[valid];v=v[valid];d=d[valid];la=la[valid];strict=strict[valid];col=col[valid];elev=elev[valid]
 return d,la,strict,col,elev,u,v
cnt=np.zeros((EL,AZ),int);good=np.zeros_like(cnt);X=[];Y=[];n=[]
for i in TRAIN:
 d,la,s,c,e,u,v=frame(i);k=np.minimum(v.astype(int),EL-1)*AZ+(u.astype(int)%AZ)
 tot=np.bincount(k,minlength=AZ*EL).reshape(EL,AZ);sky=np.bincount(k,weights=(la==10),minlength=AZ*EL).reshape(EL,AZ);ok=tot>=4
 cnt+=ok;good+=ok&(sky>=.95*tot)
 strict=s&(c.min(1)>.25)&(np.ptp(c,axis=1)<.45);X.append(basis(d[strict]));Y.append(c[strict]);n.append(int(strict.sum()))
 print('train',i,n[-1],flush=True)
X=np.concatenate(X);Y=np.concatenate(Y);flat=np.median(Y,0);coef=np.linalg.lstsq(X,Y,rcond=None)[0]
for _ in range(4):
 pred=np.clip(X@coef,0,1);w=1/np.maximum(np.mean(abs(pred-Y),axis=1),.018);coef=np.linalg.lstsq(X*np.sqrt(w[:,None]),Y*np.sqrt(w[:,None]),rcond=None)[0]
goodGate=(cnt>=15)&(good>=.9*cnt);goodGate[:2]=False
# Longitude wraps; no unobserved lower-elevation expansion.
pad=np.pad(goodGate,((0,0),(1,1)),mode='wrap');core=binary_erosion(pad,iterations=1)[:,1:-1];gate=gaussian_filter(core.astype(float),sigma=.7,mode=('constant','wrap'))*goodGate
def weights(u,v):
 q=np.pad(gate,((0,0),(1,1)),mode='wrap')
 return map_coordinates(q,[v-.5,u+.5],order=1,mode='nearest')
F=dict(rule=RULE,trainingFrames=len(TRAIN),trainingSkySamples=len(Y),trainingCounts=n,coefficients=coef.tolist(),flatMedian=flat.tolist(),supportFrames=cnt.tolist(),skyAgreementFrames=good.tolist(),gate=gate.tolist(),limits='Source sky appearance only, camera-only use conditional on actual test. Not physical irradiance, weather, exact atmosphere or reflection calibration.')
Path('CP1367-camera-sky-training-frozen-private.json').write_text(json.dumps(F,indent=2));held=[]
for i in HOLD:
 d,la,s,c,e,u,v=frame(i);weight=weights(u,v);selected=weight>=.5;walk=e<=np.deg2rad(22);validSky=s&(c.min(1)>.25)&(np.ptp(c,axis=1)<.45)
 scopeFalse=float(np.sum(selected&(la!=10))/max(1,selected.sum()));coverage=float(np.sum(selected&walk&validSky)/max(1,np.sum(walk&validSky)))
 elig=selected&validSky&walk;pred=np.clip(basis(d[elig])@coef,0,1);old=float(np.mean(abs(c[elig]-flat))) if elig.any() else None;new=float(np.mean(abs(c[elig]-pred))) if elig.any() else None
 r=dict(row=i,selectedPixels=int(selected.sum()),nonSkySelected=int(np.sum(selected&(la!=10))),falseScope=scopeFalse,walkingSkyCoverage=coverage,walkingSamples=int(elig.sum()),flatMAE=old,fitMAE=new,errorReduction=1-new/old if old and new is not None else None)
 held.append(r);print('held',r,flush=True)
qual=[r for r in held if r['walkingSkyCoverage']>=.2];out=dict(held=held,trainingGateBins=int(np.sum(gate>=.5)),validDirectionBins=int(goodGate.sum()),qualifyingWalkingHeld=len(qual),passSource=bool(all(r['falseScope']<=.05 for r in held) and len(qual)>=5 and all(r['errorReduction'] is not None and r['errorReduction']>=.2 for r in qual)))
Path('CP1367-camera-sky-held-audit-private.json').write_text(json.dumps(out,indent=2));print('source gate',out['passSource'],flush=True)
