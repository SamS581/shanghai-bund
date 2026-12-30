"""Additional stricter source gate, never refit sky coefficients or weaken held tests.
Any cross-supported measured geometry direction is excluded. Semantic unanimity
means every valid training frame bin meets the original >=95% sky criterion.
"""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion,gaussian_filter,map_coordinates
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
F=json.load(open('CP1367-camera-sky-training-frozen-private.json'));Q=F['rule'];AZ,EL=Q['grid'];coef=np.array(F['coefficients']);flat=np.array(F['flatMedian']);cnt=np.array(F['supportFrames']);good=np.array(F['skyAgreementFrames']);original=np.array(F['gate'])
def ray(x,y,w,h,q):
 a=((x+.5)/w-.5)*2*np.pi;e=(.5-(y+.5)/h)*np.pi
 return np.stack([-np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)],-1)@np.asarray(q['rotationCameraToWorld']).T@B.T
def angles(d):
 e=np.arcsin(np.clip(d[:,2],-1,1));a=np.arctan2(d[:,1],d[:,0]);return e,(a/(2*np.pi)+.5)*AZ,e/(np.pi/2)*EL
support=np.zeros((EL,AZ),int);counts=[]
for i in Q['trainingRows']:
 q=P[i];D=np.load(io.BytesIO(Z.read('depth/'+q['id']+'.npz')));h,w=D['shape'];idx=D['index'];v=(D['agree']>=2)&np.isfinite(D['depth'])&(D['depth']>0);idx=idx[v];d=ray(idx%w,idx//w,w,h,q);e,x,y=angles(d);valid=e>0;x=x[valid];y=y[valid];k=np.minimum(y.astype(int),EL-1)*AZ+x.astype(int)%AZ
 np.add.at(support.ravel(),k,1);counts.append(int(len(k)))
safe=(cnt>=15)&(cnt==good)&(support==0);safe[:2]=False
pad=np.pad(safe,((0,0),(1,1)),mode='wrap');core=binary_erosion(pad,iterations=1)[:,1:-1]
gate=np.minimum(original,gaussian_filter(core.astype(float),sigma=.7,mode=('constant','wrap'))*safe)
PVT=dict(rule=dict(unanimousTrainFrameBins=True,minValidTrainFrames=15,crossSupportedDepthAgreeMinimum=2,rejectAnySupportedDepthBin=True,minimumElevationDeg=4,insideOnlyFeather=True,unchangedPolynomial=True,unchangedOriginalHeldGates=True),skyFit=F['coefficients'],flatMedian=F['flatMedian'],trainingFrames=F['trainingFrames'],trainingSkySamples=F['trainingSkySamples'],sourceDepthSamples=sum(counts),depthCounts=support.tolist(),gate=gate.tolist(),safeBins=int(safe.sum()),selectedBins=int((gate>=.5).sum()),nonzeroDepthInSelectedBins=int(support[gate>=.5].sum()),limits='Conservative source semantic and measured-depth directional mask, not physical HDR, clouds, or current weather.')
Path('CP1367-camera-sky-unanimous-depth-frozen-private.json').write_text(json.dumps(PVT,indent=2))
def basis(d):
 x,y,z=d.T;return np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x-y*y,z*z,x*(1-z)**2,y*(1-z)**2],-1)
held=[];gp=np.pad(gate,((0,0),(1,1)),mode='wrap')
for i in Q['untouchedWholeHeldRows']:
 q=P[i];base=f"{q['role']}/{q['id']}";lab=np.asarray(Image.open(io.BytesIO(Z.read(base+'-labels.png'))));h,w=lab.shape;rgb=np.asarray(Image.open(io.BytesIO(Z.read(base+'-rgb.webp'))).convert('RGB').resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)/255
 yy,xx=np.mgrid[:h:6,:w:6];d=ray(xx,yy,w,h,q).reshape(-1,3);e,x,y=angles(d);la=lab[yy,xx].ravel();v=(e>0)&(la!=255);e,x,y,d,la=e[v],x[v],y[v],d[v],la[v];s=binary_erosion(lab==10,iterations=6)[yy,xx].ravel()[v];c=rgb[yy,xx].reshape(-1,3)[v]
 weight=map_coordinates(gp,[y-.5,x+.5],order=1,mode='nearest');selected=weight>=.5;walk=e<=np.deg2rad(22);validSky=s&(c.min(1)>.25)&(np.ptp(c,axis=1)<.45);elig=selected&walk&validSky
 a=float(np.mean(abs(c[elig]-flat))) if elig.any() else None;b=float(np.mean(abs(c[elig]-np.clip(basis(d[elig])@coef,0,1)))) if elig.any() else None
 r=dict(row=i,selectedPixels=int(selected.sum()),nonSkySelected=int(np.sum(selected&(la!=10))),falseScope=float(np.sum(selected&(la!=10))/max(1,selected.sum())),walkingSkyCoverage=float(elig.sum()/max(1,np.sum(walk&validSky))),walkingSamples=int(elig.sum()),flatMAE=a,fitMAE=b,errorReduction=1-b/a if a and b is not None else None);held.append(r);print(r,flush=True)
qual=[r for r in held if r['walkingSkyCoverage']>=.2];out=dict(held=held,sourceDepthSamples=sum(counts),selectedBins=PVT['selectedBins'],nonzeroDepthInSelectedBins=PVT['nonzeroDepthInSelectedBins'],qualifyingWalkingHeld=len(qual),passSource=bool(PVT['nonzeroDepthInSelectedBins']==0 and all(r['falseScope']<=.05 for r in held) and len(qual)>=5 and all(r['errorReduction'] is not None and r['errorReduction']>=.2 for r in qual)));Path('CP1367-camera-sky-unanimous-depth-held-private.json').write_text(json.dumps(out,indent=2));print('final strict source gate',out['passSource'],flush=True)
