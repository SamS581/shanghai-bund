"""Rectify the open-licensed 2019 daytime Bund paving at approximate walking
eye height. Recover plane orientation from actual stone-line vanishing
directions and documented 24mm full-frame focal length. Metric scale is
estimated from assumed camera height, not asserted measurement. No people
or full photo backdrop embedded."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
cv2.setNumThreads(1);p=Path('quality-pilot-387/commons-day-568')
def fit_and_rectify(name,out,ref0):
 I=np.array(Image.open(p/(name+'.jpg')).convert('RGB'));H,W=I.shape[:2];scale=1400/W;w=1400;h=H*scale;c=np.array([w/2,h/2]);f=24/36*w
 G=cv2.cvtColor(cv2.resize(I,(2800,int(round(h*2)))),cv2.COLOR_RGB2GRAY);y0=int(h*2*.78)
 ls=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(G[y0:])[0].reshape(-1,4);ls[:,[1,3]]+=y0;ls/=2
 D=ls[:,2:]-ls[:,:2];length=np.linalg.norm(D,axis=1);ang=(np.arctan2(D[:,1],D[:,0])+np.pi/2)%np.pi-np.pi/2
 l=ls[length>32];a=ang[length>32];ln=np.cross(np.c_[l[:,:2],np.ones(len(l))],np.c_[l[:,2:],np.ones(len(l))]);ln/=np.linalg.norm(ln[:,:2],axis=1)[:,None]
 s=(abs(a)>.22)&(abs(ln@np.r_[ref0,1])<35)
 X=ln[s];v1=np.linalg.lstsq(X[:,:2],-X[:,2],rcond=None)[0]
 for j in range(3):
  res=abs(X@np.r_[v1,1]);X=X[res<max(3.5,np.quantile(res,.8))];v1=np.linalg.lstsq(X[:,:2],-X[:,2],rcond=None)[0]
 # Nearly transverse photo lines agree with the orthogonal lateral VP.
 # Estimate y of that far VP rather than treating the tilting horizon as level.
 def lateral(y):
  return np.array([c[0]+(-f*f-(v1[1]-c[1])*(y-c[1]))/(v1[0]-c[0]),y])
 v2=lateral(v1[1]);use=(abs(a)<.15)&(abs(ln@np.r_[v2,1])<95);Y=ln[use]
 sol=least_squares(lambda x:Y@np.r_[lateral(x[0]),1]/max(abs(v2[0]-c[0]),1),[v1[1]],loss='soft_l1',f_scale=.002,max_nfev=100);v2=lateral(sol.x[0])
 F=np.r_[(v1-c)/f,1];F/=np.linalg.norm(F);R=np.r_[(v2-c)/f,1];R/=np.linalg.norm(R)
 N=np.cross(F,R);N/=np.linalg.norm(N);N*=np.sign(N[1])
 C=1.60*N
 # Orthographic 1cm grid, u transverse, v along the promenade.
 u0,u1,v0,v1m=-6.,6.,2.,13.;pix=.01
 u=np.arange(u0,u1,pix);v=np.arange(v0,v1m,pix);U,V=np.meshgrid(u,v);P=C+U[...,None]*R+V[...,None]*F
 uv=(P[...,:2]/P[...,2:3]*f+c)/scale
 G=cv2.remap(I,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 # Conservative image-space mask of unobstructed lower foreground.
 q=uv*scale;mask=(P[...,2]>0)&(q[...,0]>25)&(q[...,0]<1375)&(q[...,1]>790)&(q[...,1]<h-6)&~((q[...,0]>1150)&(q[...,1]<825))
 rgba=np.dstack([G,(mask*255).astype('u1')]);Image.fromarray(rgba).save(p/(out+'-orthophoto.png'))
 r={'image':name,'photoSize':[W,H],'documentedFocalLengthMm':24,'assumedHeightM':1.6,'longitudinalVPpxAt1400':v1.tolist(),'lateralVPpxAt1400':v2.tolist(),'longitudinalSupportingSegments':len(X),'transverseSupportingSegments':len(Y),'medianLongLineResidualPx':float(np.median(abs(X@np.r_[v1,1]))),'medianTransverseLineResidualPx':float(np.median(abs(Y@np.r_[v2,1]))),'orthogonalityDot':float(F@R),'planeNormal':N.tolist(),'right':R.tolist(),'forward':F.tolist(),'boundsUV':[u0,v0,u1,v1m],'texelM':pix,'corroboratedAreaEstimateM2':float(mask.sum()*pix*pix),'limits':'Actual 2019 CC0 paving in overcast light. Height and metric scale inferred; rectified sample is not a current geographic ground truth atlas.'};(p/(out+'-report.json')).write_text(json.dumps(r,indent=2));print(r,flush=True)
fit_and_rectify('walkway-2019-1','sample1',[495,650])
fit_and_rectify('walkway-2019-2','sample2',[495,650])
