"""Independent native source stone/vegetation boundary ridge test.
Sparse masonry stereo failed to support continuous corrections (1457);
use actual high-resolution color transition + conservative semantic
labels on each TRAIN camera, projected metric candidate top edge grid.
Not exact stone wall geometry, no whole-photo appearance holdout fit.
Require coherent multi-camera fit and geometry-reserve support, preserve
previous central seat and all unsupported intervals.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');o=p/'route-stone-border-1457/edge-1458';o.mkdir(parents=True,exist_ok=True);M=json.load(open('release382/Full-scene/scene-manifest.json'));G=M['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);B=M['westBorder']['nodes'];bz=np.array([q['zM']for q in B]);bo=np.array([q['smoothOffsetM']for q in B]);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);cv2.setNumThreads(1)
z=np.arange(max(E[0,0],bz.min())+6,min(E[-1,0],bz.max())-6,1.25);x=np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo);xx,hh=np.meshgrid(np.arange(-1.4,1.41,.20),np.arange(.12,1.03,.10));O=np.stack([xx.ravel(),hh.ravel()],1);N=len(z);K=len(O);protected=(z>-11)&(z<77)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
X=x[:,None]+O[None,:,0];Z=np.broadcast_to(z[:,None],X.shape);Y=gy(X,Z)+O[None,:,1];P=np.stack([X,Y,Z],-1)
def proj(ray,w,h):
 n=np.linalg.norm(ray,axis=-1);return ((np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi)%1)*w-.5).astype('f4'),((.5-np.arcsin(np.clip(ray[...,1]/np.maximum(n,1e-7),-1,1))/np.pi)*h-.5).astype('f4')
def sam(im,ray,interp=cv2.INTER_LINEAR):
 a,b=proj(ray,im.shape[1],im.shape[0]);return cv2.remap(im,a,b,interp,borderMode=cv2.BORDER_WRAP)
S=np.zeros((2,N,K),'f4');W=np.zeros_like(S);hits=np.zeros((2,N,K),'i2');eligible=np.zeros_like(hits)
for i,q in enumerate(Q):
 C=np.asarray(q['cameraLocalM']);R=np.asarray(q['rotationCameraToWorld']);idx=np.flatnonzero((abs(z-C[2])<20)&(C[0]-x>1.5)&~protected)
 if not len(idx):continue
 delta=P[idx]-C;dist=np.linalg.norm(delta,axis=-1);ray=delta@R;sid=q['id'];lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));dy=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),'u1'));im=cv2.imread(str(Path('native-route-train')/(sid+'.jpg')));Y0=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);m0=sam(dy,ray,cv2.INTER_NEAREST);A=[];L=[]
 for h in (-.13,-.075,.075,.13,.21):
  rr=(delta+np.array([0,h,0]))@R;A.append(sam(Y0,rr).astype('f4')/255);L.append(sam(lab,rr,cv2.INTER_NEAREST))
 below=.5*(A[0]+A[1]);above=.5*(A[2]+A[3]);belowOK=np.isin(L[0],[0,1,3,4])&np.isin(L[1],[0,1,3,4,8]);aboveOK=np.isin(L[3],[8,9])&np.isin(L[4],[8,9]);ok=(dist>3)&(dist<21)&(m0==0)&(delta[...,0]<-1.2)&(Y[idx]-gy(X[idx],Z[idx])>.17)
 # Native bright stone below and dark foliage above; reject edges if
 # labels disagree. Relative contrast reduces source exposure leverage.
 contrast=np.clip((below-above)/.16,0,1);relative=np.clip((below-above)/np.maximum(below+above,.07)*2.,0,1);score=(.65*contrast+.35*relative)*belowOK*aboveOK;w=ok*np.clip(-delta[...,0]/np.maximum(dist,1e-7),.15,1.)/(dist+3)**.55;role=int(i%4==1);S[role,idx]+=w*score;W[role,idx]+=w;eligible[role,idx]+=ok;hits[role,idx]+=ok&(score>.36)
 if i%24==0:print('1458',i,flush=True)
score=S/np.maximum(W,1e-8);fit=score[0];res=score[1];best=np.argmax(fit-.05*abs(O[:,0])[None,:]-.12*(hits[0]<3)-.1*(eligible[0]<4),axis=1);ridx=np.arange(N);F=O[best];T=fit[ridx,best];R=res[ridx,best];FH=hits[0,ridx,best];RH=hits[1,ridx,best];RC=eligible[1,ridx,best];support=(FH>=3)&(T>.28)&(RH>=2)&(R>.22)&(RC>=2)&~protected
# Contiguous profile, reject isolated winning points; local neighboring
# x/height must agree within practical limits, no extrapolating from one edge.
rows=[];accepted=np.zeros(N,bool)
for a in np.arange(np.floor(z[0]/8)*8,z[-1],8):
 b=(z>=a)&(z<a+8);s=b&support;f=b&(FH>=3)&(T>.28)&~protected
 if not f.any():continue
 q={'rangeM':[float(a),float(a+8)],'fitSupportedStationCount':int(f.sum()),'independentSupportedStationCount':int(s.sum()),'fitMedianScore':float(np.median(T[f])),'reserveMedianScore':float(np.median(R[s])) if s.any()else None,'qualified':False}
 if s.sum()>=3:
  med=np.median(F[s],axis=0);err=np.median(abs(F[s]-med),axis=0);span=float(np.ptp(z[s]));q.update({'medianOffsetM':float(med[0]),'medianTopHeightM':float(med[1]),'medianOffsetHeightDispersionM':err.tolist(),'independentSupportedSpanM':span,'medianIndependentBrightBoundarySupport':float(np.median(RH[s]))})
  q['qualified']=bool(s.sum()/f.sum()>=.55 and span>=3.5 and err[0]<.24 and err[1]<.16)
  if q['qualified']:accepted|=s
 rows.append(q)
rep={'fitSourceCameras':sum(i%4!=1 for i in range(len(Q))),'geometryReserveCameras':sum(i%4==1 for i in range(len(Q))),'testedStationCount':N,'candidateGridCount':K,'independentlySupportedStations':int(support.sum()),'qualifiedStationCount':int(accepted.sum()),'qualifiedIntervals':sum(q['qualified']for q in rows),'qualifiedApproxLengthM':float(accepted.sum()*1.25),'rows':rows,'limits':'Actual native projected brightness/semantic boundary, not direct triangulated stone geometry. Independent TRAIN-role geometry source reserve, central seat protected. Some border boundaries may be hedge/curb rather than coping; source overlay and active mesh check needed before modeling.'};(o/'native-edge-1458-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(o/'native-edge-1458-private.npz',z=z,baselineX=x,offsetHeight=F,fitScore=T,reserveScore=R,fitHits=FH,reserveHits=RH,accepted=accepted,points=P[ridx,best])
# Geometry overlays on actual source TRAIN-role camera reserve selected
# before appearance rendering. No identifiable source visitor crop exported.
im=Image.new('RGB',(1480,520),'#222');g=ImageDraw.Draw(im);g.text((8,6),'Native stone/vegetation boundary support: metric candidates, geometry camera reserves',fill='white')
def Xpix(z0):return 40+(z0-z[0])/(z[-1]-z[0])*1400
for a in range(-200,301,50):
 if z[0]<=a<=z[-1]:g.line((Xpix(a),45,Xpix(a),490),fill='#484d54');g.text((Xpix(a)-12,494),str(a)+'m',fill='white')
for i in range(N-1):
 x0,x1=Xpix(z[i]),Xpix(z[i+1]);color='#57d58f'if accepted[i]else '#8b949f'if support[i]else '#40444b';g.line((x0,140-F[i,0]*55,x1,140-F[i+1,0]*55),fill=color,width=2);g.line((x0,360-F[i,1]*130,x1,360-F[i+1,1]*130),fill=color,width=2)
 for yy,a in [(430,FH[i]),(480,RH[i])]:g.line((x0,yy,x0,yy-min(a,10)*3),fill=color)
for y,k in [(140,'lateral offset'),(360,'top boundary above pavement')]:g.line((40,y,1440,y),fill='#6f747b');g.text((40,y-17),k,fill='white')
im.save(o/'native-edge-1458-private.jpg',quality=92);print({k:v for k,v in rep.items()if k!='rows'},flush=True)
