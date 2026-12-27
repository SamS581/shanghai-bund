"""Fit a real green rectangular curtainwall building as a common oriented
vertical prism using multiple calibrated training silhouettes and stereo
horizontal-surface evidence. No new whole-photo reserves read.
"""
import cv2,numpy as np,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,W,H,load
cv2.setNumThreads(4)
d=np.load(O/'east-direct-landmark53-private.npz');rep=json.load(open(O/'east-direct-landmark-planes-public.json'));off=0
for q in rep['landmarks']:
 if not q['selectedForTrial']:continue
 n=q['vertices'];p=d['position'][off:off+n];off+=n
 if q['landmark']=='bright-green':P=p
center=np.median(P,axis=0);center[1]=90
initial=center[[0,2]]+15*A[2][[0,2]]
rows=[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88];measure=[]
def proj(i,v):
 q=(v-C[i])@A.T;return q[:2]/q[2]*F+[cx-.5,cy-.5]
for i in rows:
 im,_=load(i);hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
 xy=proj(i,center);top=proj(i,[center[0],145,center[2]])[1];bot=proj(i,[center[0],40,center[2]])[1]
 a,b=max(0,int(xy[0]-40)),min(W,int(xy[0]+40));u,v=max(0,int(top)),min(H,int(bot))
 mask=(hsv[:,:,0]>=25)&(hsv[:,:,0]<=70)&(hsv[:,:,1]>=33)&(hsv[:,:,2]>=95)
 crop=mask[u:v,a:b].astype(np.uint8);crop=cv2.morphologyEx(crop,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 edges=[]
 for y in range(crop.shape[0]):
  xs=np.flatnonzero(crop[y])
  if len(xs)<14:continue
  runs=np.split(xs,np.where(np.diff(xs)>2)[0]+1);runs=[r for r in runs if len(r)>=15 and abs((r.mean()+a)-xy[0])<17]
  if not runs:continue
  rr=max(runs,key=len)
  if 22<=rr[-1]-rr[0]<=58:edges.append((rr[0]+a,rr[-1]+a))
 if len(edges)<12:continue
 left,right=np.median(edges,axis=0);u2=max(0,int(proj(i,[center[0],230,center[2]])[1]));v2=min(H,int(proj(i,[center[0],0,center[2]])[1]));cc=mask[u2:v2,max(0,int(left+4)):min(W,int(right-4))]
 yy=np.flatnonzero(cc.mean(1)>.46)
 if len(yy)<10:continue
 measure.append({'row':i,'left':float(left-.6),'right':float(right+.6),'verticalTop':int(yy[0]+u2),'verticalBottom':int(yy[-1]+u2),'scanlineCount':len(edges)})
 print(i,round(left,1),round(right,1),int(yy[0]+u2),int(yy[-1]+u2),flush=True)
train=[q for q in measure if q['row']not in [50,71,83]];test=[q for q in measure if q['row']in [50,71,83]];assert len(train)>=8 and len(test)>=2
R=A[0][[0,2]];FWD=A[2][[0,2]];basis=np.stack([R,FWD])
def axes(p):
 th=p[4];return np.array([[np.cos(th),np.sin(th)],[-np.sin(th),np.cos(th)]])@basis
def corners(p):
 return np.array([[-p[2],-p[3]],[p[2],-p[3]],[p[2],p[3]],[-p[2],p[3]]])@axes(p)+p[:2]
def pred(p,i):
 x=corners(p);w=np.c_[x[:,0],np.full(4,90),x[:,1]];q=(w-C[i])@A.T;u=q[:,0]/q[:,2]*F+cx-.5;return np.array([u.min(),u.max()])
def e(p,a):return np.array([pred(p,q['row'])-[q['left'],q['right']]for q in a]).ravel()
# Multi-view corroborated depths near the actual green observed silhouette, sampled
# equally between two source anchor positions.
pts=[]
for i,(x0,y0,x1,y1) in [(53,(668,385,718,530)),(77,(587,391,635,529))]:
 q=np.load(O/f'east-native-surface{i}-private.npz');uv=q['uv'];x=uv[:,0]*W;y=(1-uv[:,1])*H
 m=q['supported']&(x>=x0)&(x<x1)&(y>=y0)&(y<y1)
 p=q['position'][m][:,[0,2]]
 # robust spatial subsample to keep silhouette constraints dominant
 pts.append(p[np.linspace(0,len(p)-1,min(180,len(p)),dtype=int)])
points=np.concatenate(pts)
def residual(p):
 x=(points-p[:2])@axes(p).T;d=np.abs(x)-p[2:4];outside=np.linalg.norm(np.maximum(d,0),axis=1);inside=np.minimum(np.maximum(d[:,0],d[:,1]),0);signed=outside+inside
 return np.r_[e(p,train),signed/18.,(p[2]-24)/12.,(p[3]-23)/16.]
start=np.r_[initial,24.,23.,0.];lo=np.r_[initial-95,12,9,-.95];hi=np.r_[initial+95,45,48,.95]
fits=[]
for a in [-.65,-.3,0,.3,.65]:
 p=start.copy();p[-1]=a
 r=least_squares(residual,p,bounds=(lo,hi),loss='soft_l1',f_scale=2.0,max_nfev=300);fits.append(r)
p=min(fits,key=lambda q:q.cost).x
ys=[]
for q in train:
 i=q['row'];cr=corners(p);w=np.c_[cr[:,0],np.full(4,90),cr[:,1]];z=np.min((w-C[i])@A.T,axis=0)[2]
 ys.append([C[i,1]+(cy-q['verticalTop']-.5)*z/F,C[i,1]+(cy-q['verticalBottom']-.5)*z/F])
top,bottom=np.median(ys,axis=0)
rep={'fitRows':[q['row']for q in train],'validationRows':[q['row']for q in test],'worldCenterXZ':p[:2].tolist(),'halfDimensionsMeters':p[2:4].tolist(),'rotationRelativeToEastAxesRadians':float(p[4]),'axesXZ':axes(p).tolist(),'cornersXZ':corners(p).tolist(),'estimatedVisibleFacadeHeightRange':[float(bottom),float(top)],'initialTrainingMeanAbsolutePixelError':float(abs(e(start,train)).mean()),'fittedTrainingMeanAbsolutePixelError':float(abs(e(p,train)).mean()),'initialValidationMeanAbsolutePixelError':float(abs(e(start,test)).mean()),'fittedValidationMeanAbsolutePixelError':float(abs(e(p,test)).mean()),'independentDepthAnchors':len(points),'observations':measure,'limits':'Oriented vertical prism inferred from calibrated lit silhouette and supported stereo. Rectangle shape is a model, not surveyed cadastral geometry. Whole-photo reserve test outstanding.'}
(O/'east-bright-green-prism-fit-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k not in ['observations','limits']})
