"""Fit the observed gold-curved tower with a world-fixed vertical cylindrical
facade from multi-camera colour silhouettes and stereo. Whole-photo reserves
are not read. Training camera rows 50/71/83 are reserved for fit validation.
"""
import cv2,numpy as np,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,W,H,load
cv2.setNumThreads(4)
D=np.load(O/'east-direct-landmark53-private.npz');rep=json.load(open(O/'east-direct-landmark-planes-public.json'));off=0
for q in rep['landmarks']:
 if not q['selectedForTrial']:continue
 n=q['vertices'];p=D['position'][off:off+n];off+=n
 if q['landmark']=='gold-building':P=p
center=np.median(P,axis=0);center[1]=100
# camera-normal horizontal direction of the plane; actual cylinder center behind front skin.
initial=center[[0,2]]+25*A[2][[0,2]]
rows=[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88];measure=[]
def proj(i,v):
 q=(v-C[i])@A.T;return q[:2]/q[2]*F+[cx-.5,cy-.5]
for i in rows:
 im,_=load(i);hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
 xy=proj(i,center);top=proj(i,np.array([center[0],155,center[2]]))[1];bot=proj(i,np.array([center[0],45,center[2]]))[1]
 a,b=max(0,int(xy[0]-48)),min(W,int(xy[0]+48));u,v=max(0,int(top)),min(H,int(bot))
 mask=(hsv[:,:,0]>=11)&(hsv[:,:,0]<=28)&(hsv[:,:,1]>=76)&(hsv[:,:,2]>=150)
 crop=mask[u:v,a:b].astype(np.uint8);crop=cv2.morphologyEx(crop,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 edges=[]
 for yy in range(crop.shape[0]):
  xs=np.flatnonzero(crop[yy])
  if len(xs)<20:continue
  # longest contiguous run close to prior center: excludes neighbouring lit towers.
  runs=np.split(xs,np.where(np.diff(xs)>2)[0]+1);runs=[r for r in runs if len(r)>=20 and abs((r.mean()+a)-xy[0])<23]
  if not runs:continue
  rr=max(runs,key=len)
  if 27<=rr[-1]-rr[0]<=82:edges.append((rr[0]+a,rr[-1]+a))
 if len(edges)<12:continue
 left,right=np.median(edges,axis=0); # actual measured lit outline; small edge erosion allowance
 # Top and bottom from connected warm mask around expected vertical section.
 u2=max(0,int(proj(i,[center[0],230,center[2]])[1]));v2=min(H,int(proj(i,[center[0],0,center[2]])[1]));cc=mask[u2:v2,max(0,int(left+5)):min(W,int(right-5))]
 width=cc.shape[1];frac=cc.mean(1);yy=np.flatnonzero(frac>.48)
 if len(yy)<10:continue
 t=int(yy[0]+u2);bottom=int(yy[-1]+u2)
 measure.append({'row':i,'left':float(left-.7),'right':float(right+.7),'verticalTop':t,'verticalBottom':bottom,'scanlineCount':len(edges),'medianWidth':float(right-left)})
 print(i,'edges',round(left,1),round(right,1),'top/bottom',t,bottom,flush=True)
def pred(p,i):
 dx=np.array([p[0]-C[i,0],0,p[1]-C[i,2]])
 q=dx@A.T;ang=np.arctan2(q[0],q[2]);da=np.arcsin(np.clip(p[2]/np.linalg.norm(dx),0,.999))
 return np.array([cx+F*np.tan(ang-da)-.5,cx+F*np.tan(ang+da)-.5])
train=[r for r in measure if r['row'] not in [50,71,83]];test=[r for r in measure if r['row'] in [50,71,83]]
assert len(train)>=8 and len(test)>=2
def err(p,rs):return np.array([pred(p,q['row'])-[q['left'],q['right']] for q in rs]).ravel()
start=np.r_[initial,25.];lo=np.r_[initial-110,8.];hi=np.r_[initial+110,65.]
fit=least_squares(lambda p:err(p,train),start,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=300);p=fit.x
# vertical bounds inferred from measured warm facade top/bottom at the front cylinder
ys=[]
for q in train:
 i=q['row'];d=np.array([p[0]-C[i,0],0,p[1]-C[i,2]]);z=float(d@A[2])-p[2];ys.append([C[i,1]+(cy-q['verticalTop']-.5)*z/F,C[i,1]+(cy-q['verticalBottom']-.5)*z/F])
top,bottom=np.median(ys,axis=0)
print('center xz/radius',p,'top/bottom',top,bottom,'train/test MAE',abs(err(p,train)).mean(),abs(err(p,test)).mean())
rep={'fitRows':[q['row']for q in train],'validationRows':[q['row']for q in test],'worldCenterXZ':p[:2].tolist(),'radiusMeters':float(p[2]),'estimatedVisibleFacadeHeightRange':[float(bottom),float(top)],'initialTrainingMeanAbsolutePixelError':float(abs(err(start,train)).mean()),'fittedTrainingMeanAbsolutePixelError':float(abs(err(p,train)).mean()),'initialValidationMeanAbsolutePixelError':float(abs(err(start,test)).mean()),'fittedValidationMeanAbsolutePixelError':float(abs(err(p,test)).mean()),'observations':measure,'limits':'Colour silhouette of exposed warm facade, not surveyed building geometry; cylinder is an inferred structural model. Validation rows are training-group holdouts, no whole reserve photos read.'}
(O/'east-gold-cylinder-fit-public.json').write_text(json.dumps(rep,indent=2))
