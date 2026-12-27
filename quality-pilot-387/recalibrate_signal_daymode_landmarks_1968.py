"""Recalibrate real day-2 skyline source with manually identified architecture
landmarks triangulated from two independent calibrated dusk training cameras.
Training day image only; three control landmarks held apart from pose fitting.
"""
import cv2,numpy as np,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy
# All coordinates in 1200-wide previews; source image native is 2x. Exact
# identifiable physical corners/centers selected, not silhouettes of varying view.
marks=[
 ('Pearl antenna tip',[330,220],[260,226],[214,121]),
 ('Pearl upper sphere center',[330,355],[260,356],[213,305]),
 ('Shanghai Tower roof center',[897,176],[844,179],[876,138]),
 ('SWFC top-right corner',[854,304],[810,308],[812,282]),
 ('SWFC aperture lower-left',[833,335],[786,338],[782,319]),
 ('Jin Mao spire tip',[788,333],[739,333],[747,304]),
 ('green-high upper roof apex',[622,367],[551,371],[603,344]),
 ('bright-green upper left corner',[670,389],[589,393],[694,378]),
 ('bright-green upper right corner',[714,389],[633,394],[743,378]),
]
# calibrated dusk training views 53 and 77 share rectilinear frame.
K=np.array([[2*F,0,2*cx],[0,2*F,2*cy],[0,0,1.]])
def m(i):return K@np.c_[A,-A@C[i]]
x=np.array([q[1]for q in marks],dtype=float)*2;y=np.array([q[2]for q in marks],dtype=float)*2;p=cv2.triangulatePoints(m(53),m(77),x.T,y.T);P=(p[:3]/p[3]).T
uv=np.array([q[3]for q in marks])*2;old=next(q for q in json.load(open(O/'east-mode-source-calibration-private.json'))['day']if q['group'].endswith('day-2-color'))
C0=np.array(old['originBlender'])[[0,2,1]];C0[2]*=-1;A0=np.array(old['axesBlender'])[:,[0,2,1]];A0[:,2]*=-1;r0=cv2.Rodrigues(A0)[0].ravel();w,h=old['imageDimensions'];fx0,fy0=np.array(old['focalNormalized'])*[w,h]
test=np.array([False,True,False,False,True,False,False,False,True]);train=~test
# Fit pose and mild focal correction. Strong prior on position prevents implausible far-depth drift.
def proj(a):
 rot=cv2.Rodrigues(a[:3])[0];v=(P-a[3:6])@rot.T;fx=fx0*np.exp(a[6]);fy=fy0*np.exp(a[6]);return v[:,:2]/v[:,2,None]*[fx,fy]+[w/2+a[7],h/2+a[8]]
p0=np.r_[r0,C0,0.,0.,0.];oldp=proj(p0)
def residual(a):return np.r_[(proj(a)[train]-uv[train]).ravel(),(a[3:6]-C0)/15.,a[6]*30,a[7:9]/22.]
lo=np.r_[r0-1.0,C0-np.array([120,15,120]),-.30,-90,-90];hi=np.r_[r0+1.0,C0+np.array([120,15,120]),.30,90,90]
fit=least_squares(residual,p0,bounds=(lo,hi),loss='soft_l1',f_scale=5,max_nfev=1000);p=fit.x;e0=np.linalg.norm(oldp-uv,axis=1);e1=np.linalg.norm(proj(p)-uv,axis=1)
rows=[{'landmark':q[0],'triangulatedWorld':X.tolist(),'heldOutControl':bool(t),'oldNativeErrorPx':float(a),'newNativeErrorPx':float(b)}for q,X,t,a,b in zip(marks,P,test,e0,e1)]
A2=cv2.Rodrigues(p[:3])[0];K2=np.array([[fx0*np.exp(p[6]),0,w/2+p[7]],[0,fy0*np.exp(p[6]),h/2+p[8]],[0,0,1.]])
rep={'source':'day-2-color','trainingControlCount':int(train.sum()),'heldOutControlCount':int(test.sum()),'oldHeldOutMedianNativePx':float(np.median(e0[test])),'newHeldOutMedianNativePx':float(np.median(e1[test])),'oldTrainingMedianNativePx':float(np.median(e0[train])),'newTrainingMedianNativePx':float(np.median(e1[train])),'oldOriginMap':C0.tolist(),'newOriginMap':p[3:6].tolist(),'focalScale':float(np.exp(p[6])),'controls':rows,'limits':'Manual control landmark annotations are approximate; this is a source-camera calibration trial, not independent rendered appearance validation.'}
(O/'east-day2-manual-recalibration-public.json').write_text(json.dumps(rep,indent=2));(O/'east-day2-manual-camera-private.json').write_text(json.dumps({'sourceColor':old['sourceColor'],'originMap':p[3:6].tolist(),'frameMap':A2.tolist(),'K':K2.tolist(),'imageDimensions':old['imageDimensions']},indent=2))
print(rep)
