"""Calibrate two wider-baseline training views to independently fitted wall
fixture corners, then test and triangulate guard posts using those wide
views. Camera pose corrections are constrained; row69 remains separate
training-camera validation. Final whole-photo reserves 64/66/70 excluded."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
O=Path('journey-expansion-1493/signal-near-rail-1967');f=json.load(open(O/'wall-detail-camera-frames-private.json'));fx=json.load(open(O/'stairwall-rectified-fixtures-private.json'))
controls={65:{'black sign 12':[[693,312],[759,307],[748,338],[684,344]],'white safety sign':[[656,324],[691,321],[684,344],[651,345]],'silver vent left':[[786,312],[849.5,307.5],[829,354],[765,360]]},63:{'silver vent left':[[660.3,216.7],[682,205.7],[680.3,240.3],[657.7,252.3]],'silver vent right':[[682,205.7],[702.7,196.7],[697.3,230.3],[680.3,240.3]]}}
def project(i,P,delta=None):
 q=f[str(i)];C=np.array(q['C']);A=np.array(q['frame'])
 if delta is None:delta=np.zeros(9)
 co=(P-C-delta[3:6])@A.T;co=Rotation.from_rotvec(delta[:3]).apply(co)
 return co[:,:2]/co[:,2,None]*(q['F']*.5*(1+delta[6]))+[q['W']/4,q['H']/4]+delta[7:9]
def fit(i,names):
 P=np.concatenate([np.array(fx[x]['worldCorners'])for x in names]);Q=np.concatenate([np.array(controls[i][x])for x in names])
 def err(d):
  residual=(project(i,P,d)-Q).ravel()
  # Prevent planar PnP from freely changing absolute scale/depth.
  return np.r_[residual,d[:3]*[95,95,95],d[3:6]*16,d[6]*120,d[7:9]*.24]
 x=least_squares(err,np.zeros(9),bounds=(np.r_[[-.07]*3,[-.45]*3,-.07,[-19]*2],np.r_[[.07]*3,[.45]*3,.07,[19]*2]),loss='soft_l1',f_scale=2,max_nfev=150).x
 before=np.linalg.norm(project(i,P)-Q,axis=1);after=np.linalg.norm(project(i,P,x)-Q,axis=1)
 return x,float(np.median(before)),float(np.median(after))
cal={};reports=[]
for i in controls:
 names=list(controls[i]);trainNames=names[:-1];testName=names[-1];d,_,_=fit(i,trainNames);P=np.array(fx[testName]['worldCorners']);Q=np.array(controls[i][testName]);validation=[float(np.median(np.linalg.norm(project(i,P,k)-Q,axis=1)))for k in [None,d]]
 x,b,a=fit(i,names);cal[i]=x;reports.append({'row':i,'controlMedianBefore':b,'controlMedianAfter':a,'withheldFixture':testName,'withheldMedianBeforeAfter':validation,'deltaPose':x.tolist()})
 print(i,'fit',b,a,'withheld',validation,'delta',x,flush=True)
# Actual training posts annotated in original 900x600 image, not final reserves.
obs={
67:{'top':[[310,232],[382,243],[456.5,256.5],[543.5,268.5],[636,281],[741.5,295]],'foot':[[307.5,280],[376,289],[454.5,301.5],[535.5,316],[627.5,330],[726.5,347.5]]},
68:{'top':[[340,227],[392,242],[450.5,259],[520.5,278.5],[604,300],[703,328]],'foot':[[335,258],[386,278],[444.5,297],[511.5,320],[590,345],[687,365]]},
65:{'top':[[664.5,214],[744.75,210.6],[820.1,208],[892.5,205]],'foot':[[661.5,262.4],[737.6,259.75],[813,256],[883.5,251]]},
63:{'top':[[640,153.3],[668.3,143],[693,134.7],[713,127.7],[731.7,121.7],[752.7,115.3]],'foot':[[644.7,186.7],[672.7,175.7],[693.3,169],[712.3,158.7],[728.7,151.7],[754.3,144.7]]},
69:{'top':[[291,209],[323,222],[365,242],[413,261],[468,283],[534,310]],'foot':[[292,238],[320,261],[359,280],[406,300],[458,326]]}}
D=np.load(O/'stairwall-guard-post-triangulated-private.npz');new={};stats=[]
for part in ['top','foot']:
 out=[]
 for k in range(6):
  ref=D[part][k];rows=[i for i in [63,65,67,68]if k<len(obs[i][part])]
  def residual(P):
   e=[]
   for i in rows:
    e.extend((project(i,P[None],cal.get(i))[0]-obs[i][part][k])*(.75 if i in cal else 1))
   return np.r_[e,(P-ref)*2]
  p=least_squares(residual,ref,loss='soft_l1',f_scale=2,max_nfev=100).x;out.append(p)
  before=[float(np.linalg.norm(project(i,ref[None],cal.get(i))[0]-obs[i][part][k]))for i in rows];after=[float(np.linalg.norm(project(i,p[None],cal.get(i))[0]-obs[i][part][k]))for i in rows]
  val=[float(np.linalg.norm(project(69,r[None])[0]-obs[69][part][k]))for r in [ref,p]]if k<len(obs[69][part])else []
  stats.append({'part':part,'post':k,'trainingRows':rows,'oldMedian':float(np.median(before)),'newMedian':float(np.median(after)),'validation69BeforeAfter':val,'deltaWorldM':float(np.linalg.norm(p-ref))})
 new[part]=np.array(out)
v=np.array([r['validation69BeforeAfter']for r in stats if r['validation69BeforeAfter']]);rep={'cameraCorrections':reports,'tracks':stats,'validation69MedianBeforeAfter':np.median(v,axis=0).tolist(),'newPostHeights':(new['top'][:,1]-new['foot'][:,1]).tolist(),'limits':'Constrained adjustment based on older wall fixture world geometry, source-only control annotations. One held-out fixture per camera is checked. Row69 guard validation separate; final whole-photo reserve images not read.'}
print(rep,flush=True);(O/'stairwell-wide-camera-guard-fit-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(O/'stairwell-wide-camera-guard-fit-private.npz',top=new['top'],foot=new['foot'],pose63=cal[63],pose65=cal[65])
