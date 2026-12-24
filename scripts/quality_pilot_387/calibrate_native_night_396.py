"""Physical camera-neighborhood calibration for licensed night photographs.
Source from April 2026 has published geotag; the other camera constrained to
actual captured shore-route proximity, not claimed surveyed. Crop center free."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
p=Path('quality-pilot-387/assets/night');m=json.load(open('release382/Full-scene/scene-manifest.json'));a=m['upperLandmarks']['axes'];pearl=m['pearlLandmark']['axisXZ']
W=np.array([[pearl[0],451.18372,pearl[1]],[pearl[0],275.05768,pearl[1]],[pearl[0],95.19465,pearl[1]],[a[0]['axisXZ'][0],a[0]['maxY'],a[0]['axisXZ'][1]],[a[1]['axisXZ'][0],a[1]['maxY'],a[1]['axisXZ'][1]],[a[2]['axisXZ'][0],a[2]['maxY'],a[2]['axisXZ'][1]]])
records=json.load(open(p/'calibration-report.json'))['sources'];path=sorted([(q[2],q[0]) for q in m['splat']['routePointsM']]);xp=np.asarray([q[0] for q in path]);xx=np.asarray([q[1] for q in path])
def rot(v):
 yaw,pitch,roll=v;fw=np.array([np.cos(yaw)*np.cos(pitch),np.sin(pitch),np.sin(yaw)*np.cos(pitch)]);r=np.cross(fw,[0,1,0]);r/=np.linalg.norm(r);up=np.cross(r,fw);down=-up
 return np.stack([r*np.cos(roll)+down*np.sin(roll),-r*np.sin(roll)+down*np.cos(roll),fw])
results=[]
for ix,r in enumerate(records):
 mark=np.asarray(r['marks']);h=r['calibrationSize'][1];f0=r['focalPxAt1200']
 if ix==1:
  la,lo=31.241667,121.486208;c=np.array([(lo-121.48613)*111320*np.cos(np.deg2rad(31.2397)),0.,(31.2397-la)*111320])
  # Public shot taken from a boat; y relative to provider datum is uncertain.
  low=[c[0]-20,-5,c[2]-20,-.8,-.7,-.35,f0*.65,360,h*.20];high=[c[0]+20,6,c[2]+20,.8,.7,.35,f0*1.5,840,h*.8]
  def camera(q):return q[:3]
  def prior(q):return (q[:3]-c)/6
  init=np.r_[c,.1,.2,0,f0,600,h/2]
 else:
  # Shore-route model: x from measured path, plus bounded offset, z free.
  low=[-10,-1,-450,-.8,-.7,-.35,f0*.65,360,h*.20];high=[18,8,410,.8,.7,.35,f0*1.5,840,h*.8]
  def camera(q):return np.array([np.interp(q[2],xp,xx)+q[0],q[1],q[2]])
  def prior(q):return np.array([q[0]/8,(q[1]-2)/6])
  init=np.r_[3.,2.,-220.,.1,.15,0,f0,600,h/2]
 def project(q,w):
  C=camera(q);R=rot(q[3:6]);pc=(w-C)@R.T;return pc[:,:2]/pc[:,2,None]*q[6]+q[7:9]
 def fit(ids):
  def residual(q):return np.r_[(project(q,W[ids])-mark[ids]).ravel(),prior(q),(q[6]-f0)/100,(q[7]-600)/100,(q[8]-h/2)/100]
  rs=least_squares(residual,init,bounds=(low,high),loss='soft_l1',f_scale=5,max_nfev=800);return rs.x
 ids=np.arange(len(mark));q=fit(ids);pred=project(q,W);err=np.linalg.norm(pred-mark,axis=1);loo=[float(np.linalg.norm(project(fit(ids[ids!=j]),W[j:j+1])[0]-mark[j])) for j in ids];res={**r,'sourceIndex':ix,'cameraWorldM':camera(q).tolist(),'rotationWorldToCamera':rot(q[3:6]).tolist(),'principalAt1200':q[7:9].tolist(),'focalPxAt1200':float(q[6]),'medianFitPx':float(np.median(err)),'medianLeaveOneOutPx':float(np.median(loo)),'fitErrorsPx':err.tolist(),'leaveOneOutPx':loo,'projected':pred.tolist(),'limits':'Published geotag ±20m horizontal, or bounded physical shore-route camera model if no GPS; approximate landmarks and crop offsets.'};results.append(res);print(ix,res['medianFitPx'],res['medianLeaveOneOutPx'],res['cameraWorldM'])
(p/'physical-calibration-396.json').write_text(json.dumps({'sources':results},indent=2))
