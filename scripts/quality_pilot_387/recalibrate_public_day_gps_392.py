"""Georeferenced calibration of two licensed photos. Published geotags fix a
physical camera neighborhood; allow principal-point offset for cropped images.
Existing triangulated tower axes are approximate; retain leave-one-landmark-out
report and do not assert exact registration."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
p=Path('quality-pilot-387/assets/day');m=json.load(open('release382/Full-scene/scene-manifest.json'));a=m['upperLandmarks']['axes'];pearl=m['pearlLandmark']['axisXZ']
W=np.array([[pearl[0],451.18372,pearl[1]],[pearl[0],275.05768,pearl[1]],[pearl[0],95.19465,pearl[1]],[a[0]['axisXZ'][0],a[0]['maxY'],a[0]['axisXZ'][1]],[a[1]['axisXZ'][0],a[1]['maxY'],a[1]['axisXZ'][1]],[a[2]['axisXZ'][0],a[2]['maxY'],a[2]['axisXZ'][1]]])
records=json.load(open(p/'calibration-report.json'))['sources'];gps={0:(31.241489,121.486131,770),2:(31.236828,121.487136,880)}
def rot(v):
 yaw,pitch,roll=v;fw=np.array([np.cos(yaw)*np.cos(pitch),np.sin(pitch),np.sin(yaw)*np.cos(pitch)]);r=np.cross(fw,[0,1,0]);r/=np.linalg.norm(r);up=np.cross(r,fw);down=-up
 return np.stack([r*np.cos(roll)+down*np.sin(roll),-r*np.sin(roll)+down*np.cos(roll),fw])
def project(q,w):
 C=q[:3];R=rot(q[3:6]);pc=(w-C)@R.T;return pc[:,:2]/pc[:,2,None]*q[6]+q[7:9]
results=[]
for ix,(la,lo,f0) in gps.items():
 r=records[ix];mark=np.asarray(r['marks']);h=r['calibrationSize'][1];world=W[:len(mark)];c=np.array([(lo-121.48613)*111320*np.cos(np.deg2rad(31.2397)),2.,(31.2397-la)*111320]);f0=r['focalPxAt1200']
 low=[c[0]-15,1,c[2]-15,-.8,-.7,-.3,f0*.65,390,h*.28];high=[c[0]+15,5,c[2]+15,.8,.7,.3,f0*1.4,810,h*.72]
 def fit(ids):
  def residual(q):
   return np.r_[(project(q,world[ids])-mark[ids]).ravel(),(q[:3]-c)/5,(q[6]-f0)/100,(q[7]-600)/90,(q[8]-h/2)/90]
  q0=np.r_[c,.1,.2,0,f0,600,h/2];r0=least_squares(residual,q0,bounds=(low,high),loss='soft_l1',f_scale=5,max_nfev=500);return r0.x
 ids=np.arange(len(mark));q=fit(ids);pred=project(q,world);err=np.linalg.norm(pred-mark,axis=1);loo=[float(np.linalg.norm(project(fit(ids[ids!=j]),world[j:j+1])[0]-mark[j])) for j in ids]
 r2={**r,'publishedGpsXZ':c[[0,2]].tolist(),'cameraWorldM':q[:3].tolist(),'rotationWorldToCamera':rot(q[3:6]).tolist(),'focalPxAt1200':float(q[6]),'principalAt1200':q[7:9].tolist(),'medianFitPx':float(np.median(err)),'medianLeaveOneOutPx':float(np.median(loo)),'projected':pred.tolist(),'fitErrorsPx':err.tolist(),'leaveOneOutPx':loo,'sourceIndex':ix,'bounds':'Published geotag ±15m horizontal; camera height1–5m; cropped principal point adjustable.'};results.append(r2);print(ix,r2['medianFitPx'],r2['medianLeaveOneOutPx'],r2['cameraWorldM'],r2['principalAt1200'])
(p/'gps-calibration-392.json').write_text(json.dumps({'sources':results},indent=2))
