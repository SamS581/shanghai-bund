"""Pose-conditioned validation against the previously selected external
Pearl Tower only. Two actual sphere centers fit camera orientation, antenna
tip remains separate. Fixed original focal length and GPS-derived origin.
No target tower appearance or source texture enters this fit."""
import json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-east-multiview-1958'
P=np.load(O/'east-external-pearl-selected-geometry-private.npz')['points'];center=np.median(P[:,[0,2]],axis=0);r2=np.sum((P[:,[0,2]]-center)**2,axis=1)
def sphere(low,high):
 m=(P[:,1]>low)&(P[:,1]<high)&(r2>100);y=P[m,1];r=r2[m];a,b=np.linalg.lstsq(np.c_[2*y,np.ones(len(y))],r+y*y,rcond=None)[0];return float(a)
lower=sphere(70,110);upper=sphere(250,298);tip=P[:,1].max()
X=np.array([[center[0],-center[1],h]for h in [lower,upper,tip]])
# Actual source native pixels, manual visible centers external to target.
# Antenna apex held out; original photo tip is approximate at night.
marks={'day-north-color':[[735,744],[743,400],[754,76]],'owner-night-01':[[684,633],[687,490],[687,362]],'owner-night-03':[[481,739],[483,586],[485,455]]}
out={};report=[]
for mode,names in [('day',['day-north-color']),('night',['owner-night-01','owner-night-03'])]:
 folder=J/('signal-native-day-1696'if mode=='day'else'signal-native-night-1695');rows=json.load(open(folder/('day-source-camera-private.json'if mode=='day'else'night-source-camera-private.json')))['rows']
 for name in names:
  q=next(r for r in rows if r['name']==name);A=np.array([q[k]for k in ['rightBlender','downBlender','forwardBlender']]);C=np.array(q['centerBlender']);f=np.array([q['fx'],q['fy']]);p0=np.array([q['cx'],q['cy']]);uv=np.array(marks[name],float)
  def project(p):
   M=Rotation.from_rotvec(p).as_matrix()@A;co=(X-C)@M.T;return co[:,:2]/co[:,2,None]*f+p0
  x=least_squares(lambda p:np.r_[(project(p)[:2]-uv[:2]).ravel(),p*8],np.zeros(3),bounds=(-.14,.14),loss='soft_l1',f_scale=3).x
  before=np.linalg.norm(project(np.zeros(3))-uv,axis=1);after=np.linalg.norm(project(x)-uv,axis=1);accepted=(np.mean(after[:2])<np.mean(before[:2])*.55 and after[2]<before[2]*.85 and after[2]<25)
  M=Rotation.from_rotvec(x).as_matrix()@A;q2=dict(q);q2.update(rightBlender=M[0].tolist(),downBlender=M[1].tolist(),forwardBlender=M[2].tolist())
  if accepted:out[name]=q2
  r={'source':name,'mode':mode,'fittedSpherePriorErrorPx':before[:2].tolist(),'fittedSphereNewErrorPx':after[:2].tolist(),'reservedTipPriorErrorPx':float(before[2]),'reservedTipNewErrorPx':float(after[2]),'orientationCorrectionDegrees':float(np.degrees(np.linalg.norm(x))),'acceptedForDiagnostic':bool(accepted),'priorControlProjection':project(np.zeros(3)).tolist(),'candidateControlProjection':project(x).tolist()}
  report.append(r);print(r,flush=True)
(O/'east-pearl-external-mode-camera-private.json').write_text(json.dumps(out,indent=2));(O/'east-pearl-external-mode-camera-public.json').write_text(json.dumps({'limits':'Previously selected physical Pearl geometry, two external observed sphere centers fit camera rotation, visible antenna separate diagnostic. Physical model height is not survey accuracy. Camera GPS origin and focal kept. Source towers being evaluated excluded from fit; not an entirely unseen camera pose benchmark.','physicalModelSphereCentersM':[lower,upper],'physicalModelAntennaTopM':float(tip),'rows':report},indent=2))
