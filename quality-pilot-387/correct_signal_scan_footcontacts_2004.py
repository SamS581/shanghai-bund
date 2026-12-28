"""Constrain estimated scan root motion to the actually captured 100STYLE toe
contacts. Solve a smooth two-axis translation correction; no new body
deformation or invented motion. Diagnostic pilot, not selected scene."""
from pathlib import Path
import numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors');D=np.load(R/'scan-leg-mocap-pilot.npz');V=D['vertices'];base=D['base'];S=np.load(R/'100STYLE-neutral-straight-clip.npz');names=list(S['names']);P=S['positions'][::3];dt=float(S['dt'])*3;n=len(V);assert len(P)==n
xc=np.median(base[(base[:,2]>.77)&(base[:,2]<.92),0]);constraints=[];rhs=[];contacts={};footpoints={}
for sign,k in [(-1,'Left'),(1,'Right')]:
 q=P[:,names.index(k+'Toe')];speed=np.linalg.norm(np.diff(q[:,[0,2]],axis=0),axis=1)/dt;isContact=(q[1:,1]<np.quantile(q[:,1],.25)+.025)&(speed<.30)
 # Use actual forefoot vertices rather than whole shoe centroid because
 # heel rises at toe-off; keep same vertex set every frame.
 mask=(base[:,2]<.09)&((base[:,0]-xc)*sign>0);indices=np.flatnonzero(mask);ankle=base[(abs(base[:,2]-.135)<.035)&((base[:,0]-xc)*sign>0)].mean(0);v=base[indices,:2]-ankle[:2];front=np.array([.25*sign,1.]);score=v@front;indices=indices[score>=np.quantile(score,.72)]
 p=np.median(V[:,indices,:2],axis=1);footpoints[k]=p;contacts[k]=isContact
 for i in np.flatnonzero(isContact):
  row=np.zeros(n);row[i]=-10;row[i+1]=10;constraints.append(row);rhs.append(-10*(p[i+1]-p[i]))
# preserve timing and smooth acceleration, avoid arbitrary jumps
for i in range(1,n-1):
 row=np.zeros(n);row[i-1]=1.7;row[i]=-3.4;row[i+1]=1.7;constraints.append(row);rhs.append(np.zeros(2))
for i in range(n):
 row=np.zeros(n);row[i]=.45 if i else 35.;constraints.append(row);rhs.append(np.zeros(2))
O=np.linalg.lstsq(np.array(constraints),np.array(rhs),rcond=None)[0];X=V.copy();X[:,:,:2]+=O[:,None,:]
stats={}
for k,p in footpoints.items():
 m=contacts[k];before=np.linalg.norm(np.diff(p,axis=0),axis=1)[m]/dt;after=np.linalg.norm(np.diff(p+O,axis=0),axis=1)[m]/dt
 stats[k]={'capturedContactIntervals':int(m.sum()),'priorMedianSlipMps':float(np.median(before)),'correctedMedianSlipMps':float(np.median(after)),'priorP90Mps':float(np.quantile(before,.9)),'correctedP90Mps':float(np.quantile(after,.9))}
stats['maximumRootCorrectionM']=float(np.linalg.norm(O,axis=1).max());stats['netRootCorrectionM']=O[-1].tolist();stats['maxFrameCorrectionM']=float(np.linalg.norm(np.diff(O,axis=0),axis=1).max());stats['limits']='Toe contact approximated by a fixed forefoot vertex subset; root-only translation, exact limb geometry unchanged, still inspect inter-frame motion and foot skating.'
np.savez_compressed(R/'scan-leg-mocap-contact-corrected.npz',vertices=X,base=base,faces=D['faces'],weights=D['weights'],rootCorrection=O,contacts=D['contacts']);(R/'scan-leg-mocap-contact-corrected.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
